"""Smear Quality Gate: is this photograph fit to be analysed at all?

A model asked about a blurred, burnt-out or empty field still answers — with
the same confidence it gives a good one. The gate runs *before* the models and
says, in numbers, whether the input deserves an answer.

Every metric is a published no-reference measure, computed with NumPy and
Pillow only so the API container can run it without the ML stack:

* blur — Crete, Dolmiere, Ladret, Nicolas (2007), "The blur effect:
  perception and estimation with a new no-reference perceptual blur metric".
  0 = sharp, 1 = fully blurred; compares the image with a re-blurred copy, so
  it depends far less on content than raw Laplacian variance does.
* noise — Immerkær (1996), "Fast noise variance estimation".
* colourfulness — Hasler & Süsstrunk (2003), "Measuring colourfulness in
  natural images"; a stained smear is coloured, an unstained one is not.
* exposure, contrast, background cast — direct luminance/chroma statistics.
* field — share of the frame covered by cells, a coarse proxy for where on
  the smear the camera is (empty, sparse, monolayer-like, crowded).

The policy (thresholds) lives in `configs/quality_gate_policy.json` and is
shared with the browser implementation in `frontend/src/lib/qualityGate.ts`.
The gate never changes a consensus status; it produces its own verdict about
the *input*.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

SCHEMA_VERSION = "hemoscan.quality_gate/1.0.0"

DEFAULT_POLICY_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "quality_gate_policy.json"
)

VERDICT_ACCEPT = "accept"
VERDICT_RETAKE_RECOMMENDED = "retake_recommended"
VERDICT_RETAKE_REQUIRED = "retake_required"

SEVERITY_INFO = "info"
SEVERITY_WARNING = "warning"
SEVERITY_CRITICAL = "critical"

VERDICT_LABEL = {
    VERDICT_ACCEPT: "Снимок пригоден для анализа",
    VERDICT_RETAKE_RECOMMENDED: "Анализ возможен, но снимок лучше переснять",
    VERDICT_RETAKE_REQUIRED: "Снимок нужно переснять",
}


class QualityGateError(ValueError):
    """The input could not be decoded as an image."""


def load_policy(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or DEFAULT_POLICY_PATH).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class _Finding:
    code: str
    severity: str
    metric: str
    value: float
    threshold: float | None
    message: str
    advice: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "metric": self.metric,
            "value": self.value,
            "threshold": self.threshold,
            "message": self.message,
            "advice": self.advice,
        }


# ------------------------------------------------------------------ decoding


def decode_rgb(image_bytes: bytes) -> np.ndarray:
    """Decode bytes to an RGB uint8 array (H, W, 3)."""

    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            image = ImageOps.exif_transpose(image)
            return np.asarray(image.convert("RGB"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise QualityGateError("Файл не читается как изображение.") from error


def _resize_to_width(rgb: np.ndarray, width: int) -> np.ndarray:
    """Normalise scale so metrics mean the same thing for every camera."""

    from PIL import Image

    height, current = rgb.shape[:2]
    if current == width:
        return rgb
    new_height = max(1, round(height * width / current))
    resized = Image.fromarray(rgb).resize((width, new_height), Image.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def _luma(rgb: np.ndarray) -> np.ndarray:
    # ITU-R BT.601, the same weights the browser implementation uses.
    rgb = rgb.astype(np.float64)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


# ------------------------------------------------------------------- metrics


def crete_blur(gray: np.ndarray) -> float:
    """Crete et al. (2007) no-reference blur, in [0, 1]."""

    def one_direction(axis: int) -> float:
        kernel = np.ones(9) / 9.0
        blurred = np.apply_along_axis(
            lambda line: np.convolve(line, kernel, mode="same"), axis, gray
        )
        d_image = np.abs(np.diff(gray, axis=axis))
        d_blurred = np.abs(np.diff(blurred, axis=axis))
        # Discard the convolution's edge band, which is not blur.
        if axis == 0:
            d_image, d_blurred = d_image[4:-4, :], d_blurred[4:-4, :]
        else:
            d_image, d_blurred = d_image[:, 4:-4], d_blurred[:, 4:-4]
        variation = np.maximum(0.0, d_image - d_blurred)
        s_image = float(d_image.sum())
        if s_image <= 0.0:
            return 1.0
        return (s_image - float(variation.sum())) / s_image

    return float(max(one_direction(0), one_direction(1)))


def immerkaer_noise(gray: np.ndarray) -> float:
    """Immerkær (1996) fast estimate of Gaussian noise sigma, in grey levels."""

    height, width = gray.shape
    if height < 3 or width < 3:
        return 0.0
    g = gray
    response = (
        g[:-2, :-2] - 2 * g[:-2, 1:-1] + g[:-2, 2:]
        - 2 * g[1:-1, :-2] + 4 * g[1:-1, 1:-1] - 2 * g[1:-1, 2:]
        + g[2:, :-2] - 2 * g[2:, 1:-1] + g[2:, 2:]
    )
    return float(
        np.sqrt(np.pi / 2.0) * np.abs(response).sum() / (6.0 * (width - 2) * (height - 2))
    )


def colourfulness(rgb: np.ndarray) -> float:
    """Hasler & Süsstrunk (2003) colourfulness metric."""

    rgb = rgb.astype(np.float64)
    rg = rgb[..., 0] - rgb[..., 1]
    yb = 0.5 * (rgb[..., 0] + rgb[..., 1]) - rgb[..., 2]
    return float(
        np.sqrt(rg.std() ** 2 + yb.std() ** 2)
        + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    )


def _background_cast(rgb: np.ndarray, luma: np.ndarray) -> float:
    """Chroma of the brightest fifth of the frame — the empty glass.

    Glass lit by a white source should be neutral; a strong tint there means
    white balance or illumination is off, which shifts every stain colour the
    models read.
    """

    threshold = np.percentile(luma, 80)
    mask = luma >= threshold
    if not mask.any():
        return 0.0
    pixels = rgb[mask].astype(np.float64)
    mean = pixels.mean(axis=0)
    grey = mean.mean()
    return float(np.sqrt(((mean - grey) ** 2).sum()))


def _field_coverage(luma: np.ndarray, margin: float) -> tuple[float, float]:
    """Share of the frame darker than the glass by `margin` grey levels."""

    background = float(np.percentile(luma, 90))
    mask = luma < background - margin
    return float(mask.mean()), background


# -------------------------------------------------------------------- gate


def assess_rgb(rgb: np.ndarray, policy: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Assess one RGB image. Pure function of the pixels and the policy."""

    policy = dict(policy or load_policy())
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise QualityGateError("Ожидалось цветное RGB-изображение.")

    original_height, original_width = rgb.shape[:2]
    findings: list[_Finding] = []

    minimum_side = int(policy["minimum_side_px"])
    if min(original_width, original_height) < minimum_side:
        findings.append(
            _Finding(
                "IMAGE_TOO_SMALL", SEVERITY_CRITICAL, "min_side_px",
                float(min(original_width, original_height)), float(minimum_side),
                "Разрешение слишком мало, клетки не различимы.",
                "Снимите кадр в более высоком разрешении.",
            )
        )

    work = _resize_to_width(rgb, int(policy["analysis_width_px"]))
    luma = _luma(work)

    # --- blur
    blur = crete_blur(luma)
    blur_policy = policy["blur"]
    if blur > blur_policy["fail_above"]:
        findings.append(_Finding(
            "BLUR_SEVERE", SEVERITY_CRITICAL, "crete_blur", blur, blur_policy["fail_above"],
            "Снимок сильно размыт: контуры клеток и ядер не различимы.",
            "Подстройте микровинт фокуса и переснимите.",
        ))
    elif blur > blur_policy["warn_above"]:
        findings.append(_Finding(
            "BLUR_MODERATE", SEVERITY_WARNING, "crete_blur", blur, blur_policy["warn_above"],
            "Снимок заметно размыт — мелкие детали (гранулы, тромбоциты) теряются.",
            "Уточните фокус; при необходимости переснимите.",
        ))

    # --- exposure
    exposure = policy["exposure"]
    highlights = float((luma >= exposure["highlight_level"]).mean())
    shadows = float((luma <= exposure["shadow_level"]).mean())
    mean_luma = float(luma.mean())
    if highlights > exposure["highlight_fail_fraction"]:
        findings.append(_Finding(
            "OVEREXPOSED", SEVERITY_CRITICAL, "highlight_fraction", highlights,
            exposure["highlight_fail_fraction"],
            "Большая часть кадра засвечена: светлые клетки сливаются с фоном.",
            "Уменьшите яркость осветителя или экспозицию камеры.",
        ))
    elif highlights > exposure["highlight_warn_fraction"]:
        findings.append(_Finding(
            "HIGHLIGHTS_CLIPPED", SEVERITY_WARNING, "highlight_fraction", highlights,
            exposure["highlight_warn_fraction"],
            "Часть кадра засвечена.",
            "Немного уменьшите яркость осветителя.",
        ))
    if shadows > exposure["shadow_fail_fraction"]:
        findings.append(_Finding(
            "UNDEREXPOSED", SEVERITY_CRITICAL, "shadow_fraction", shadows,
            exposure["shadow_fail_fraction"],
            "Кадр слишком тёмный: структура клеток теряется в тенях.",
            "Увеличьте яркость осветителя или откройте диафрагму конденсора.",
        ))
    elif shadows > exposure["shadow_warn_fraction"]:
        findings.append(_Finding(
            "SHADOWS_CLIPPED", SEVERITY_WARNING, "shadow_fraction", shadows,
            exposure["shadow_warn_fraction"],
            "Часть кадра провалена в тень.",
            "Проверьте равномерность освещения поля.",
        ))
    if not exposure["mean_luma_warn_low"] <= mean_luma <= exposure["mean_luma_warn_high"]:
        findings.append(_Finding(
            "MEAN_BRIGHTNESS_OFF", SEVERITY_WARNING, "mean_luma", mean_luma,
            exposure["mean_luma_warn_low"] if mean_luma < exposure["mean_luma_warn_low"]
            else exposure["mean_luma_warn_high"],
            "Средняя яркость кадра вне обычного диапазона для светлопольного мазка.",
            "Настройте свет так, чтобы стекло было светлым, но не белым.",
        ))

    # --- contrast
    p1, p99 = np.percentile(luma, [1, 99])
    dynamic_range = float(p99 - p1)
    contrast = policy["contrast"]
    if dynamic_range < contrast["fail_below"]:
        findings.append(_Finding(
            "NO_CONTRAST", SEVERITY_CRITICAL, "luma_p99_minus_p1", dynamic_range,
            contrast["fail_below"],
            "В кадре почти нет контраста — клеток не видно.",
            "Проверьте, что в поле есть мазок, и настройте свет и конденсор.",
        ))
    elif dynamic_range < contrast["warn_below"]:
        findings.append(_Finding(
            "LOW_CONTRAST", SEVERITY_WARNING, "luma_p99_minus_p1", dynamic_range,
            contrast["warn_below"],
            "Низкий контраст изображения.",
            "Прикройте апертурную диафрагму или отрегулируйте конденсор.",
        ))

    # --- noise
    noise = immerkaer_noise(luma)
    noise_policy = policy["noise"]
    if noise > noise_policy["fail_above"]:
        findings.append(_Finding(
            "NOISE_SEVERE", SEVERITY_CRITICAL, "immerkaer_sigma", noise,
            noise_policy["fail_above"],
            "Сильный цифровой шум — обычно признак нехватки света.",
            "Добавьте света вместо усиления (gain) камеры.",
        ))
    elif noise > noise_policy["warn_above"]:
        findings.append(_Finding(
            "NOISE_ELEVATED", SEVERITY_WARNING, "immerkaer_sigma", noise,
            noise_policy["warn_above"],
            "Заметный цифровой шум.",
            "Увеличьте освещённость и уменьшите усиление камеры.",
        ))
    blur_reliable = noise <= noise_policy["warn_above"]
    if not blur_reliable:
        # Grain adds exactly the fine detail the blur metric looks for, so a
        # noisy defocused frame can read as sharp. Say so instead of passing it.
        findings.append(_Finding(
            "BLUR_UNRELIABLE", SEVERITY_INFO, "crete_blur", blur, None,
            "Из-за шума оценка резкости ненадёжна: шум маскирует размытие.",
            "Сначала устраните шум, затем проверьте фокус повторно.",
        ))

    # --- stain and colour
    stain = policy["stain"]
    colour = colourfulness(work)
    cast = _background_cast(work, luma)
    if colour < stain["warn_below"]:
        findings.append(_Finding(
            "STAIN_NOT_DETECTED", SEVERITY_WARNING, "colourfulness", colour,
            stain["warn_below"],
            "Кадр почти бесцветный: окраска не распознана или камера в ч/б режиме.",
            "Проверьте окраску препарата и цветной режим камеры.",
        ))
    if cast > stain["background_cast_warn_above"]:
        findings.append(_Finding(
            "WHITE_BALANCE_CAST", SEVERITY_WARNING, "background_cast", cast,
            stain["background_cast_warn_above"],
            "Фон стекла окрашен: сбит баланс белого или цвет осветителя.",
            "Зафиксируйте баланс белого по пустому участку стекла.",
        ))

    # --- field
    field = policy["field"]
    coverage, background_luma = _field_coverage(luma, field["foreground_margin_luma"])
    if coverage < field["empty_coverage_below"]:
        zone = "empty"
        findings.append(_Finding(
            "FIELD_EMPTY", SEVERITY_CRITICAL, "cell_coverage", coverage,
            field["empty_coverage_below"],
            "В поле почти нет клеток.",
            "Сместите стекло к рабочей зоне мазка.",
        ))
    elif coverage < field["sparse_coverage_below"]:
        zone = "sparse"
        findings.append(_Finding(
            "FIELD_SPARSE", SEVERITY_INFO, "cell_coverage", coverage,
            field["sparse_coverage_below"],
            "Клеток мало — вероятно, край мазка.",
            "Для подсчёта лучше сместиться ближе к монослою.",
        ))
    elif coverage > field["crowded_fail_above"]:
        zone = "crowded"
        findings.append(_Finding(
            "FIELD_CROWDED_SEVERE", SEVERITY_CRITICAL, "cell_coverage", coverage,
            field["crowded_fail_above"],
            "Клетки почти сплошь перекрываются — толстая часть мазка.",
            "Сместитесь к тонкой части мазка, где клетки лежат в один слой.",
        ))
    elif coverage > field["crowded_coverage_above"]:
        zone = "crowded"
        findings.append(_Finding(
            "FIELD_CROWDED", SEVERITY_WARNING, "cell_coverage", coverage,
            field["crowded_coverage_above"],
            "Много перекрывающихся клеток — ближе к толстой части мазка.",
            "Сместитесь к зоне, где клетки лежат в один слой.",
        ))
    else:
        zone = "monolayer_like"

    severities = {finding.severity for finding in findings}
    if SEVERITY_CRITICAL in severities:
        verdict = VERDICT_RETAKE_REQUIRED
    elif SEVERITY_WARNING in severities:
        verdict = VERDICT_RETAKE_RECOMMENDED
    else:
        verdict = VERDICT_ACCEPT

    # The number must never contradict the verdict: "retake required" with
    # 85/100 next to it would be read as "fine" by anyone skimming.
    score = min(
        _score(policy, findings),
        {VERDICT_ACCEPT: 100, VERDICT_RETAKE_RECOMMENDED: 79, VERDICT_RETAKE_REQUIRED: 49}[
            verdict
        ],
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "policy_version": policy.get("policy_version"),
        "policy_status": policy.get("status"),
        "verdict": verdict,
        "verdict_label": VERDICT_LABEL[verdict],
        "score": score,
        "field_zone": zone,
        "image": {"width_px": int(original_width), "height_px": int(original_height)},
        "metrics": {
            "crete_blur": blur,
            "blur_reliable": blur_reliable,
            "highlight_fraction": highlights,
            "shadow_fraction": shadows,
            "mean_luma": mean_luma,
            "luma_p99_minus_p1": dynamic_range,
            "immerkaer_sigma": noise,
            "colourfulness": colour,
            "background_cast": cast,
            "background_luma": background_luma,
            "cell_coverage": coverage,
        },
        "findings": [finding.as_dict() for finding in findings],
        "notice": (
            "Оценка качества входного изображения, а не клеток и не пациента. "
            "Пороги предварительные и откалиброваны на домене BCCD."
        ),
    }


_CATEGORY = {
    "BLUR": "blur",
    "OVEREXPOSED": "exposure", "HIGHLIGHTS": "exposure", "UNDEREXPOSED": "exposure",
    "SHADOWS": "exposure", "MEAN": "exposure",
    "NO": "contrast", "LOW": "contrast",
    "NOISE": "noise",
    "STAIN": "stain", "WHITE": "stain",
    "FIELD": "field",
    "IMAGE": "blur",
}


def _score(policy: Mapping[str, Any], findings: list[_Finding]) -> int:
    """A 0–100 summary for display. The verdict, not this number, decides."""

    weights = policy["score_weights"]
    penalty = 0.0
    for finding in findings:
        category = _CATEGORY.get(finding.code.split("_")[0], "field")
        factor = {SEVERITY_CRITICAL: 1.0, SEVERITY_WARNING: 0.5, SEVERITY_INFO: 0.15}[
            finding.severity
        ]
        penalty += weights.get(category, 10) * factor
    return int(max(0, round(100 - penalty)))


def assess_image_bytes(
    image_bytes: bytes, policy: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    return assess_rgb(decode_rgb(image_bytes), policy)
