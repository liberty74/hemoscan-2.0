"""Fit Quality Gate thresholds to one camera (PRODUCT_PLAN.md, section 1).

The shipped policy is calibrated on BCCD images. A different camera
(ESP32-CAM on an eyepiece, a Pi camera on the CyberDeck) reads different
numbers for the same sharpness or noise, so it needs its own profile.

Input folder, frames from THAT camera labelled by a person:

    <root>/good/*.png                 frames fit for analysis
    <root>/bad/blur/*.png             too blurred
    <root>/bad/noise/*.png            too noisy
    <root>/bad/dark/*.png             under-exposed
    <root>/bad/bright/*.png           over-exposed
    <root>/bad/*.png                  bad, reason unknown (used for the overall check only)

With only good frames, ``--synthesize`` makes the bad ones from them with
known degradations (the same way the shipped thresholds were calibrated).

For each metric: the failure threshold is the Youden-optimal cut between
good frames and the bad frames of that reason, placed in the middle of the
gap; the warning sits between the worst good frame and the failure, so every
frame a person called good passes. Without bad examples the shipped values
stay unless good frames break them. If the metric barely separates good from
bad (Crete's blur saturates on soft optics), the report says so. The report
compares the old and new policies on every frame, against the plan's target
of 90 % agreement.

    python scripts/calibrate_quality_gate.py frames/esp32cam --camera ESP32-CAM-01
    python scripts/calibrate_quality_gate.py frames/picam --camera PICAM-01 --synthesize

Output: configs/camera_profiles/<camera>.json (a full policy) and a report
next to it. The browser keeps its own byte-identical copy of the active
policy, so installing a profile means replacing both copies and regenerating
the cross-check vectors (scripts/export_quality_gate_vectors.py).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hemoscan.quality.gate import assess_rgb, load_policy  # noqa: E402

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}

# reason -> (policy section, metric key in the gate report, warn key, fail key, direction)
METRICS = {
    "blur": ("blur", "crete_blur", "warn_above", "fail_above", "above"),
    "noise": ("noise", "immerkaer_sigma", "warn_above", "fail_above", "above"),
    "contrast": ("contrast", "luma_p99_minus_p1", "warn_below", "fail_below", "below"),
}


@dataclass
class Sample:
    path: Path
    good: bool
    reason: str          # "" for good and unknown-reason bad frames
    metrics: dict


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def collect(root: Path) -> list[tuple[Path, bool, str]]:
    items = [(p, True, "") for p in _images(root / "good")]
    bad = root / "bad"
    if bad.is_dir():
        items += [(p, False, "") for p in _images(bad)]
        for sub in sorted(d for d in bad.iterdir() if d.is_dir()):
            items += [(p, False, sub.name.lower()) for p in _images(sub)]
    return items


def synthesize(root: Path, seed: int = 0) -> int:
    """Make bad/<reason>/ frames from good/ with known degradations."""

    rng = np.random.default_rng(seed)
    made = 0
    for path in _images(root / "good"):
        with Image.open(path) as im:
            img = im.convert("RGB")
        arr = np.asarray(img).astype(np.float32)
        variants = {
            "blur": [img.filter(ImageFilter.GaussianBlur(s)) for s in (1.75, 2.5)],
            "noise": [Image.fromarray(np.clip(arr + rng.normal(0, s, arr.shape), 0, 255).astype(np.uint8)) for s in (12, 20)],
            "dark": [Image.fromarray(np.clip(arr * 0.25, 0, 255).astype(np.uint8))],
            "bright": [Image.fromarray(np.clip(arr * 1.9 + 40, 0, 255).astype(np.uint8))],
        }
        for reason, images in variants.items():
            out = root / "bad" / reason
            out.mkdir(parents=True, exist_ok=True)
            for k, v in enumerate(images):
                v.save(out / f"{path.stem}_syn{k}.png")
                made += 1
    return made


def measure(items: list[tuple[Path, bool, str]], policy: dict) -> list[Sample]:
    out = []
    for path, good, reason in items:
        with Image.open(path) as im:
            report = assess_rgb(np.asarray(im.convert("RGB")), policy)
        out.append(Sample(path, good, reason, dict(report["metrics"])))
    return out


WARN_POSITION = 0.25    # warning sits a quarter of the way from the worst good frame to the failure threshold
SEPARABILITY_MIN = 0.6  # Youden's J below this: the metric cannot tell this camera's good and bad frames apart


def fit_metric(good: np.ndarray, bad: np.ndarray, direction: str, old_warn: float, old_fail: float
               ) -> tuple[float, float, dict]:
    """Return (warn, fail, stats) for one metric.

    Worked in an oriented space where higher always means worse.
    * failure: the Youden-optimal cut between good and bad frames, placed in
      the middle of the gap it falls in, so neither side sits on the edge;
    * warning: between the worst good frame and the failure threshold, so
      every frame a person called good passes without a warning;
    * no bad frames of this reason: the shipped thresholds stay unless good
      frames break them, then both move up keeping their ratio.
    """

    sign = 1.0 if direction == "above" else -1.0
    g, b = np.sort(sign * good), np.sort(sign * bad)
    ow, of = sign * old_warn, sign * old_fail
    g_worst = float(g[-1])
    if b.size:
        values = np.unique(np.concatenate([g, b]))
        best_j, best_i = -2.0, 0
        for i, t in enumerate(values):
            j = float((g <= t).mean() + (b > t).mean() - 1.0)
            if j > best_j:
                best_j, best_i = j, i
        t = float(values[best_i])
        nxt = float(values[best_i + 1]) if best_i + 1 < values.size else t
        fail = (t + nxt) / 2.0
        warn = g_worst + WARN_POSITION * (fail - g_worst) if fail > g_worst else fail
        stats = {"good_pass": float((g <= fail).mean()), "bad_caught": float((b > fail).mean()), "youden_j": best_j}
    elif g_worst > ow:
        warn = g_worst * 1.05 if g_worst > 0 else g_worst + abs(ow) * 0.05
        fail = warn * (of / ow) if ow else max(of, warn)
        stats = {"good_pass": 1.0, "bad_caught": None, "youden_j": None,
                 "note": "хорошие кадры нарушали исходный порог: оба порога сдвинуты с сохранением отношения"}
    else:
        warn, fail = ow, of
        stats = {"good_pass": float((g <= fail).mean()), "bad_caught": None, "youden_j": None,
                 "note": "нет плохих кадров этой причины, хорошие укладываются в исходные пороги: без изменений"}
    return sign * warn, sign * fail, stats


def build_profile(policy: dict, samples: list[Sample], camera: str) -> tuple[dict, dict]:
    profile = copy.deepcopy(policy)
    fits = {}
    for reason, (section, key, warn_key, fail_key, direction) in METRICS.items():
        good = np.array([s.metrics[key] for s in samples if s.good and key in s.metrics], dtype=float)
        bad = np.array([s.metrics[key] for s in samples if not s.good and s.reason == reason and key in s.metrics],
                       dtype=float)
        if good.size < 5:
            fits[reason] = {"kept": True, "note": "меньше 5 хороших кадров — порог не менялся"}
            continue
        old_w, old_f = float(policy[section][warn_key]), float(policy[section][fail_key])
        warn, fail, stats = fit_metric(good, bad, direction, old_w, old_f)
        profile[section][warn_key] = round(warn, 4)
        profile[section][fail_key] = round(fail, 4)
        fits[reason] = {"metric": key, "old": [old_w, old_f], "new": [round(warn, 4), round(fail, 4)],
                        "good_n": int(good.size), "bad_n": int(bad.size), **stats}
        if stats.get("youden_j") is not None and stats["youden_j"] < SEPARABILITY_MIN:
            # e.g. the Crete blur metric saturates on optics that are already soft:
            # more defocus barely moves it, and good and bad frames overlap.
            fits[reason]["warning"] = (
                f"метрика {key} плохо различает хорошие и плохие кадры этой камеры (J = {stats['youden_j']:.2f}); "
                "порог ненадёжен — улучшите оптику или фокус, либо проверяйте этот брак глазами"
            )
    good_luma = [s.metrics["mean_luma"] for s in samples if s.good and "mean_luma" in s.metrics]
    if len(good_luma) >= 5:
        lo, hi = np.percentile(good_luma, [2.5, 97.5])
        profile["exposure"]["mean_luma_warn_low"] = round(float(min(lo - 10, policy["exposure"]["mean_luma_warn_low"])), 1)
        profile["exposure"]["mean_luma_warn_high"] = round(float(max(hi + 5, policy["exposure"]["mean_luma_warn_high"])), 1)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    n_good = sum(s.good for s in samples)
    profile["policy_version"] = f"{policy['policy_version']}+{camera.lower()}"
    profile["status"] = "camera_calibrated"
    profile["camera_id"] = camera
    profile["calibration_note"] = (
        f"Пороги подобраны {stamp} на {n_good} хороших и {len(samples) - n_good} плохих кадрах камеры {camera} "
        "(scripts/calibrate_quality_gate.py). Действуют только для этой камеры, оптики и освещения."
    )
    return profile, fits


def agreement(samples: list[Sample], policy: dict) -> dict:
    hits, total, rows = 0, 0, []
    for s in samples:
        with Image.open(s.path) as im:
            verdict = assess_rgb(np.asarray(im.convert("RGB")), policy)["verdict"]
        ok = (verdict == "accept") == s.good
        hits += ok
        total += 1
        rows.append((s, verdict, ok))
    good = [r for r in rows if r[0].good]
    bad = [r for r in rows if not r[0].good]
    return {
        "agreement": hits / total if total else 0.0,
        "good_accepted": sum(r[1] == "accept" for r in good) / len(good) if good else None,
        "bad_rejected": sum(r[1] != "accept" for r in bad) / len(bad) if bad else None,
        "n": total,
    }


def report_md(camera: str, fits: dict, before: dict, after: dict) -> str:
    pct = lambda v: "—" if v is None else f"{100 * v:.1f} %"  # noqa: E731
    lines = [
        f"# Калибровка Quality Gate · {camera}", "",
        "| Метрика | Было (предупр. / отказ) | Стало | Хороших | Плохих | Хорошие проходят | Плохие пойманы |",
        "|---|---|---|---|---|---|---|",
    ]
    for reason, f in fits.items():
        if f.get("kept"):
            lines.append(f"| {reason} | — | без изменений | | | | {f['note']} |")
            continue
        lines.append(f"| {reason} ({f['metric']}) | {f['old'][0]} / {f['old'][1]} | {f['new'][0]} / {f['new'][1]} | "
                     f"{f['good_n']} | {f['bad_n']} | {pct(f['good_pass'])} | {pct(f['bad_caught'])} |")
    lines += [
        "", "| Политика | Совпадение с человеком | Хорошие приняты | Плохие отклонены |", "|---|---|---|---|",
        f"| исходная (BCCD) | {pct(before['agreement'])} | {pct(before['good_accepted'])} | {pct(before['bad_rejected'])} |",
        f"| профиль {camera} | {pct(after['agreement'])} | {pct(after['good_accepted'])} | {pct(after['bad_rejected'])} |",
        "", f"Цель плана: совпадение не ниже 90 %. {'Достигнута.' if after['agreement'] >= 0.9 else 'Не достигнута — нужно больше размеченных кадров или проверить свет и фокус.'}",
        "",
    ]
    warnings = [f["warning"] for f in fits.values() if f.get("warning")]
    if warnings:
        lines += ["## Предупреждения", ""] + [f"- {w}" for w in warnings] + [""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fit Quality Gate thresholds to one camera.")
    ap.add_argument("root", type=Path)
    ap.add_argument("--camera", required=True, help="camera id, e.g. ESP32-CAM-01")
    ap.add_argument("--synthesize", action="store_true", help="make bad/<reason>/ frames from good/ first")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "configs" / "camera_profiles")
    args = ap.parse_args(argv)

    if not (args.root / "good").is_dir():
        print(f"Нет папки {args.root / 'good'}: положите туда кадры, пригодные для анализа.")
        return 2
    if args.synthesize:
        print(f"Синтезировано плохих кадров: {synthesize(args.root)}")
    items = collect(args.root)
    policy = load_policy()
    samples = measure(items, policy)
    profile, fits = build_profile(policy, samples, args.camera)
    before, after = agreement(samples, policy), agreement(samples, profile)
    args.out.mkdir(parents=True, exist_ok=True)
    slug = args.camera.lower()
    (args.out / f"{slug}.json").write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    text = report_md(args.camera, fits, before, after)
    (args.out / f"{slug}_report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
