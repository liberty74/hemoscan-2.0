/**
 * Smear Quality Gate — the browser twin of `src/hemoscan/quality/gate.py`.
 *
 * Runs on the operator's own machine the moment a photograph is chosen, so a
 * blurred or burnt-out frame is caught before it is uploaded and sealed into
 * the evidence chain. Same published metrics, same thresholds (the policy JSON
 * is a byte-identical copy of configs/quality_gate_policy.json, enforced by
 * tests/test_quality_gate.py), cross-checked against the Python
 * implementation by scripts/check-quality-gate.ts on procedurally generated
 * frames.
 *
 * The verdict is about the INPUT image. It never touches a consensus status.
 */

import policyJson from "./qualityGatePolicy.json" with { type: "json" };

export type GateVerdict = "accept" | "retake_recommended" | "retake_required";
export type GateSeverity = "info" | "warning" | "critical";
export type FieldZone = "empty" | "sparse" | "monolayer_like" | "crowded";

export interface GateFinding {
  code: string;
  severity: GateSeverity;
  metric: string;
  value: number;
  threshold: number | null;
  message: string;
  advice: string;
}

export interface GateReport {
  verdict: GateVerdict;
  verdict_label: string;
  score: number;
  field_zone: FieldZone;
  policy_version: string;
  image: { width_px: number; height_px: number };
  metrics: {
    crete_blur: number;
    blur_reliable: boolean;
    highlight_fraction: number;
    shadow_fraction: number;
    mean_luma: number;
    luma_p99_minus_p1: number;
    immerkaer_sigma: number;
    colourfulness: number;
    background_cast: number;
    background_luma: number;
    cell_coverage: number;
  };
  findings: GateFinding[];
}

export type GatePolicy = typeof policyJson;
export const QUALITY_POLICY: GatePolicy = policyJson;

export const VERDICT_LABEL: Record<GateVerdict, string> = {
  accept: "Снимок пригоден для анализа",
  retake_recommended: "Анализ возможен, но снимок лучше переснять",
  retake_required: "Снимок нужно переснять",
};

export const ZONE_LABEL: Record<FieldZone, string> = {
  empty: "пустое поле",
  sparse: "край мазка, клеток мало",
  monolayer_like: "похоже на монослой",
  crowded: "толстая часть, клетки перекрываются",
};

/** Minimal pixel container: works with ImageData and with plain arrays in tests. */
export interface RgbaImage {
  width: number;
  height: number;
  data: ArrayLike<number>;
}

/* ------------------------------------------------------------- metrics */

function lumaOf(img: RgbaImage): Float64Array {
  const { width, height, data } = img;
  const out = new Float64Array(width * height);
  for (let i = 0, p = 0; i < out.length; i++, p += 4) {
    out[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
  }
  return out;
}

/** NumPy's default ("linear") percentile on a pre-sorted array. */
function percentileSorted(sorted: Float64Array, q: number): number {
  if (sorted.length === 0) return 0;
  const index = (q / 100) * (sorted.length - 1);
  const lo = Math.floor(index);
  const hi = Math.ceil(index);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (index - lo);
}

/** Crete et al. (2007) no-reference blur, in [0, 1]. */
export function creteBlur(gray: Float64Array, width: number, height: number): number {
  const direction = (vertical: boolean): number => {
    const lines = vertical ? width : height;
    const length = vertical ? height : width;
    const at = (line: number, i: number) => (vertical ? gray[i * width + line] : gray[line * width + i]);
    let sImage = 0;
    let sVariation = 0;
    const blurred = new Float64Array(length);
    for (let line = 0; line < lines; line++) {
      // np.convolve(line, ones(9)/9, "same") with zero padding.
      for (let i = 0; i < length; i++) {
        let sum = 0;
        for (let t = -4; t <= 4; t++) {
          const j = i + t;
          if (j >= 0 && j < length) sum += at(line, j);
        }
        blurred[i] = sum / 9;
      }
      // Differences d[i] = |x[i+1] - x[i]| for i in [4, length-1-4).
      for (let i = 4; i < length - 1 - 4; i++) {
        const dImage = Math.abs(at(line, i + 1) - at(line, i));
        const dBlurred = Math.abs(blurred[i + 1] - blurred[i]);
        sImage += dImage;
        sVariation += Math.max(0, dImage - dBlurred);
      }
    }
    return sImage <= 0 ? 1 : (sImage - sVariation) / sImage;
  };
  return Math.max(direction(true), direction(false));
}

/** Immerkær (1996) fast noise sigma, in grey levels. */
export function immerkaerNoise(gray: Float64Array, width: number, height: number): number {
  if (width < 3 || height < 3) return 0;
  let total = 0;
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const g = (dx: number, dy: number) => gray[(y + dy) * width + (x + dx)];
      const r =
        g(-1, -1) - 2 * g(0, -1) + g(1, -1) -
        2 * g(-1, 0) + 4 * g(0, 0) - 2 * g(1, 0) +
        g(-1, 1) - 2 * g(0, 1) + g(1, 1);
      total += Math.abs(r);
    }
  }
  return (Math.sqrt(Math.PI / 2) * total) / (6 * (width - 2) * (height - 2));
}

/** Hasler & Süsstrunk (2003) colourfulness. */
export function colourfulness(img: RgbaImage): number {
  const n = img.width * img.height;
  let sRg = 0, sYb = 0, qRg = 0, qYb = 0;
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    const r = img.data[p], g = img.data[p + 1], b = img.data[p + 2];
    const rg = r - g;
    const yb = 0.5 * (r + g) - b;
    sRg += rg; sYb += yb; qRg += rg * rg; qYb += yb * yb;
  }
  const mRg = sRg / n, mYb = sYb / n;
  const vRg = Math.max(0, qRg / n - mRg * mRg);
  const vYb = Math.max(0, qYb / n - mYb * mYb);
  return Math.sqrt(vRg + vYb) + 0.3 * Math.sqrt(mRg * mRg + mYb * mYb);
}

/* ---------------------------------------------------------------- gate */

const CATEGORY: Record<string, keyof GatePolicy["score_weights"]> = {
  BLUR: "blur", IMAGE: "blur",
  OVEREXPOSED: "exposure", HIGHLIGHTS: "exposure", UNDEREXPOSED: "exposure", SHADOWS: "exposure", MEAN: "exposure",
  NO: "contrast", LOW: "contrast",
  NOISE: "noise",
  STAIN: "stain", WHITE: "stain",
  FIELD: "field",
};

/**
 * Assess a frame that is already at the policy's analysis width.
 * `original` carries the camera's native size for the resolution check.
 */
export function assessRgba(
  img: RgbaImage,
  original: { width: number; height: number } = { width: img.width, height: img.height },
  policy: GatePolicy = QUALITY_POLICY,
): GateReport {
  const findings: GateFinding[] = [];
  const add = (
    code: string, severity: GateSeverity, metric: string, value: number,
    threshold: number | null, message: string, advice: string,
  ) => findings.push({ code, severity, metric, value, threshold, message, advice });

  if (Math.min(original.width, original.height) < policy.minimum_side_px) {
    add("IMAGE_TOO_SMALL", "critical", "min_side_px", Math.min(original.width, original.height),
      policy.minimum_side_px, "Разрешение слишком мало, клетки не различимы.",
      "Снимите кадр в более высоком разрешении.");
  }

  const { width, height } = img;
  const luma = lumaOf(img);
  const sorted = Float64Array.from(luma).sort();

  const blur = creteBlur(luma, width, height);
  if (blur > policy.blur.fail_above) {
    add("BLUR_SEVERE", "critical", "crete_blur", blur, policy.blur.fail_above,
      "Снимок сильно размыт: контуры клеток и ядер не различимы.",
      "Подстройте микровинт фокуса и переснимите.");
  } else if (blur > policy.blur.warn_above) {
    add("BLUR_MODERATE", "warning", "crete_blur", blur, policy.blur.warn_above,
      "Снимок заметно размыт — мелкие детали (гранулы, тромбоциты) теряются.",
      "Уточните фокус; при необходимости переснимите.");
  }

  const ex = policy.exposure;
  let highlights = 0, shadows = 0, sum = 0;
  for (let i = 0; i < luma.length; i++) {
    const v = luma[i];
    if (v >= ex.highlight_level) highlights++;
    if (v <= ex.shadow_level) shadows++;
    sum += v;
  }
  highlights /= luma.length;
  shadows /= luma.length;
  const meanLuma = sum / luma.length;
  if (highlights > ex.highlight_fail_fraction) {
    add("OVEREXPOSED", "critical", "highlight_fraction", highlights, ex.highlight_fail_fraction,
      "Большая часть кадра засвечена: светлые клетки сливаются с фоном.",
      "Уменьшите яркость осветителя или экспозицию камеры.");
  } else if (highlights > ex.highlight_warn_fraction) {
    add("HIGHLIGHTS_CLIPPED", "warning", "highlight_fraction", highlights, ex.highlight_warn_fraction,
      "Часть кадра засвечена.", "Немного уменьшите яркость осветителя.");
  }
  if (shadows > ex.shadow_fail_fraction) {
    add("UNDEREXPOSED", "critical", "shadow_fraction", shadows, ex.shadow_fail_fraction,
      "Кадр слишком тёмный: структура клеток теряется в тенях.",
      "Увеличьте яркость осветителя или откройте диафрагму конденсора.");
  } else if (shadows > ex.shadow_warn_fraction) {
    add("SHADOWS_CLIPPED", "warning", "shadow_fraction", shadows, ex.shadow_warn_fraction,
      "Часть кадра провалена в тень.", "Проверьте равномерность освещения поля.");
  }
  if (!(meanLuma >= ex.mean_luma_warn_low && meanLuma <= ex.mean_luma_warn_high)) {
    add("MEAN_BRIGHTNESS_OFF", "warning", "mean_luma", meanLuma,
      meanLuma < ex.mean_luma_warn_low ? ex.mean_luma_warn_low : ex.mean_luma_warn_high,
      "Средняя яркость кадра вне обычного диапазона для светлопольного мазка.",
      "Настройте свет так, чтобы стекло было светлым, но не белым.");
  }

  const dynamicRange = percentileSorted(sorted, 99) - percentileSorted(sorted, 1);
  if (dynamicRange < policy.contrast.fail_below) {
    add("NO_CONTRAST", "critical", "luma_p99_minus_p1", dynamicRange, policy.contrast.fail_below,
      "В кадре почти нет контраста — клеток не видно.",
      "Проверьте, что в поле есть мазок, и настройте свет и конденсор.");
  } else if (dynamicRange < policy.contrast.warn_below) {
    add("LOW_CONTRAST", "warning", "luma_p99_minus_p1", dynamicRange, policy.contrast.warn_below,
      "Низкий контраст изображения.", "Прикройте апертурную диафрагму или отрегулируйте конденсор.");
  }

  const noise = immerkaerNoise(luma, width, height);
  if (noise > policy.noise.fail_above) {
    add("NOISE_SEVERE", "critical", "immerkaer_sigma", noise, policy.noise.fail_above,
      "Сильный цифровой шум — обычно признак нехватки света.",
      "Добавьте света вместо усиления (gain) камеры.");
  } else if (noise > policy.noise.warn_above) {
    add("NOISE_ELEVATED", "warning", "immerkaer_sigma", noise, policy.noise.warn_above,
      "Заметный цифровой шум.", "Увеличьте освещённость и уменьшите усиление камеры.");
  }
  const blurReliable = noise <= policy.noise.warn_above;
  if (!blurReliable) {
    add("BLUR_UNRELIABLE", "info", "crete_blur", blur, null,
      "Из-за шума оценка резкости ненадёжна: шум маскирует размытие.",
      "Сначала устраните шум, затем проверьте фокус повторно.");
  }

  const colour = colourfulness(img);
  const p80 = percentileSorted(sorted, 80);
  let bgR = 0, bgG = 0, bgB = 0, bgN = 0;
  for (let i = 0, p = 0; i < luma.length; i++, p += 4) {
    if (luma[i] >= p80) {
      bgR += img.data[p]; bgG += img.data[p + 1]; bgB += img.data[p + 2]; bgN++;
    }
  }
  let cast = 0;
  if (bgN) {
    const r = bgR / bgN, g = bgG / bgN, b = bgB / bgN;
    const grey = (r + g + b) / 3;
    cast = Math.sqrt((r - grey) ** 2 + (g - grey) ** 2 + (b - grey) ** 2);
  }
  if (colour < policy.stain.warn_below) {
    add("STAIN_NOT_DETECTED", "warning", "colourfulness", colour, policy.stain.warn_below,
      "Кадр почти бесцветный: окраска не распознана или камера в ч/б режиме.",
      "Проверьте окраску препарата и цветной режим камеры.");
  }
  if (cast > policy.stain.background_cast_warn_above) {
    add("WHITE_BALANCE_CAST", "warning", "background_cast", cast, policy.stain.background_cast_warn_above,
      "Фон стекла окрашен: сбит баланс белого или цвет осветителя.",
      "Зафиксируйте баланс белого по пустому участку стекла.");
  }

  const f = policy.field;
  const background = percentileSorted(sorted, 90);
  let covered = 0;
  for (let i = 0; i < luma.length; i++) if (luma[i] < background - f.foreground_margin_luma) covered++;
  const coverage = covered / luma.length;
  let zone: FieldZone;
  if (coverage < f.empty_coverage_below) {
    zone = "empty";
    add("FIELD_EMPTY", "critical", "cell_coverage", coverage, f.empty_coverage_below,
      "В поле почти нет клеток.", "Сместите стекло к рабочей зоне мазка.");
  } else if (coverage < f.sparse_coverage_below) {
    zone = "sparse";
    add("FIELD_SPARSE", "info", "cell_coverage", coverage, f.sparse_coverage_below,
      "Клеток мало — вероятно, край мазка.", "Для подсчёта лучше сместиться ближе к монослою.");
  } else if (coverage > f.crowded_fail_above) {
    zone = "crowded";
    add("FIELD_CROWDED_SEVERE", "critical", "cell_coverage", coverage, f.crowded_fail_above,
      "Клетки почти сплошь перекрываются — толстая часть мазка.",
      "Сместитесь к тонкой части мазка, где клетки лежат в один слой.");
  } else if (coverage > f.crowded_coverage_above) {
    zone = "crowded";
    add("FIELD_CROWDED", "warning", "cell_coverage", coverage, f.crowded_coverage_above,
      "Много перекрывающихся клеток — ближе к толстой части мазка.",
      "Сместитесь к зоне, где клетки лежат в один слой.");
  } else {
    zone = "monolayer_like";
  }

  const severities = new Set(findings.map((x) => x.severity));
  const verdict: GateVerdict = severities.has("critical")
    ? "retake_required"
    : severities.has("warning")
      ? "retake_recommended"
      : "accept";

  let penalty = 0;
  for (const finding of findings) {
    const category = CATEGORY[finding.code.split("_")[0]] ?? "field";
    const factor = finding.severity === "critical" ? 1 : finding.severity === "warning" ? 0.5 : 0.15;
    penalty += (policy.score_weights[category] ?? 10) * factor;
  }
  const ceiling = { accept: 100, retake_recommended: 79, retake_required: 49 }[verdict];
  // Python's round() is banker's rounding; mirror it so the two never differ by one.
  const raw = 100 - penalty;
  const rounded = Math.abs(raw % 1) === 0.5 ? 2 * Math.round(raw / 2) : Math.round(raw);
  const score = Math.min(Math.max(0, rounded), ceiling);

  return {
    verdict,
    verdict_label: VERDICT_LABEL[verdict],
    score,
    field_zone: zone,
    policy_version: policy.policy_version,
    image: { width_px: original.width, height_px: original.height },
    metrics: {
      crete_blur: blur,
      blur_reliable: blurReliable,
      highlight_fraction: highlights,
      shadow_fraction: shadows,
      mean_luma: meanLuma,
      luma_p99_minus_p1: dynamicRange,
      immerkaer_sigma: noise,
      colourfulness: colour,
      background_cast: cast,
      background_luma: background,
      cell_coverage: coverage,
    },
    findings,
  };
}

/* -------------------------------------------------------- browser entry */

/** Decode any browser image source, scale to the analysis width, assess. */
export async function assessImageSource(
  source: Blob | HTMLImageElement | HTMLCanvasElement | ImageBitmap,
  policy: GatePolicy = QUALITY_POLICY,
): Promise<GateReport> {
  const bitmap =
    source instanceof Blob ? await createImageBitmap(source) : source;
  const nativeWidth = "naturalWidth" in bitmap ? bitmap.naturalWidth : bitmap.width;
  const nativeHeight = "naturalHeight" in bitmap ? bitmap.naturalHeight : bitmap.height;
  const width = policy.analysis_width_px;
  const height = Math.max(1, Math.round((nativeHeight * width) / nativeWidth));
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("Canvas 2D недоступен в этом браузере.");
  context.imageSmoothingEnabled = true;
  context.imageSmoothingQuality = "high";
  context.drawImage(bitmap, 0, 0, width, height);
  const pixels = context.getImageData(0, 0, width, height);
  return assessRgba(pixels, { width: nativeWidth, height: nativeHeight }, policy);
}
