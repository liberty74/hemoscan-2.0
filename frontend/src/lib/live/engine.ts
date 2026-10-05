/**
 * HemoScan LIVE — real-time capillary flow engine for the browser.
 *
 * The same method as `src/hemoscan/live` (validated against simulated ground
 * truth in scripts/validate_live.py), sized to run at video rate:
 *
 * - `CapillarySimulator` renders a nailfold hairpin capillary with streaming
 *   red cells and occasional bright gaps, from the same flow-conserving model
 *   the Python validation uses. It knows its own true speed at every moment.
 * - `KymographTracker` samples brightness along a centreline every frame,
 *   estimates speed by "shear and align" on the recent kymograph and counts
 *   bright gaps crossing a gate in the middle of the vessel.
 *
 * Research only: a bright gap is an optical proxy (Bourquard et al., Sci.
 * Rep. 2018), not a white-cell count, and a speed in µm/s needs a calibrated
 * scale and frame rate.
 */

export type Point = { x: number; y: number };

/* ------------------------------------------------------------------ utils */

export function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash1(i: number): number {
  let h = Math.imul(i | 0, 0x27d4eb2d) ^ 0x165667b1;
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  h ^= h >>> 16;
  return ((h >>> 0) / 4294967296) * 2 - 1;
}

/** Smooth 1-D value noise in [-1, 1]: infinite, deterministic, cheap. */
function valueNoise(x: number): number {
  const i = Math.floor(x);
  const f = x - i;
  const u = f * f * (3 - 2 * f);
  return hash1(i) * (1 - u) + hash1(i + 1) * u;
}

/** Resample a polyline at 1 px arc-length spacing. */
export function resamplePath(points: Point[]): Point[] {
  if (points.length < 2) return points.slice();
  const out: Point[] = [points[0]];
  let carry = 0;
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1];
    const b = points[i];
    const len = Math.hypot(b.x - a.x, b.y - a.y);
    if (len === 0) continue;
    let d = 1 - carry;
    while (d <= len) {
      out.push({ x: a.x + ((b.x - a.x) * d) / len, y: a.y + ((b.y - a.y) * d) / len });
      d += 1;
    }
    carry = len - (d - 1);
  }
  return out;
}

/* -------------------------------------------------------------- simulator */

export interface SimulatorParams {
  width: number;
  height: number;
  fps: number;
  umPerPx: number;
  arterialVelocity: number; // px/frame
  arterialWidth: number;
  venousWidth: number;
  limbLength: number;
  limbSeparation: number;
  gapsPerMinute: number;
  gapLength: number; // px, at the arterial limb
  noise: number; // grey levels
  seed: number;
}

export const DEFAULT_SIMULATOR: SimulatorParams = {
  width: 320,
  height: 240,
  fps: 30,
  umPerPx: 1.5,
  arterialVelocity: 6,
  arterialWidth: 7,
  venousWidth: 10,
  limbLength: 150,
  limbSeparation: 44,
  gapsPerMinute: 48,
  gapLength: 9,
  noise: 4,
  seed: 2026,
};

export class CapillarySimulator {
  readonly params: SimulatorParams;
  readonly centerline: Point[];
  private readonly baseVelocity: Float32Array;
  private readonly tau0: Float32Array;
  private readonly lumenPixel: Int32Array;
  private readonly lumenS: Int32Array;
  private readonly lumenAlpha: Float32Array;
  private readonly skin: Uint8ClampedArray;
  private readonly random: () => number;
  private clock = 0;
  private flow = 1;
  private targetFlow = 1;
  private gaps: number[] = [];
  private nextGap = 0;
  frame = 0;
  /** Ground truth: gaps that have crossed the middle of the vessel. */
  truthEvents = 0;
  readonly gateIndex: number;

  constructor(params: Partial<SimulatorParams> = {}) {
    this.params = { ...DEFAULT_SIMULATOR, ...params };
    const p = this.params;
    this.random = mulberry32(p.seed);
    this.centerline = hairpin(p);
    const n = this.centerline.length;
    const width = new Float32Array(n);
    this.baseVelocity = new Float32Array(n);
    this.tau0 = new Float32Array(n);
    for (let s = 0; s < n; s++) {
      const blend = Math.min(1, Math.max(0, (s - p.limbLength) / Math.max(1, n - 2 * p.limbLength)));
      width[s] = p.arterialWidth + (p.venousWidth - p.arterialWidth) * blend;
      // Flow conservation: v · w² is constant along the vessel.
      this.baseVelocity[s] = p.arterialVelocity * (p.arterialWidth / width[s]) ** 2;
      if (s > 0) this.tau0[s] = this.tau0[s - 1] + 1 / this.baseVelocity[s - 1];
    }

    // Map every lumen pixel to its nearest centreline sample, once.
    const pixels: number[] = [];
    const sIndex: number[] = [];
    const alpha: number[] = [];
    const pad = Math.ceil(p.venousWidth) + 2;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const q of this.centerline) {
      minX = Math.min(minX, q.x); maxX = Math.max(maxX, q.x);
      minY = Math.min(minY, q.y); maxY = Math.max(maxY, q.y);
    }
    for (let y = Math.max(0, Math.floor(minY - pad)); y < Math.min(p.height, Math.ceil(maxY + pad)); y++) {
      for (let x = Math.max(0, Math.floor(minX - pad)); x < Math.min(p.width, Math.ceil(maxX + pad)); x++) {
        let best = Infinity;
        let bestS = 0;
        for (let s = 0; s < n; s += 1) {
          const d = (this.centerline[s].x - x) ** 2 + (this.centerline[s].y - y) ** 2;
          if (d < best) {
            best = d;
            bestS = s;
          }
        }
        const dist = Math.sqrt(best);
        const half = width[bestS] / 2;
        if (dist <= half) {
          pixels.push(y * p.width + x);
          sIndex.push(bestS);
          alpha.push(Math.min(1, Math.max(0, (half - dist) / 1.5)));
        }
      }
    }
    this.lumenPixel = Int32Array.from(pixels);
    this.lumenS = Int32Array.from(sIndex);
    this.lumenAlpha = Float32Array.from(alpha);

    // Static skin with a soft texture.
    this.skin = new Uint8ClampedArray(p.width * p.height * 4);
    for (let y = 0; y < p.height; y++) {
      for (let x = 0; x < p.width; x++) {
        const t = valueNoise(x / 7 + 13.1 * valueNoise(y / 9)) * 5 + valueNoise(y / 6 + 3.7) * 3;
        const i = (y * p.width + x) * 4;
        this.skin[i] = 214 + t;
        this.skin[i + 1] = 176 + t;
        this.skin[i + 2] = 160 + t;
        this.skin[i + 3] = 255;
      }
    }
    this.nextGap = -this.tau0[n - 1] - 5 + this.exponentialGap();
    this.gateIndex = Math.floor(n / 2);
  }

  private exponentialGap() {
    const perFrame = this.params.gapsPerMinute / 60 / this.params.fps;
    if (perFrame <= 0) return Infinity;
    const spacing = (2.5 * this.params.gapLength) / this.params.arterialVelocity;
    return spacing - Math.log(1 - this.random()) / perFrame;
  }

  /** Cold exposure: flow eases towards this multiplier. */
  setFlow(multiplier: number) {
    this.targetFlow = Math.min(3, Math.max(0.1, multiplier));
  }

  get flowMultiplier() {
    return this.flow;
  }

  set gapsPerMinute(value: number) {
    this.params.gapsPerMinute = value;
  }

  set noise(value: number) {
    this.params.noise = value;
  }

  /** True path-averaged speed right now, px/frame. */
  trueVelocity(): number {
    let sum = 0;
    for (let s = 0; s < this.baseVelocity.length; s++) sum += this.baseVelocity[s];
    return (sum / this.baseVelocity.length) * this.flow;
  }

  step() {
    this.flow += (this.targetFlow - this.flow) * 0.04;
    const previous = this.clock;
    this.clock += this.flow;
    this.frame++;
    const toGate = this.tau0[this.gateIndex];
    for (const gap of this.gaps) {
      const arrival = gap + toGate;
      if (arrival > previous && arrival <= this.clock) this.truthEvents++;
    }
    const horizon = this.clock + 5;
    while (this.nextGap < horizon) {
      this.gaps.push(this.nextGap);
      this.nextGap += this.exponentialGap();
    }
    const oldest = this.clock - this.tau0[this.tau0.length - 1] - 10;
    this.gaps = this.gaps.filter((g) => g > oldest);
  }

  render(out: ImageData) {
    const p = this.params;
    const data = out.data;
    data.set(this.skin);
    const grainScale = p.arterialVelocity > 0 ? 4 / p.arterialVelocity : 1;
    const sigma = p.gapLength / p.arterialVelocity / 2.5;
    for (let k = 0; k < this.lumenPixel.length; k++) {
      const entry = this.clock - this.tau0[this.lumenS[k]];
      const grain = valueNoise(entry / grainScale) * 0.6 + valueNoise(entry / (grainScale * 0.45) + 91) * 0.4;
      let g = 0;
      for (const gap of this.gaps) {
        const d = (entry - gap) / sigma;
        if (d > -4 && d < 4) g += Math.exp(-0.5 * d * d);
      }
      if (g > 1) g = 1;
      const shade = 1 + 0.22 * grain;
      const r = 118 * shade * (1 - g) + 228 * g;
      const gr = 34 * shade * (1 - g) + 198 * g;
      const b = 44 * shade * (1 - g) + 170 * g;
      const a = this.lumenAlpha[k];
      const i = this.lumenPixel[k] * 4;
      data[i] = data[i] * (1 - a) + r * a;
      data[i + 1] = data[i + 1] * (1 - a) + gr * a;
      data[i + 2] = data[i + 2] * (1 - a) + b * a;
    }
    if (p.noise > 0) {
      const amp = p.noise * 1.7;
      for (let i = 0; i < data.length; i += 4) {
        const n = (this.random() - 0.5) * 2 * amp;
        data[i] += n;
        data[i + 1] += n;
        data[i + 2] += n;
      }
    }
  }
}

function hairpin(p: SimulatorParams): Point[] {
  const cx = p.width / 2;
  const half = p.limbSeparation / 2;
  const bottom = (p.height + p.limbLength) / 2 + 10;
  const top = bottom - p.limbLength;
  const raw: Point[] = [];
  for (let y = bottom; y > top; y -= 1) raw.push({ x: cx - half, y });
  const arc = Math.floor(Math.PI * half);
  for (let k = 0; k <= arc; k++) {
    const angle = Math.PI - (Math.PI * k) / arc;
    raw.push({ x: cx + half * Math.cos(angle), y: top - half * Math.sin(angle) });
  }
  for (let y = top; y < bottom; y += 1) raw.push({ x: cx + half, y });
  return resamplePath(raw);
}

/* ---------------------------------------------------------------- tracker */

export interface VelocityEstimate {
  pxPerFrame: number;
  sharpness: number;
  direction: 1 | -1;
  segments: number[];
}

export class KymographTracker {
  readonly path: Point[];
  readonly gate: number;
  readonly maxRows: number;
  private readonly normals: Point[];
  rows: Float32Array[] = [];
  private gateHistory: number[] = [];
  private above = false;
  private lastEvent = -1e9;
  private frame = 0;
  events: number[] = []; // frame numbers of counted events

  constructor(path: Point[], maxRows = 240) {
    this.path = resamplePath(path);
    this.gate = Math.floor(this.path.length / 2);
    this.maxRows = maxRows;
    this.normals = this.path.map((_, i) => {
      const a = this.path[Math.max(0, i - 2)];
      const b = this.path[Math.min(this.path.length - 1, i + 2)];
      const len = Math.hypot(b.x - a.x, b.y - a.y) || 1;
      return { x: -(b.y - a.y) / len, y: (b.x - a.x) / len };
    });
  }

  /** Sample the green channel along the centreline (haemoglobin contrast). */
  push(data: Uint8ClampedArray, width: number, height: number, refractory = 3) {
    const n = this.path.length;
    const row = new Float32Array(n);
    const sample = (x: number, y: number) => {
      const cx = Math.min(width - 1.001, Math.max(0, x));
      const cy = Math.min(height - 1.001, Math.max(0, y));
      const x0 = Math.floor(cx), y0 = Math.floor(cy);
      const fx = cx - x0, fy = cy - y0;
      const i00 = (y0 * width + x0) * 4 + 1;
      const i10 = i00 + 4;
      const i01 = i00 + width * 4;
      const i11 = i01 + 4;
      return (
        data[i00] * (1 - fx) * (1 - fy) + data[i10] * fx * (1 - fy) +
        data[i01] * (1 - fx) * fy + data[i11] * fx * fy
      );
    };
    for (let s = 0; s < n; s++) {
      const q = this.path[s];
      const nn = this.normals[s];
      row[s] = (sample(q.x - nn.x, q.y - nn.y) + sample(q.x, q.y) + sample(q.x + nn.x, q.y + nn.y)) / 3;
    }
    this.rows.push(row);
    if (this.rows.length > this.maxRows) this.rows.shift();
    this.frame++;

    // Gate signal: brightness at the gate relative to the whole vessel now.
    let mean = 0;
    for (let s = 0; s < n; s++) mean += row[s];
    mean /= n;
    let gateValue = 0;
    let count = 0;
    for (let s = Math.max(0, this.gate - 3); s <= Math.min(n - 1, this.gate + 3); s++) {
      gateValue += row[s] - mean;
      count++;
    }
    gateValue /= count;
    this.gateHistory.push(gateValue);
    if (this.gateHistory.length > 180) this.gateHistory.shift();
    if (this.gateHistory.length >= 30) {
      const sorted = [...this.gateHistory].sort((a, b) => a - b);
      const median = sorted[sorted.length >> 1];
      const deviations = sorted.map((v) => Math.abs(v - median)).sort((a, b) => a - b);
      const sigma = 1.4826 * deviations[deviations.length >> 1] + 1e-6;
      const threshold = median + 3 * sigma;
      const isAbove = gateValue > threshold;
      if (isAbove && !this.above && this.frame - this.lastEvent >= refractory) {
        this.events.push(this.frame);
        this.lastEvent = this.frame;
      }
      this.above = isAbove;
    }
  }

  get frameCount() {
    return this.frame;
  }

  eventsPerMinute(fps: number, windowFrames = fps * 20): number {
    const since = this.frame - windowFrames;
    const recent = this.events.filter((f) => f > since).length;
    const span = Math.min(this.frame, windowFrames) / fps;
    return span > 0 ? (recent / span) * 60 : 0;
  }

  reset() {
    this.rows = [];
    this.gateHistory = [];
    this.events = [];
    this.frame = 0;
    this.lastEvent = -1e9;
    this.above = false;
  }

  /** Shear-and-align speed estimate over the last `windowRows` frames. */
  estimate(windowRows = 60, vMax = 16): VelocityEstimate | null {
    const t = Math.min(windowRows, this.rows.length);
    const n = this.path.length;
    if (t < 20 || n < 30) return null;
    const z = detrend(this.rows.slice(this.rows.length - t), n);
    const overall = searchVelocity(z, t, n, 0, n, -vMax, vMax, 0.5);
    const direction: 1 | -1 = overall.velocity >= 0 ? 1 : -1;
    const base = Math.max(Math.abs(overall.velocity), 0.5);
    const lo = direction > 0 ? 0.15 * base : -Math.min(vMax, 2.5 * base);
    const hi = direction > 0 ? Math.min(vMax, 2.5 * base) : -0.15 * base;
    const segments: number[] = [];
    const segLen = Math.floor(n / 3);
    let weighted = 0;
    let total = 0;
    for (let k = 0; k < 3; k++) {
      const from = k * segLen;
      const to = k === 2 ? n : from + segLen;
      const est = searchVelocity(z, t, n, from, to, lo, hi, 0.25);
      segments.push(Math.abs(est.velocity));
      weighted += Math.abs(est.velocity) * (to - from);
      total += to - from;
    }
    return { pxPerFrame: weighted / total, sharpness: overall.sharpness, direction, segments };
  }
}

function detrend(rows: Float32Array[], n: number): Float64Array {
  const t = rows.length;
  const z = new Float64Array(t * n);
  for (let r = 0; r < t; r++) {
    let mean = 0;
    for (let s = 0; s < n; s++) mean += rows[r][s];
    mean /= n;
    for (let s = 0; s < n; s++) z[r * n + s] = rows[r][s] - mean;
  }
  for (let s = 0; s < n; s++) {
    let mean = 0;
    for (let r = 0; r < t; r++) mean += z[r * n + s];
    mean /= t;
    for (let r = 0; r < t; r++) z[r * n + s] -= mean;
  }
  let sq = 0;
  for (let i = 0; i < z.length; i++) sq += z[i] * z[i];
  const std = Math.sqrt(sq / z.length) || 1;
  for (let i = 0; i < z.length; i++) z[i] /= std;
  return z;
}

function alignmentScore(z: Float64Array, t: number, n: number, from: number, to: number, v: number): number {
  const width = to - from;
  const shift = v >= 0 ? v * (t - 1) : 0;
  const size = Math.ceil(width + Math.abs(v) * (t - 1)) + 3;
  const total = new Float64Array(size);
  const count = new Float64Array(size);
  for (let r = 0; r < t; r++) {
    const offset = shift - v * r;
    const base = r * n;
    for (let s = from; s < to; s++) {
      const u = s - from + offset;
      const lo = Math.floor(u);
      const f = u - lo;
      const value = z[base + s];
      total[lo] += value * (1 - f);
      count[lo] += 1 - f;
      total[lo + 1] += value * f;
      count[lo + 1] += f;
    }
  }
  let maxCount = 0;
  for (let i = 0; i < size; i++) if (count[i] > maxCount) maxCount = count[i];
  const floor = Math.max(2, 0.5 * maxCount);
  let sum = 0;
  let noise = 0;
  let valid = 0;
  for (let i = 0; i < size; i++) {
    if (count[i] >= floor) {
      const mean = total[i] / count[i];
      sum += mean * mean;
      noise += 1 / count[i];
      valid++;
    }
  }
  if (valid < 8) return 0;
  return sum / valid - noise / valid;
}

function searchVelocity(
  z: Float64Array, t: number, n: number, from: number, to: number,
  low: number, high: number, step: number,
): { velocity: number; sharpness: number } {
  const candidates: number[] = [];
  for (let v = low; v <= high + step / 2; v += step) candidates.push(v);
  const scores = candidates.map((v) => alignmentScore(z, t, n, from, to, v));
  let best = 0;
  for (let i = 1; i < scores.length; i++) if (scores[i] > scores[best]) best = i;
  let a = candidates[Math.max(0, best - 1)];
  let b = candidates[Math.min(candidates.length - 1, best + 1)];
  const phi = (Math.sqrt(5) - 1) / 2;
  let c = b - phi * (b - a);
  let d = a + phi * (b - a);
  let fc = alignmentScore(z, t, n, from, to, c);
  let fd = alignmentScore(z, t, n, from, to, d);
  for (let i = 0; i < 9; i++) {
    if (fc > fd) {
      b = d; d = c; fd = fc; c = b - phi * (b - a); fc = alignmentScore(z, t, n, from, to, c);
    } else {
      a = c; c = d; fc = fd; d = a + phi * (b - a); fd = alignmentScore(z, t, n, from, to, d);
    }
  }
  const sorted = [...scores].sort((x, y) => x - y);
  const median = sorted[sorted.length >> 1];
  const deviations = sorted.map((x) => Math.abs(x - median)).sort((x, y) => x - y);
  const spread = 1.4826 * deviations[deviations.length >> 1] + 1e-12;
  return { velocity: (a + b) / 2, sharpness: (Math.max(fc, fd) - median) / spread };
}

/** Paint the kymograph: time runs down, the vessel runs across. */
export function drawKymograph(tracker: KymographTracker, target: ImageData) {
  const rows = tracker.rows;
  const n = tracker.path.length;
  const out = target.data;
  out.fill(0);
  if (!rows.length) return;
  // Robust contrast: bright gaps are rare outliers, and stretching to the
  // full min–max would crush the red-cell texture into black.
  const sample: number[] = [];
  for (const row of rows.slice(-60)) {
    for (let s = 0; s < n; s += 3) sample.push(row[s]);
  }
  sample.sort((a, b) => a - b);
  const lo = sample[Math.floor(sample.length * 0.02)];
  const hi = sample[Math.floor(sample.length * 0.97)];
  const range = Math.max(1, hi - lo);
  const offset = target.height - rows.length;
  for (let r = 0; r < rows.length; r++) {
    const y = r + offset;
    if (y < 0) continue;
    for (let x = 0; x < target.width; x++) {
      const s = Math.min(n - 1, Math.floor((x / target.width) * n));
      const v = Math.max(0, Math.min(255, ((rows[r][s] - lo) / range) * 255));
      const i = (y * target.width + x) * 4;
      out[i] = v;
      out[i + 1] = v;
      out[i + 2] = v;
      out[i + 3] = 255;
    }
  }
}
