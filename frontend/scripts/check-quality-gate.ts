/**
 * Cross-checks the browser Quality Gate against the Python gate.
 *
 * Frames are regenerated here with the same integer-exact procedure as
 * scripts/export_quality_gate_vectors.py (LCG, disc rasterisation, integer box
 * blur), so both implementations judge identical pixels. Verdict, score,
 * zone, finding codes and every metric must match.
 *
 *   node scripts/check-quality-gate.ts
 */

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { assessRgba } from "../src/lib/qualityGate.ts";

interface Case {
  name: string;
  seed: number;
  cells: number;
  blur_passes: number;
  noise: number;
  gain: number;
  cast: [number, number, number];
  grey: boolean;
}

const vectorsPath = fileURLToPath(new URL("../../configs/quality_gate_vectors.json", import.meta.url));
const vectors = JSON.parse(readFileSync(vectorsPath, "utf-8"));
const WIDTH: number = vectors.width;
const HEIGHT: number = vectors.height;

class Lcg {
  state: number;
  constructor(seed: number) {
    this.state = seed >>> 0;
  }
  next(): number {
    this.state = (Math.imul(1664525, this.state) + 1013904223) >>> 0;
    return this.state;
  }
}

function generate(c: Case): Uint8ClampedArray {
  const rng = new Lcg(c.seed);
  let img = new Int32Array(WIDTH * HEIGHT * 3);
  for (let i = 0; i < WIDTH * HEIGHT; i++) {
    img[i * 3] = 226;
    img[i * 3 + 1] = 221;
    img[i * 3 + 2] = 214;
  }
  const disc = (cx: number, cy: number, r: number, colour: [number, number, number]) => {
    const r2 = r * r;
    for (let y = Math.max(0, cy - r); y <= Math.min(HEIGHT - 1, cy + r); y++) {
      for (let x = Math.max(0, cx - r); x <= Math.min(WIDTH - 1, cx + r); x++) {
        if ((x - cx) ** 2 + (y - cy) ** 2 <= r2) {
          const p = (y * WIDTH + x) * 3;
          img[p] = colour[0];
          img[p + 1] = colour[1];
          img[p + 2] = colour[2];
        }
      }
    }
  };
  for (let i = 0; i < c.cells; i++) {
    const cx = rng.next() % WIDTH;
    const cy = rng.next() % HEIGHT;
    const r = 17 + (rng.next() % 7);
    disc(cx, cy, r, [204, 138, 150]);
    disc(cx, cy, Math.floor(r / 2), [218, 170, 176]);
  }
  if (c.cells) disc(320, 240, 24, [112, 70, 160]);

  for (let pass = 0; pass < c.blur_passes; pass++) {
    const out = new Int32Array(img.length);
    for (let y = 0; y < HEIGHT; y++) {
      for (let x = 0; x < WIDTH; x++) {
        let count = 0;
        const sum = [0, 0, 0];
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const yy = y + dy;
            const xx = x + dx;
            if (yy < 0 || yy >= HEIGHT || xx < 0 || xx >= WIDTH) continue;
            count++;
            const p = (yy * WIDTH + xx) * 3;
            sum[0] += img[p];
            sum[1] += img[p + 1];
            sum[2] += img[p + 2];
          }
        }
        const q = (y * WIDTH + x) * 3;
        out[q] = Math.floor(sum[0] / count);
        out[q + 1] = Math.floor(sum[1] / count);
        out[q + 2] = Math.floor(sum[2] / count);
      }
    }
    img = out;
  }
  if (c.gain !== 100) for (let i = 0; i < img.length; i++) img[i] = Math.min(255, Math.floor((img[i] * c.gain) / 100));
  if (c.cast.some((v) => v !== 100)) {
    for (let i = 0; i < img.length; i++) img[i] = Math.min(255, Math.floor((img[i] * c.cast[i % 3]) / 100));
  }
  if (c.grey) {
    for (let i = 0; i < WIDTH * HEIGHT; i++) {
      const p = i * 3;
      const g = Math.floor((299 * img[p] + 587 * img[p + 1] + 114 * img[p + 2]) / 1000);
      img[p] = img[p + 1] = img[p + 2] = g;
    }
  }
  if (c.noise) {
    const span = 2 * c.noise + 1;
    for (let i = 0; i < img.length; i++) {
      img[i] = Math.min(255, Math.max(0, img[i] + ((rng.next() % span) - c.noise)));
    }
  }
  const rgba = new Uint8ClampedArray(WIDTH * HEIGHT * 4);
  for (let i = 0; i < WIDTH * HEIGHT; i++) {
    rgba[i * 4] = img[i * 3];
    rgba[i * 4 + 1] = img[i * 3 + 1];
    rgba[i * 4 + 2] = img[i * 3 + 2];
    rgba[i * 4 + 3] = 255;
  }
  return rgba;
}

let failures = 0;
let checks = 0;
const fail = (msg: string) => {
  failures++;
  console.error("FAIL " + msg);
};

for (const vector of vectors.vectors) {
  const c: Case = vector.case;
  const expected = vector.expected;
  const report = assessRgba({ width: WIDTH, height: HEIGHT, data: generate(c) });
  const name = c.name;
  checks++;
  if (report.verdict !== expected.verdict) fail(`${name}: verdict ${report.verdict} != ${expected.verdict}`);
  checks++;
  if (report.score !== expected.score) fail(`${name}: score ${report.score} != ${expected.score}`);
  checks++;
  if (report.field_zone !== expected.field_zone) fail(`${name}: zone ${report.field_zone} != ${expected.field_zone}`);
  const codes = report.findings.map((f) => f.code).sort();
  checks++;
  if (JSON.stringify(codes) !== JSON.stringify(expected.codes)) {
    fail(`${name}: codes ${codes.join(",")} != ${expected.codes.join(",")}`);
  }
  for (const [key, value] of Object.entries(expected.metrics as Record<string, number>)) {
    checks++;
    const got = (report.metrics as unknown as Record<string, number>)[key];
    const tolerance = Math.max(1e-6, Math.abs(value) * 1e-6);
    if (!(Math.abs(got - value) <= tolerance)) fail(`${name}: ${key} ${got} != ${value}`);
  }
}

if (failures) {
  console.error(`${failures} of ${checks} Quality Gate checks failed.`);
  process.exit(1);
}
console.log(`Quality Gate (TypeScript): ${checks} checks passed against the Python gate.`);
