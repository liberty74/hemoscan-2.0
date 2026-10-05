/**
 * Checks the browser LIVE engine against the simulator's own ground truth,
 * the same test the Python analyser passes in tests/test_live_analyzer.py.
 *
 *   node scripts/check-live.ts
 */

import { CapillarySimulator, KymographTracker } from "../src/lib/live/engine.ts";

let failures = 0;
function expect(label: string, ok: boolean, detail: string) {
  console.log(`${ok ? "ok  " : "FAIL"} ${label}: ${detail}`);
  if (!ok) failures++;
}

function run(arterialVelocity: number, noise: number, frames = 180, cold = false) {
  const sim = new CapillarySimulator({ arterialVelocity, noise, seed: 7 });
  const { width, height } = sim.params;
  const image = { data: new Uint8ClampedArray(width * height * 4), width, height } as unknown as ImageData;
  const tracker = new KymographTracker(sim.centerline, 240);
  const speeds: number[] = [];
  const truths: number[] = [];
  const started = performance.now();
  for (let f = 0; f < frames; f++) {
    if (cold) sim.setFlow(f > frames / 3 && f < (2 * frames) / 3 ? 0.33 : 1);
    sim.step();
    sim.render(image);
    tracker.push(image.data, width, height, Math.max(2, Math.round(8 / arterialVelocity)));
    if (f >= 59 && f % 15 === 0) {
      const est = tracker.estimate(60);
      if (est) {
        speeds.push(est.pxPerFrame);
        truths.push(sim.trueVelocity());
      }
    }
  }
  const ms = (performance.now() - started) / frames;
  return { sim, tracker, speeds, truths, ms };
}

for (const [v, noise] of [[4, 3], [6, 4], [9, 6]] as const) {
  const { sim, tracker, speeds, truths, ms } = run(v, noise);
  const est = tracker.estimate(120)!;
  const truth = sim.trueVelocity();
  const err = Math.abs(est.pxPerFrame - truth) / truth;
  expect(
    `speed v=${v} noise=${noise}`,
    err < 0.12,
    `measured ${est.pxPerFrame.toFixed(2)} vs true ${truth.toFixed(2)} px/frame (${(err * 100).toFixed(1)}%), ${ms.toFixed(1)} ms/frame incl. render`,
  );
  expect(
    `limbs v=${v}`,
    Math.max(...est.segments) > 1.6 * Math.min(...est.segments),
    `segments ${est.segments.map((s) => s.toFixed(2)).join(" / ")}`,
  );
  expect(
    `events v=${v}`,
    Math.abs(tracker.events.length - sim.truthEvents) <= 1,
    `counted ${tracker.events.length}, true ${sim.truthEvents}`,
  );
  void speeds;
  void truths;
}

{
  const { speeds } = run(6, 4, 300, true);
  const min = Math.min(...speeds);
  const max = Math.max(...speeds);
  expect("cold test drop visible", min < 0.6 * max, `min ${min.toFixed(2)} max ${max.toFixed(2)}`);
}

if (failures) {
  console.error(`${failures} LIVE engine checks failed.`);
  process.exit(1);
}
console.log("LIVE engine (TypeScript): all checks passed.");
