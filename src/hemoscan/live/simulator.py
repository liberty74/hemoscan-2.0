"""Synthetic nailfold-capillary videos with a known ground truth.

A capillary seen at the nailfold is a hairpin: a thin arterial limb, an apex
and a wider venous limb. Red cells stream through it as a dark, grainy
texture; a passing white cell (or a plasma gap) shows as a short bright
segment moving with the flow — the "optical absorption gap" used by
Bourquard et al. (Sci. Rep. 2018) to detect neutropenia without a blood draw.

The simulator exists so the analyser can be *measured* before any human
finger or hardware is involved: every frame comes with the true velocity at
every point of the vessel and the exact list of gap events.

Physics kept deliberately simple and explicit:

* Flow is conserved along the vessel, so local speed is inversely
  proportional to lumen cross-section: v(s) = v_arterial * (w_a / w(s))**2.
* Time-varying flow (for the cold-exposure demonstration) scales the whole
  vessel by f(t). Using the travel time tau0(s) = integral ds / v0(s) and the
  flow "clock" Theta(t) = integral f dt, the material passing point s at time
  t entered at clock value Theta(t) - tau0(s). Texture and gaps are defined on
  that entry clock, so they advect exactly with the local speed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class CapillaryParams:
    width_px: int = 320
    height_px: int = 240
    frames: int = 240
    fps: float = 30.0
    um_per_px: float = 1.5
    arterial_velocity_px: float = 6.0  # px/frame in the arterial limb
    arterial_width_px: float = 7.0
    venous_width_px: float = 10.0
    limb_length_px: float = 150.0
    limb_separation_px: float = 44.0
    gap_rate_per_s: float = 0.8  # bright gap events entering the vessel
    gap_length_px: float = 9.0  # at the arterial limb
    rbc_grain_px: float = 4.0  # spatial scale of the red-cell texture
    noise_sigma: float = 4.0  # sensor noise, grey levels
    jitter_px: float = 0.0  # camera / finger shake amplitude
    flicker: float = 0.0  # relative illumination flicker
    seed: int = 7
    # Optional multiplier f(frame) on flow, e.g. a cold test.
    flow_schedule: Callable[[np.ndarray], np.ndarray] | None = field(
        default=None, compare=False, repr=False
    )


@dataclass
class CapillaryTruth:
    params: dict
    centerline: np.ndarray  # (N, 2) x, y at 1 px spacing, flow direction
    width_along_path: np.ndarray  # (N,)
    base_velocity_along_path: np.ndarray  # (N,) px/frame at f = 1
    flow_multiplier: np.ndarray  # (frames,)
    gap_entry_clock: np.ndarray  # gap event times on the entry clock (frames)
    gate_index: int
    gap_passes_gate: np.ndarray  # frame at which each gap crosses the gate
    jitter: np.ndarray  # (frames, 2) applied shifts

    def mean_velocity_px(self) -> float:
        """Path-averaged speed over the whole clip, px/frame."""

        return float(self.base_velocity_along_path.mean() * self.flow_multiplier.mean())

    def segment_velocity_px(self, start: int, stop: int) -> float:
        return float(
            self.base_velocity_along_path[start:stop].mean() * self.flow_multiplier.mean()
        )

    def events_through_gate(self) -> int:
        frames = self.flow_multiplier.size
        return int(((self.gap_passes_gate >= 0) & (self.gap_passes_gate < frames)).sum())

    def summary(self) -> dict:
        return {
            "params": self.params,
            "mean_velocity_px_per_frame": self.mean_velocity_px(),
            "events_through_gate": self.events_through_gate(),
            "path_length_px": int(self.centerline.shape[0]),
        }


def _hairpin(params: CapillaryParams) -> np.ndarray:
    """Centreline at 1 px spacing: up the left limb, over the apex, down."""

    cx = params.width_px / 2.0
    half = params.limb_separation_px / 2.0
    bottom = (params.height_px + params.limb_length_px) / 2.0 + 10
    top = bottom - params.limb_length_px
    points = []
    # Arterial limb, bottom -> top on the left.
    for y in np.arange(bottom, top, -1.0):
        points.append((cx - half, y))
    # Apex, a half circle over the top.
    arc = int(np.pi * half)
    for k in range(arc + 1):
        angle = np.pi - np.pi * k / arc
        points.append((cx + half * np.cos(angle), top - half * np.sin(angle)))
    # Venous limb, top -> bottom on the right.
    for y in np.arange(top, bottom, 1.0):
        points.append((cx + half, y))
    raw = np.asarray(points, dtype=float)
    seg = np.hypot(*np.diff(raw, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    grid = np.arange(0.0, s[-1], 1.0)
    return np.stack([np.interp(grid, s, raw[:, 0]), np.interp(grid, s, raw[:, 1])], axis=1)


def _smooth_noise(rng: np.random.Generator, n: int, scale: float) -> np.ndarray:
    """Unit-variance noise with a Gaussian correlation length of `scale` samples."""

    white = rng.standard_normal(n + int(8 * scale) + 1)
    radius = max(1, int(3 * scale))
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (x / max(scale, 1e-6)) ** 2)
    kernel /= kernel.sum()
    smooth = np.convolve(white, kernel, mode="same")[:n]
    return (smooth - smooth.mean()) / (smooth.std() + 1e-9)


def simulate(params: CapillaryParams | None = None) -> tuple[np.ndarray, CapillaryTruth]:
    """Render a clip. Returns (frames uint8 [T, H, W, 3], truth)."""

    p = params or CapillaryParams()
    rng = np.random.default_rng(p.seed)
    T, H, W = p.frames, p.height_px, p.width_px

    centerline = _hairpin(p)
    n = centerline.shape[0]
    s = np.arange(n, dtype=float)
    limb = p.limb_length_px
    # Width grows from arterial to venous through the apex.
    blend = np.clip((s - limb) / max(1.0, n - 2 * limb), 0.0, 1.0)
    width = p.arterial_width_px + (p.venous_width_px - p.arterial_width_px) * blend
    base_velocity = p.arterial_velocity_px * (p.arterial_width_px / width) ** 2
    tau0 = np.concatenate([[0.0], np.cumsum(1.0 / base_velocity[:-1])])  # frames

    frame_index = np.arange(T, dtype=float)
    flow = (
        np.clip(np.asarray(p.flow_schedule(frame_index), dtype=float), 0.05, 5.0)
        if p.flow_schedule is not None
        else np.ones(T)
    )
    clock = np.concatenate([[0.0], np.cumsum(flow[:-1])])  # Theta(t), frames

    # Entry-clock signals, sampled finely so interpolation stays smooth.
    step = 0.05
    clock_min = clock[0] - tau0[-1] - 5.0
    clock_max = clock[-1] + 5.0
    grid = np.arange(clock_min, clock_max, step)
    grain_frames = p.rbc_grain_px / p.arterial_velocity_px
    rbc = _smooth_noise(rng, grid.size, grain_frames / step)

    duration_clock = clock_max - clock_min
    expected = p.gap_rate_per_s / p.fps * duration_clock
    count = rng.poisson(max(expected, 0.0))
    entries = np.sort(rng.uniform(clock_min + 2.0, clock_max - 2.0, size=count))
    # Keep gaps from overlapping so each is one countable event.
    min_spacing = 2.5 * p.gap_length_px / p.arterial_velocity_px
    kept: list[float] = []
    for value in entries:
        if not kept or value - kept[-1] >= min_spacing:
            kept.append(float(value))
    entries = np.asarray(kept)
    gap_len_clock = p.gap_length_px / p.arterial_velocity_px
    gap = np.zeros(grid.size)
    for value in entries:
        gap += np.exp(-0.5 * ((grid - value) / (gap_len_clock / 2.5)) ** 2)
    gap = np.clip(gap, 0.0, 1.0)

    # Pixels inside the lumen, each tied to its nearest centreline sample.
    ys, xs = np.mgrid[0:H, 0:W]
    pad = int(p.venous_width_px) + 2
    x0 = int(max(0, centerline[:, 0].min() - pad))
    x1 = int(min(W, centerline[:, 0].max() + pad + 1))
    y0 = int(max(0, centerline[:, 1].min() - pad))
    y1 = int(min(H, centerline[:, 1].max() + pad + 1))
    sub_x = xs[y0:y1, x0:x1].ravel().astype(float)
    sub_y = ys[y0:y1, x0:x1].ravel().astype(float)
    best_d = np.full(sub_x.size, np.inf)
    best_i = np.zeros(sub_x.size, dtype=int)
    for chunk in range(0, n, 64):
        cl = centerline[chunk : chunk + 64]
        d = np.hypot(sub_x[:, None] - cl[None, :, 0], sub_y[:, None] - cl[None, :, 1])
        idx = d.argmin(axis=1)
        dmin = d[np.arange(d.shape[0]), idx]
        better = dmin < best_d
        best_d[better] = dmin[better]
        best_i[better] = idx[better] + chunk
    half_w = width[best_i] / 2.0
    inside = best_d <= half_w
    edge = np.clip((half_w - best_d) / 1.5, 0.0, 1.0)  # soft vessel wall
    lumen_rows = (sub_y[inside]).astype(int)
    lumen_cols = (sub_x[inside]).astype(int)
    lumen_s = best_i[inside]
    lumen_alpha = edge[inside]
    lumen_tau = tau0[lumen_s]

    # Skin background: warm, softly textured, static.
    skin = np.empty((H, W, 3))
    base_tone = np.array([214.0, 176.0, 160.0])
    texture = _smooth_noise(rng, H * W, 6.0).reshape(H, W) * 6.0
    skin[:] = base_tone
    skin += texture[..., None]

    blood = np.array([118.0, 34.0, 44.0])
    plasma = np.array([228.0, 198.0, 170.0])

    jitter = np.zeros((T, 2))
    if p.jitter_px > 0:
        jitter = np.stack(
            [
                _smooth_noise(rng, T, 4.0) * p.jitter_px,
                _smooth_noise(rng, T, 4.0) * p.jitter_px,
            ],
            axis=1,
        )

    frames = np.empty((T, H, W, 3), dtype=np.uint8)
    for t in range(T):
        entry = clock[t] - lumen_tau
        grain = np.interp(entry, grid, rbc)
        g = np.interp(entry, grid, gap)
        rbc_colour = blood[None, :] * (1.0 + 0.18 * grain[:, None])
        colour = rbc_colour * (1.0 - g[:, None]) + plasma[None, :] * g[:, None]
        frame = skin.copy()
        region = frame[lumen_rows, lumen_cols]
        a = lumen_alpha[:, None]
        frame[lumen_rows, lumen_cols] = region * (1.0 - a) + colour * a
        if p.flicker:
            frame *= 1.0 + p.flicker * np.sin(2 * np.pi * t / 17.0)
        if p.jitter_px > 0:
            dx, dy = (int(round(v)) for v in jitter[t])
            frame = np.roll(frame, (dy, dx), axis=(0, 1))
        if p.noise_sigma:
            frame = frame + rng.normal(0.0, p.noise_sigma, frame.shape)
        frames[t] = np.clip(frame, 0, 255).astype(np.uint8)

    gate = n // 2
    # A gap reaches the gate when clock(t) = entry + tau0(gate).
    passes = np.interp(entries + tau0[gate], clock, frame_index, left=-1.0, right=float(T))
    passes[(entries + tau0[gate]) > clock[-1]] = float(T)

    params_dict = {k: v for k, v in asdict(p).items() if k != "flow_schedule"}
    params_dict["flow_schedule"] = p.flow_schedule is not None
    truth = CapillaryTruth(
        params=params_dict,
        centerline=centerline,
        width_along_path=width,
        base_velocity_along_path=base_velocity,
        flow_multiplier=flow,
        gap_entry_clock=entries,
        gate_index=gate,
        gap_passes_gate=passes,
        jitter=jitter,
    )
    return frames, truth


def cold_test_schedule(frames: int, *, drop_to: float = 0.33) -> Callable[[np.ndarray], np.ndarray]:
    """Flow falls to `drop_to` in the middle third of the clip, then recovers.

    Shape only, for demonstration: Hahn & Shore (J. Physiol. 1994) report the
    median nailfold capillary cell velocity falling from 671 to 221 µm/s under
    local cooling — a similar relative drop.
    """

    def schedule(t: np.ndarray) -> np.ndarray:
        third = frames / 3.0
        ramp = np.clip((t - third) / (third * 0.35), 0.0, 1.0)
        recover = np.clip((t - 2 * third) / (third * 0.35), 0.0, 1.0)
        return 1.0 - (1.0 - drop_to) * ramp * (1.0 - recover)

    return schedule
