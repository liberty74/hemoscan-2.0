"""HemoScan LIVE: measure flow in a capillary video.

Pipeline, NumPy only so the API container can run it:

1. Stabilise — phase correlation of every frame against the first one
   removes finger / camera shake (whole-pixel shifts).
2. Find the vessel — flowing blood is the part of the scene whose brightness
   keeps changing, so the temporal standard deviation map lights up the
   lumen. It is thresholded (Otsu), thinned (Zhang–Suen) and the longest
   skeleton path becomes the centreline. A caller can supply the centreline
   instead, which is what the browser does when the operator draws it.
3. Kymograph — brightness sampled along the centreline in every frame gives a
   space-time image: moving cells draw diagonal stripes whose slope is speed.
4. Velocity — "shear and align": for a candidate speed v, shift row t of the
   kymograph by v·t. At the true speed the stripes line up and the averaged
   profile keeps its contrast; at any other speed it blurs. The speed with
   the sharpest average wins. Done per segment, because a hairpin's arterial
   and venous limbs flow at different speeds, and in sliding windows for a
   velocity-over-time trace (the cold-exposure demonstration).
5. Events — bright gaps crossing a gate in the middle of the vessel are
   counted as upward threshold crossings of the gate signal, the same way a
   flow cytometer counts particles crossing a laser.

What this is NOT: a white-cell count. A bright gap is the optical proxy used
in the Leuko PointCheck research line; turning event rates into a clinical
measurement requires the validation that work carried out on patients.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .video_quality import assess as assess_video

SCHEMA_VERSION = "hemoscan.live/1.0.0"

LIMITATIONS = (
    "Исследовательский прототип: скорость и частота событий не являются клиническими показателями.",
    "«Событие» — светлый разрыв в потоке эритроцитов. Это оптический прокси, а не подсчёт лейкоцитов.",
    "Скорость в мкм/с требует калибровки масштаба (мкм/пиксель) и точной частоты кадров камеры.",
    "Съёмка пальца — исследование на человеке: только добровольцы с согласием и по правилам конкурса.",
)


# ---------------------------------------------------------------- helpers


def to_gray(frames: np.ndarray, channel: str = "green") -> np.ndarray:
    """(T, H, W[, 3]) -> float (T, H, W).

    The green channel is the default: haemoglobin absorbs strongly around
    540–577 nm, so vessels have the most contrast there.
    """

    frames = np.asarray(frames)
    if frames.ndim == 3:
        return frames.astype(np.float64)
    if channel == "green":
        return frames[..., 1].astype(np.float64)
    return (
        0.299 * frames[..., 0] + 0.587 * frames[..., 1] + 0.114 * frames[..., 2]
    ).astype(np.float64)


def _phase_shift(reference_fft: np.ndarray, image: np.ndarray) -> tuple[int, int]:
    """Integer (dy, dx) that best aligns `image` to the reference."""

    f = np.fft.rfft2(image - image.mean())
    cross = reference_fft * np.conj(f)
    cross /= np.abs(cross) + 1e-9
    corr = np.fft.irfft2(cross, s=image.shape)
    dy, dx = np.unravel_index(int(np.argmax(corr)), corr.shape)
    h, w = corr.shape
    if dy > h // 2:
        dy -= h
    if dx > w // 2:
        dx -= w
    return int(dy), int(dx)


def stabilise(gray: np.ndarray, max_shift: int = 20) -> tuple[np.ndarray, np.ndarray]:
    reference = gray[0]
    reference_fft = np.fft.rfft2(reference - reference.mean())
    shifts = np.zeros((gray.shape[0], 2), dtype=int)
    out = np.empty_like(gray)
    for t in range(gray.shape[0]):
        dy, dx = _phase_shift(reference_fft, gray[t]) if t else (0, 0)
        if abs(dy) > max_shift or abs(dx) > max_shift:
            dy, dx = 0, 0
        shifts[t] = (dy, dx)
        out[t] = np.roll(gray[t], (dy, dx), axis=(0, 1))
    return out, shifts


def _box_blur(image: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return image
    k = 2 * radius + 1
    padded = np.pad(image, radius, mode="edge")
    c = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def _otsu(values: np.ndarray) -> float:
    hist, edges = np.histogram(values, bins=256)
    centres = (edges[:-1] + edges[1:]) / 2
    weight1 = np.cumsum(hist)
    weight2 = np.cumsum(hist[::-1])[::-1]
    mean1 = np.cumsum(hist * centres) / np.maximum(weight1, 1)
    mean2 = (np.cumsum((hist * centres)[::-1]) / np.maximum(weight2[::-1], 1))[::-1]
    between = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    return float(centres[:-1][int(np.argmax(between))])


def _thin(mask: np.ndarray) -> np.ndarray:
    """Zhang–Suen thinning, vectorised."""

    img = mask.astype(np.uint8).copy()
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            P = np.pad(img, 1)
            p2, p3, p4 = P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:]
            p5, p6, p7 = P[2:, 2:], P[2:, 1:-1], P[2:, :-2]
            p8, p9 = P[1:-1, :-2], P[:-2, :-2]
            ring = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            b = sum(ring[:8])
            a = sum(((ring[i] == 0) & (ring[i + 1] == 1)).astype(np.uint8) for i in range(8))
            if step == 0:
                c1 = (p2 * p4 * p6) == 0
                c2 = (p4 * p6 * p8) == 0
            else:
                c1 = (p2 * p4 * p8) == 0
                c2 = (p2 * p6 * p8) == 0
            remove = (img == 1) & (b >= 2) & (b <= 6) & (a == 1) & c1 & c2
            if remove.any():
                img[remove] = 0
                changed = True
    return img.astype(bool)


def _longest_path(skeleton: np.ndarray, start: tuple[int, int]) -> list[tuple[int, int]]:
    """Tree diameter of the skeleton component containing `start`."""

    pixels = set(zip(*np.nonzero(skeleton)))
    if start not in pixels:
        return []

    def neighbours(p):
        y, x = p
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if (dy or dx) and (y + dy, x + dx) in pixels:
                    yield (y + dy, x + dx)

    def bfs(origin):
        parent = {origin: None}
        queue = deque([origin])
        last = origin
        while queue:
            last = queue.popleft()
            for q in neighbours(last):
                if q not in parent:
                    parent[q] = last
                    queue.append(q)
        return last, parent

    far, _ = bfs(start)
    other, parent = bfs(far)
    path = []
    node = other
    while node is not None:
        path.append(node)
        node = parent[node]
    return path


def _resample(points_xy: np.ndarray, smooth: int = 5) -> np.ndarray:
    """Smooth a pixel chain and resample it at 1 px arc-length spacing."""

    if points_xy.shape[0] < 3:
        return points_xy.astype(float)
    if smooth > 1 and points_xy.shape[0] > smooth:
        kernel = np.ones(smooth) / smooth
        pad = smooth // 2
        xs = np.convolve(np.pad(points_xy[:, 0], pad, mode="edge"), kernel, "valid")
        ys = np.convolve(np.pad(points_xy[:, 1], pad, mode="edge"), kernel, "valid")
        points_xy = np.stack([xs, ys], axis=1)
    seg = np.hypot(*np.diff(points_xy, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    grid = np.arange(0.0, s[-1], 1.0)
    return np.stack(
        [np.interp(grid, s, points_xy[:, 0]), np.interp(grid, s, points_xy[:, 1])], axis=1
    )


def find_centerline(stable: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Automatic vessel centreline from motion energy. Returns (N, 2) x, y."""

    motion = _box_blur(stable.std(axis=0), 2)
    margin = 6
    motion[:margin] = 0
    motion[-margin:] = 0
    motion[:, :margin] = 0
    motion[:, -margin:] = 0
    threshold = _otsu(motion[motion > 0])
    mask = motion > threshold
    skeleton = _thin(mask)
    if not skeleton.any():
        return np.zeros((0, 2)), {"vessel_fraction": float(mask.mean())}
    ys, xs = np.nonzero(skeleton)
    strongest = int(np.argmax(motion[ys, xs]))
    chain = _longest_path(skeleton, (int(ys[strongest]), int(xs[strongest])))
    xy = np.array([(x, y) for y, x in chain], dtype=float)
    return _resample(xy), {
        "vessel_fraction": float(mask.mean()),
        "motion_threshold": threshold,
    }


def _bilinear(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = image.shape
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    fx = x - x0
    fy = y - y0
    return (
        image[y0, x0] * (1 - fx) * (1 - fy)
        + image[y0, x0 + 1] * fx * (1 - fy)
        + image[y0 + 1, x0] * (1 - fx) * fy
        + image[y0 + 1, x0 + 1] * fx * fy
    )


def kymograph(stable: np.ndarray, centerline: np.ndarray, half_width: int = 1) -> np.ndarray:
    """Brightness along the centreline for every frame: (T, N)."""

    tangent = np.gradient(centerline, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-9
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    offsets = range(-half_width, half_width + 1)
    rows = np.empty((stable.shape[0], centerline.shape[0]))
    for t in range(stable.shape[0]):
        acc = np.zeros(centerline.shape[0])
        for k in offsets:
            acc += _bilinear(stable[t], centerline[:, 0] + k * normal[:, 0], centerline[:, 1] + k * normal[:, 1])
        rows[t] = acc / len(offsets)
    return rows


def _detrend(k: np.ndarray) -> np.ndarray:
    z = k - k.mean(axis=1, keepdims=True)  # illumination flicker
    z = z - z.mean(axis=0, keepdims=True)  # static structure
    return z / (z.std() + 1e-9)


def _alignment_score(z: np.ndarray, v: float) -> float:
    """Contrast of the kymograph averaged along trajectories of speed v.

    Every sample is dropped into the co-moving coordinate u = s - v·t and the
    samples sharing a u are averaged. Along the true speed they are the same
    piece of blood seen at different times, so the average keeps its
    structure; along a wrong speed it tends to noise. Because z has unit
    variance, pure noise leaves about 1/count of variance in each average —
    that expected floor is subtracted so short, sparsely supported speeds
    cannot win by chance.
    """

    t_count, n = z.shape
    t = np.arange(t_count, dtype=float)[:, None]
    u = np.arange(n, dtype=float)[None, :] - v * t
    u -= float(u.min())
    size = int(np.ceil(u.max())) + 2
    lo = np.floor(u).astype(np.int64)
    frac = u - lo
    lo_flat = lo.ravel()
    w_lo = (1.0 - frac).ravel()
    w_hi = frac.ravel()
    zf = z.ravel()
    total = np.bincount(lo_flat, zf * w_lo, size) + np.bincount(lo_flat + 1, zf * w_hi, size)
    count = np.bincount(lo_flat, w_lo, size) + np.bincount(lo_flat + 1, w_hi, size)
    if count.max() <= 0:
        return 0.0
    valid = count >= max(2.0, 0.5 * count.max())
    if valid.sum() < 8:
        return 0.0
    mean = total[valid] / count[valid]
    noise_floor = float(np.mean(1.0 / count[valid]))
    return float(np.mean(mean**2) - noise_floor)


def estimate_velocity(
    z: np.ndarray,
    *,
    v_max: float = 20.0,
    step: float = 0.5,
    v_range: tuple[float, float] | None = None,
) -> dict[str, float]:
    """Speed along the kymograph in px/frame (sign = direction along path).

    `v_range` narrows the search once the whole-vessel speed is known: a
    segment or a time window cannot plausibly flow the other way or ten
    times faster, and a narrower search is both faster and harder to fool.
    """

    if z.shape[0] < 6 or z.shape[1] < 10:
        return {"velocity": 0.0, "score": 0.0, "sharpness": 0.0}
    low, high = v_range if v_range is not None else (-v_max, v_max)
    candidates = np.arange(low, high + step / 2, step)
    if candidates.size < 3:
        candidates = np.linspace(low, high, 3)
    scores = np.array([_alignment_score(z, v) for v in candidates])
    best = int(np.argmax(scores))
    lo = candidates[max(0, best - 1)]
    hi = candidates[min(candidates.size - 1, best + 1)]
    # Golden-section refinement around the coarse peak.
    phi = (np.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - phi * (b - a), a + phi * (b - a)
    fc, fd = _alignment_score(z, c), _alignment_score(z, d)
    for _ in range(11):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = _alignment_score(z, c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = _alignment_score(z, d)
    v = (a + b) / 2
    peak = max(fc, fd)
    # How far the best speed stands out from the wrong ones, as a robust
    # z-score: a clean capillary scores in the tens, noise scores near zero.
    median = float(np.median(scores))
    spread = float(1.4826 * np.median(np.abs(scores - median))) + 1e-12
    sharpness = float((peak - median) / spread)
    return {"velocity": float(v), "score": float(peak), "sharpness": sharpness}


def count_gate_events(
    z: np.ndarray,
    gate: int,
    *,
    velocity: float,
    half_window: int = 3,
    k_sigma: float = 3.0,
    refractory_frames: int | None = None,
) -> dict[str, Any]:
    """Bright gaps crossing the gate, counted as upward threshold crossings."""

    lo = max(0, gate - half_window)
    hi = min(z.shape[1], gate + half_window + 1)
    signal = z[:, lo:hi].mean(axis=1)
    if signal.size >= 3:
        signal = np.convolve(np.pad(signal, 1, mode="edge"), np.ones(3) / 3, "valid")
    median = float(np.median(signal))
    sigma = float(1.4826 * np.median(np.abs(signal - median))) + 1e-9
    threshold = median + k_sigma * sigma
    if refractory_frames is None:
        refractory_frames = max(2, int(round(8.0 / max(abs(velocity), 0.5))))
    events: list[int] = []
    above = False
    last = -(10**9)
    for t, value in enumerate(signal):
        if value > threshold and not above and t - last >= refractory_frames:
            events.append(t)
            last = t
        above = value > threshold
    return {"frames": events, "threshold": threshold, "signal": signal}


@dataclass
class LiveResult:
    report: dict[str, Any]
    kymograph: np.ndarray  # (T, N) float, raw brightness
    centerline: np.ndarray  # (N, 2)
    mean_frame: np.ndarray  # (H, W)


def analyze(
    frames: np.ndarray,
    *,
    fps: float,
    um_per_px: float | None = None,
    centerline: Sequence[Sequence[float]] | np.ndarray | None = None,
    segments: int = 3,
    window_frames: int = 60,
    v_max: float = 20.0,
) -> LiveResult:
    """Analyse one clip. `frames` is (T, H, W) grey or (T, H, W, 3) RGB."""

    if fps <= 0:
        raise ValueError("fps must be positive.")
    gray = to_gray(frames)
    if gray.shape[0] < 12:
        raise ValueError("Нужно не меньше 12 кадров.")
    stable, shifts = stabilise(gray)

    auto = centerline is None
    info: dict[str, float] = {}
    if auto:
        path, info = find_centerline(stable)
    else:
        path = _resample(np.asarray(centerline, dtype=float), smooth=1)
    if path.shape[0] < 20:
        raise ValueError("Сосуд не найден: укажите линию капилляра вручную.")

    raw = kymograph(stable, path)
    z = _detrend(raw)

    overall = estimate_velocity(z, v_max=v_max)
    direction = 1.0 if overall["velocity"] >= 0 else -1.0
    base = max(abs(overall["velocity"]), 0.5)
    # Same direction as the whole vessel, between a crawl and 2.5x its speed.
    window = sorted((direction * 0.15 * base, direction * min(v_max, 2.5 * base)))
    narrow = (float(window[0]), float(window[1]))

    seg_len = max(20, path.shape[0] // max(1, segments))
    segment_rows = []
    for start in range(0, path.shape[0] - 10, seg_len):
        stop = min(path.shape[0], start + seg_len)
        if stop - start < 20:
            continue
        est = estimate_velocity(z[:, start:stop], v_range=narrow, step=0.25)
        segment_rows.append(
            {
                "from_px": start,
                "to_px": stop,
                "px_per_frame": abs(est["velocity"]),
                "um_per_s": abs(est["velocity"]) * fps * um_per_px if um_per_px else None,
                "sharpness": est["sharpness"],
            }
        )
    if segment_rows:
        weights = np.array([r["to_px"] - r["from_px"] for r in segment_rows], dtype=float)
        speeds = np.array([r["px_per_frame"] for r in segment_rows])
        mean_speed = float((weights * speeds).sum() / weights.sum())
    else:
        mean_speed = abs(overall["velocity"])

    # Velocity over time, measured per segment and length-weighted exactly
    # like the whole-clip figure. A single speed fitted to a short window of
    # the whole hairpin locks onto whichever limb has the most texture.
    timeline = []
    if raw.shape[0] >= window_frames:
        step = max(5, window_frames // 4)
        for start in range(0, raw.shape[0] - window_frames + 1, step):
            total_weight = 0.0
            total_speed = 0.0
            for row in segment_rows or [
                {"from_px": 0, "to_px": path.shape[0], "px_per_frame": mean_speed}
            ]:
                own = max(row["px_per_frame"], 0.5)
                own_range = sorted((direction * 0.15 * own, direction * min(v_max, 2.5 * own)))
                est = estimate_velocity(
                    z[start : start + window_frames, row["from_px"] : row["to_px"]],
                    v_range=(float(own_range[0]), float(own_range[1])),
                    step=0.25,
                )
                weight = float(row["to_px"] - row["from_px"])
                total_weight += weight
                total_speed += weight * abs(est["velocity"])
            speed = total_speed / total_weight
            timeline.append(
                {
                    "t_s": (start + window_frames / 2) / fps,
                    "px_per_frame": speed,
                    "um_per_s": speed * fps * um_per_px if um_per_px else None,
                }
            )

    gate = path.shape[0] // 2
    # Bright gaps are brighter than blood: count on the brightness itself.
    events = count_gate_events(z, gate, velocity=mean_speed)
    duration_s = raw.shape[0] / fps
    mean_frame = stable.mean(axis=0)

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "frames": int(raw.shape[0]),
        "fps": fps,
        "duration_s": duration_s,
        "um_per_px": um_per_px,
        "centerline": {
            "source": "automatic" if auto else "operator",
            "length_px": int(path.shape[0]),
            "points": path[:: max(1, path.shape[0] // 64)].round(1).tolist(),
        },
        "velocity": {
            "px_per_frame": mean_speed,
            "um_per_s": mean_speed * fps * um_per_px if um_per_px else None,
            "direction_along_path": "forward" if direction > 0 else "reverse",
            "segments": segment_rows,
            "timeline": timeline,
            "sharpness": overall["sharpness"],
        },
        "events": {
            "count": len(events["frames"]),
            "per_minute": len(events["frames"]) / duration_s * 60.0,
            "gate_index": gate,
            "frames": events["frames"],
        },
        "quality": {
            "max_stabilisation_shift_px": int(np.abs(shifts).max()),
            "flow_signal_sharpness": overall["sharpness"],
            "reliable": bool(overall["sharpness"] >= 5.0),
            **info,
            "video": assess_video(
                gray=gray,
                mean_frame=mean_frame,
                shifts=shifts,
                centerline=path,
                fps=fps,
                flow_sharpness=overall["sharpness"],
                speed_px_per_frame=mean_speed,
            ),
        },
        "limitations": list(LIMITATIONS),
    }
    return LiveResult(report=report, kymograph=raw, centerline=path, mean_frame=mean_frame)


def kymograph_png(result: LiveResult, *, max_rows: int = 480) -> bytes:
    """Kymograph as a grey PNG: time runs down, the vessel runs across."""

    import io

    from PIL import Image

    k = result.kymograph
    lo, hi = np.percentile(k, [1, 99])
    img = np.clip((k - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    image = Image.fromarray(img)
    if image.height > max_rows:
        image = image.resize((image.width, max_rows))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def overlay_png(result: LiveResult) -> bytes:
    """Mean frame with the centreline and gate drawn on it."""

    import io

    from PIL import Image, ImageDraw

    m = result.mean_frame
    lo, hi = np.percentile(m, [1, 99])
    grey = np.clip((m - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    image = Image.fromarray(grey).convert("RGB")
    draw = ImageDraw.Draw(image)
    pts = [tuple(p) for p in result.centerline[::2]]
    if len(pts) > 1:
        draw.line(pts, fill=(255, 255, 255), width=1)
    gate = result.report["events"]["gate_index"]
    gx, gy = result.centerline[gate]
    draw.ellipse((gx - 4, gy - 4, gx + 4, gy + 4), outline=(255, 255, 255), width=2)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
