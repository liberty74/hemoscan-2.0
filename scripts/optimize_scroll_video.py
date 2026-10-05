"""Re-encode a clip so it can be scrubbed by the scroll position.

A normal MP4 stores one keyframe every few seconds and rebuilds everything
between them from the preceding frames. Seeking forward is cheap; seeking
*backward* is not, because the decoder has to jump to the previous keyframe and
replay up to the target. Setting `currentTime` twice a frame while someone
scrolls up turns that into a stutter no amount of JavaScript can smooth out.

The fix is in the file, not the player: encode every frame as a keyframe
(`-g 1`), so any timestamp is reachable in one decode with no history.

All-intra costs bandwidth — that is the whole trade. Three levers pay for it,
and all three are acceptable *because this clip is a background*:

* **Resolution.** It sits behind a scrim at low opacity; 1080p detail is
  thrown away by the compositor before anyone sees it.
* **Frame rate.** The clip is scrubbed, never played, so the frame rate is not
  smoothness — it is the temporal resolution of the scroll animation. At 15 fps
  a 26-second clip is 390 distinct frames, which over a long page is finer than
  the eye resolves while scrolling.
* **CRF.** Compression artefacts vanish under a scrim.

Usage:

    python scripts/optimize_scroll_video.py "frontend/video/Blood Smear Zoom.mp4" \
        frontend/public/video/blood-smear-zoom.mp4

Uses the ffmpeg bundled with `imageio-ffmpeg` when one is not on PATH, so this
runs without a system-wide install.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def find_ffmpeg() -> str:
    """A usable ffmpeg: PATH first, then the pip-installed static binary."""
    system = shutil.which("ffmpeg")
    if system:
        return system
    try:
        import imageio_ffmpeg
    except ImportError:
        raise SystemExit(
            "ffmpeg не найден. Установите его в систему или выполните:\n"
            "  .venv-1\\Scripts\\python.exe -m pip install imageio-ffmpeg"
        ) from None
    return imageio_ffmpeg.get_ffmpeg_exe()


def build_command(
    ffmpeg: str,
    source: Path,
    target: Path,
    *,
    width: int,
    fps: int,
    crf: int,
) -> list[str]:
    return [
        ffmpeg,
        "-y",
        "-i",
        str(source),
        # Background clip: nothing here is ever heard.
        "-an",
        # `-2` keeps the height even, which yuv420p requires.
        "-vf",
        f"scale={width}:-2:flags=lanczos,fps={fps}",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        # Widest browser and hardware-decoder compatibility.
        "-pix_fmt",
        "yuv420p",
        # The point of the whole exercise: every frame is a keyframe, so any
        # timestamp is reachable in a single decode and scrubbing backwards
        # costs exactly what scrubbing forwards costs.
        "-g",
        "1",
        "-keyint_min",
        "1",
        # No scene-cut detection: with g=1 it can only add work.
        "-sc_threshold",
        "0",
        # No B-frames. They reference frames on both sides, which is the other
        # thing that makes a seek expensive.
        "-bf",
        "0",
        "-crf",
        str(crf),
        # Spend encode time once so every visitor downloads less.
        "-preset",
        "slow",
        # Moves the moov atom to the front, so the browser can start decoding
        # before the whole file has arrived — and can seek before it finishes.
        "-movflags",
        "+faststart",
        str(target),
    ]


def poster_command(ffmpeg: str, source: Path, target: Path, *, width: int) -> list[str]:
    """A still from the first second, shown while the clip streams in."""
    return [
        ffmpeg,
        "-y",
        "-ss",
        "0.5",
        "-i",
        str(source),
        "-frames:v",
        "1",
        "-vf",
        f"scale={width}:-2:flags=lanczos",
        "-q:v",
        "6",
        str(target),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Re-encode a clip as all-intra so it can be scrubbed by scroll position.",
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument(
        "--fps",
        type=int,
        default=15,
        help="Frames the scroll can land on. Not smoothness — the clip is never played.",
    )
    parser.add_argument("--crf", type=int, default=30, help="Higher is smaller. 28–32 is fine behind a scrim.")
    parser.add_argument("--poster", type=Path, default=None)
    args = parser.parse_args(argv)

    if not args.source.is_file():
        raise SystemExit(f"Нет исходного файла: {args.source}")

    ffmpeg = find_ffmpeg()
    args.target.parent.mkdir(parents=True, exist_ok=True)

    # Plain ASCII arrows: the Windows console runs in CP1251 here and a "→"
    # aborts the whole script on an encoding error before ffmpeg even starts.
    print(f"ffmpeg: {ffmpeg}")
    print(f"{args.source.name} -> {args.target.name} "
          f"({args.width}px, {args.fps} fps, CRF {args.crf}, all-intra)")

    result = subprocess.run(
        build_command(ffmpeg, args.source, args.target, width=args.width, fps=args.fps, crf=args.crf),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        sys.stderr.write(result.stderr[-4000:])
        raise SystemExit("ffmpeg завершился с ошибкой.")

    if args.poster:
        args.poster.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            poster_command(ffmpeg, args.source, args.poster, width=args.width),
            capture_output=True,
        )
        print(f"poster: {args.poster.name} ({args.poster.stat().st_size / 1024:.0f} KB)")

    before = args.source.stat().st_size / 1024 / 1024
    after = args.target.stat().st_size / 1024 / 1024
    print(f"{before:.1f} MB -> {after:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
