import { useEffect, useRef, useState } from "react";

/**
 * A background clip scrubbed by the scroll position.
 *
 * The video never plays. Scrolling down walks it forward, scrolling up walks
 * it back, and the page's own length is the timeline. That only works because
 * the file is encoded all-intra (`scripts/optimize_scroll_video.py`): with
 * ordinary keyframe spacing, seeking backwards forces the decoder to jump to
 * the previous keyframe and replay forward, which no amount of JavaScript
 * smooths over.
 *
 * Three rules make the binding behave:
 *
 * 1. **Nothing happens before `loadedmetadata`.** `duration` is `NaN` until
 *    then, and `currentTime = NaN * fraction` throws the element into an error
 *    state it does not recover from.
 * 2. **One write per animation frame.** A scroll event can fire far more often
 *    than the display refreshes; assigning `currentTime` on every one of them
 *    queues seeks the decoder never catches up with. `requestAnimationFrame`
 *    collapses a burst of events into the single write that matters.
 * 3. **Skip writes the viewer cannot see.** Below roughly half a frame the
 *    seek costs decode work and changes nothing on screen.
 */

/** Half a frame at 12 fps — the encode's frame rate. Below this, seeking is waste. */
const MIN_SEEK_DELTA_SECONDS = 1 / 24;

export function ScrollVideo({
  src,
  poster,
  className = "",
  opacity = 0.3,
}: {
  src: string;
  poster?: string;
  className?: string;
  opacity?: number;
}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const frameRef = useRef<number | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;

    // Someone who asked the system to reduce motion did so for a reason; a
    // clip that lurches with every scroll gesture is exactly what they turned
    // off. The poster still renders, so the page keeps its texture.
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
    if (reduced.matches) return;

    let cancelled = false;

    function seekToScroll() {
      frameRef.current = null;
      const element = videoRef.current;
      if (!element || !Number.isFinite(element.duration) || element.duration <= 0) return;

      const scrollable =
        document.documentElement.scrollHeight - window.innerHeight;
      // A page shorter than the viewport has no scroll to bind to. Guarding
      // here keeps the fraction out of `0/0`.
      const fraction = scrollable > 0 ? window.scrollY / scrollable : 0;
      const clamped = Math.min(1, Math.max(0, fraction));

      // Stop just short of the end: seeking to exactly `duration` makes some
      // browsers fire `ended` and blank the frame at the bottom of the page.
      const target = clamped * (element.duration - 0.05);
      if (Math.abs(element.currentTime - target) < MIN_SEEK_DELTA_SECONDS) return;

      element.currentTime = target;
    }

    function schedule() {
      // Already queued for this frame: the extra scroll events collapse into
      // the write that is about to happen anyway.
      if (frameRef.current !== null) return;
      frameRef.current = window.requestAnimationFrame(seekToScroll);
    }

    function onMetadata() {
      // `video` is captured from the ref at effect time; TypeScript widens it
      // back to nullable inside a nested function, so re-read it here.
      const element = videoRef.current;
      if (cancelled || !element) return;
      setReady(true);
      // Belt and braces: nothing here calls `play()`, but a stray autoplay
      // policy or a restored bfcache state could leave it running, and a clip
      // playing on its own while also being scrubbed fights the scroll.
      element.pause();
      // Seek once immediately, so a page opened at a restored scroll position
      // shows the right frame instead of frame zero.
      seekToScroll();
      window.addEventListener("scroll", schedule, { passive: true });
      window.addEventListener("resize", schedule, { passive: true });
    }

    if (video.readyState >= 1) {
      onMetadata();
    } else {
      video.addEventListener("loadedmetadata", onMetadata, { once: true });
    }

    return () => {
      cancelled = true;
      video.removeEventListener("loadedmetadata", onMetadata);
      window.removeEventListener("scroll", schedule);
      window.removeEventListener("resize", schedule);
      if (frameRef.current !== null) window.cancelAnimationFrame(frameRef.current);
    };
  }, []);

  return (
    <video
      ref={videoRef}
      className={`pointer-events-none h-full w-full object-cover transition-opacity duration-700 ${className}`}
      src={src}
      poster={poster}
      // Metadata alone is not enough: scrubbing needs frames buffered ahead of
      // where the scroll might land next.
      preload="auto"
      muted
      playsInline
      // No `loop` and no `controls`: this is scrubbed, never played.
      style={{ opacity: ready ? opacity : 0 }}
    />
  );
}
