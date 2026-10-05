/**
 * Wordmark. The glyph is a biconcave disc seen edge-on — the erythrocyte
 * silhouette that the product's whole visual language is built from.
 */
export function Wordmark({ size = "sm" }: { size?: "sm" | "lg" }) {
  const px = size === "lg" ? 22 : 17;
  return (
    <div className="flex items-center gap-2.5">
      <svg width={px} height={px} viewBox="0 0 24 24" fill="none" aria-hidden>
        <ellipse
          cx="12"
          cy="12"
          rx="10"
          ry="10"
          stroke="currentColor"
          strokeWidth="1.4"
          className="text-bone"
        />
        <ellipse
          cx="12"
          cy="12"
          rx="5"
          ry="4.2"
          stroke="currentColor"
          strokeWidth="1.4"
          className="text-fog"
        />
      </svg>
      <span
        className={
          size === "lg"
            ? "text-[17px] font-medium uppercase tracking-[0.18em] text-bone"
            : "text-[13px] font-medium uppercase tracking-[0.18em] text-bone"
        }
      >
        HemoScan
      </span>
    </div>
  );
}
