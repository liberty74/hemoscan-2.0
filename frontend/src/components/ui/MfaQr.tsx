import { QRCodeSVG } from "qrcode.react";

/**
 * The otpauth:// provisioning URI as a scannable code.
 *
 * Rendered white-on-white-card rather than on the dark canvas: phone cameras
 * expect dark modules on a light quiet zone, and inverting it makes many
 * authenticator apps fail to lock on.
 */
export function MfaQr({ uri, size = 176 }: { uri: string; size?: number }) {
  return (
    <div className="inline-flex flex-col items-center gap-2">
      <div className="rounded-lg bg-white p-3">
        <QRCodeSVG
          value={uri}
          size={size}
          level="M"
          bgColor="#ffffff"
          fgColor="#111111"
        />
      </div>
      <span className="text-[10px] text-smoke">
        Google Authenticator · Aegis · 1Password · Microsoft Authenticator
      </span>
    </div>
  );
}
