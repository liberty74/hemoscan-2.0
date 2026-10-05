/**
 * RFC 6238 TOTP, used only by the demo mode.
 *
 * The point is that the demo tells the truth: a code scanned into a real
 * authenticator app genuinely validates here, and a wrong code genuinely
 * fails. Accepting any six digits would demonstrate a security control that
 * does not exist.
 *
 * In real-backend mode this file is never called — the server computes and
 * checks the code, and the secret never leaves it in a form the browser
 * verifies.
 */

const BASE32_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";

export function base32Decode(input: string): Uint8Array {
  const cleaned = input.toUpperCase().replace(/=+$/, "").replace(/\s/g, "");
  let bits = 0;
  let value = 0;
  const output: number[] = [];

  for (const char of cleaned) {
    const index = BASE32_ALPHABET.indexOf(char);
    if (index === -1) continue;
    value = (value << 5) | index;
    bits += 5;
    if (bits >= 8) {
      output.push((value >>> (bits - 8)) & 0xff);
      bits -= 8;
    }
  }
  return new Uint8Array(output);
}

/** Generate the 6-digit code for a counter (Unix seconds / 30). */
export async function totpAt(secret: string, counter: number): Promise<string> {
  const key = await crypto.subtle.importKey(
    "raw",
    base32Decode(secret) as unknown as ArrayBuffer,
    { name: "HMAC", hash: "SHA-1" },
    false,
    ["sign"],
  );

  // Counter as a big-endian 64-bit value.
  const message = new ArrayBuffer(8);
  const view = new DataView(message);
  view.setUint32(0, Math.floor(counter / 2 ** 32));
  view.setUint32(4, counter >>> 0);

  const signature = new Uint8Array(await crypto.subtle.sign("HMAC", key, message));

  // Dynamic truncation, RFC 4226 §5.4.
  const offset = signature[signature.length - 1] & 0x0f;
  const binary =
    ((signature[offset] & 0x7f) << 24) |
    ((signature[offset + 1] & 0xff) << 16) |
    ((signature[offset + 2] & 0xff) << 8) |
    (signature[offset + 3] & 0xff);

  return String(binary % 1_000_000).padStart(6, "0");
}

export const currentCounter = (at = Date.now()) => Math.floor(at / 1000 / 30);

/**
 * Validate a code against ±1 time step, matching the backend's tolerance for
 * clock drift between the phone and the server.
 */
export async function verifyTotp(secret: string, code: string): Promise<boolean> {
  const cleaned = code.trim().replace(/\s/g, "");
  if (!/^\d{6}$/.test(cleaned)) return false;

  const base = currentCounter();
  for (let offset = -1; offset <= 1; offset += 1) {
    if ((await totpAt(secret, base + offset)) === cleaned) return true;
  }
  return false;
}

/** Seconds remaining in the current 30-second window. */
export const secondsRemaining = () => 30 - (Math.floor(Date.now() / 1000) % 30);
