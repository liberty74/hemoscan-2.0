import { fileURLToPath, URL } from "node:url";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

/**
 * Content-Security-Policy for the production build (audit S01).
 *
 * The static host serves plain files, so the policy travels inside index.html.
 * It is added at build time only: the dev server injects an inline React
 * refresh preamble that a strict policy would block.
 *
 * - Scripts only from this origin: an injected <script> or a string handed to
 *   eval cannot run, which is what protects the tokens a session keeps.
 * - Network calls only to this origin and the configured API.
 * - Images may come from http(s): the ESP32-CAM live preview is an MJPEG
 *   stream from a camera on the lab network, rendered in a plain <img>.
 * - The CyberDeck's local API is reachable only at the origins listed in
 *   VITE_DECK_ORIGINS (comma-separated, e.g. http://192.168.1.50:8765).
 */
function contentSecurityPolicy(): Plugin {
  let apiOrigin = "";
  let deckOrigins: string[] = [];
  return {
    name: "hemoscan-csp",
    apply: "build",
    configResolved(config) {
      const base = config.env.VITE_API_BASE_URL;
      try {
        apiOrigin = base ? new URL(base).origin : "";
      } catch {
        apiOrigin = "";
      }
      deckOrigins = (config.env.VITE_DECK_ORIGINS ?? "")
        .split(",")
        .map((s: string) => s.trim())
        .flatMap((s: string) => {
          try {
            return s ? [new URL(s).origin] : [];
          } catch {
            return [];
          }
        });
    },
    transformIndexHtml(html) {
      const policy = [
        "default-src 'self'",
        "script-src 'self'",
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
        "font-src 'self' data: https://fonts.gstatic.com",
        "img-src 'self' data: blob: http: https:",
        "media-src 'self' data: blob:",
        `connect-src 'self'${apiOrigin ? ` ${apiOrigin}` : ""}${deckOrigins.map((o) => ` ${o}`).join("")}`,
        "worker-src 'self' blob:",
        "object-src 'none'",
        "base-uri 'self'",
        "form-action 'self'",
      ].join("; ");
      return html.replace("<head>", `<head>\n    <meta http-equiv="Content-Security-Policy" content="${policy}" />`);
    },
  };
}

export default defineConfig({
  plugins: [react(), tailwindcss(), contentSecurityPolicy()],
  resolve: {
    alias: {
      "@": fileURLToPath(new URL("./src", import.meta.url)),
    },
  },
  server: {
    port: 5173,
    proxy: {
      // The FastAPI backend from Stage 3/4. Proxied so the browser sees a
      // same-origin API and no CORS configuration is needed in development.
      "/api": {
        target: "http://localhost:8000",
        changeOrigin: true,
      },
    },
  },
});
