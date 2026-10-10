import { defineConfig } from "@playwright/test";

/**
 * End-to-end tests of the Command Center in a real browser (plan §14.2).
 *
 * They run against the demo build (`vite --mode demo`): the same screens, roles
 * and permission paths as the real backend, with demo data, so a test needs no
 * database, queue or storage. CI installs Chromium; locally an installed Edge
 * or Chrome can be used instead of downloading one: PW_CHANNEL=msedge npm run test:e2e
 */
const PORT = 5330;

export default defineConfig({
  testDir: "e2e",
  // generous: the dev server compiles on first visit, and a busy laptop CPU slows it down
  timeout: 180_000,
  expect: { timeout: 45_000 },
  fullyParallel: false,
  retries: process.env.CI ? 1 : 0,
  reporter: [["list"]],
  use: {
    baseURL: `http://localhost:${PORT}`,
    channel: process.env.PW_CHANNEL || undefined,
    viewport: { width: 1280, height: 860 },
    trace: "retain-on-failure",
  },
  webServer: {
    command: `npx vite --mode demo --port ${PORT} --strictPort`,
    url: `http://localhost:${PORT}`,
    reuseExistingServer: !process.env.CI,
    timeout: 120_000,
  },
});
