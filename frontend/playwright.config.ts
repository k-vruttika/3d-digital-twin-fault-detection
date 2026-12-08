/**
 * Playwright end-to-end tests of the dashboard (run by pytest through twin_backend.e2e_stack,
 * which starts the backend and Vite and passes their URLs in the environment).
 *
 * Retries are 0 everywhere (locally and in CI): a flaky test must show up as a failure. Traces
 * and screenshots are kept for failed tests.
 */
import { defineConfig } from "@playwright/test";

const outputDir = process.env.E2E_OUTPUT_DIR ?? "test-results";

export default defineConfig({
  testDir: "e2e",
  outputDir,
  retries: 0,
  workers: 1,
  fullyParallel: false,
  timeout: 180_000,
  expect: { timeout: 15_000 },
  reporter: [["list"]],
  use: {
    baseURL: process.env.E2E_BASE_URL,
    browserName: "chromium",
    viewport: { width: 1280, height: 800 },
    // Reduced motion turns on the dashboard's Lite graphics mode (src/dashboard/graphics.ts): solid
    // backgrounds instead of glass blur, no endless animations, no number tweens. Under software
    // WebGL (below) the glass re-rasterises on every update, saturates the GPU process and stalls
    // the page for seconds at a time, so clicks time out.
    reducedMotion: "reduce",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
    launchOptions: {
      // Software WebGL: works headless on CI machines without a GPU.
      args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
    },
  },
  projects: [
    { name: "minimal", testMatch: "minimal.spec.ts" },
    { name: "dev", testMatch: "dev.spec.ts" },
    { name: "shots-minimal", testMatch: "shots-minimal.spec.ts" },
    { name: "shots-dev", testMatch: "shots-dev.spec.ts" },
    { name: "shots-predict", testMatch: "shots-predict.spec.ts" },
    { name: "shots-demo", testMatch: "shots-demo.spec.ts" },
  ],
});
