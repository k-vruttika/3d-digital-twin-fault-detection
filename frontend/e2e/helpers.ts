/**
 * Shared helpers for the dashboard end-to-end specs (the v2 routed layout, DESIGN.md).
 *
 * Pages are real URLs, but the specs move between them by clicking the navigation, like a person:
 * the API key lives in memory, so a full reload would drop it. The machine strip, the state badges
 * and the 3D engine are on Live Twin; a machine's details, charts and commands on its own page.
 */
import { expect, type Page } from "@playwright/test";

export interface Moment {
  machine: string;
  state: string;
  ts: string;
}

/** Key moments of the replay file (found by twin_backend.e2e_stack.key_moments). */
export function moments(): Record<"normal" | "warning" | "fault" | "waiting", Moment> {
  const raw = process.env.E2E_MOMENTS;
  if (raw === undefined) throw new Error("E2E_MOMENTS is not set (run through pytest / e2e_stack)");
  return JSON.parse(raw) as Record<"normal" | "warning" | "fault" | "waiting", Moment>;
}

export function apiUrl(): string {
  const url = process.env.E2E_API_URL;
  if (url === undefined) throw new Error("E2E_API_URL is not set");
  return url;
}

/** The 3D engine's label text for a machine (what the scene shows), via the dev-build hook. */
export async function engineLabel(page: Page, machineId: string): Promise<string | null> {
  return page.evaluate((id) => {
    const hook = (window as unknown as { __linetwin?: { engine: { machineModel(id: string): { labelText: string | null } | undefined } } })
      .__linetwin;
    return hook?.engine.machineModel(id)?.labelText ?? null;
  }, machineId);
}

/** The 3D view is mounted (on Live Twin) and its engine is attached; the hook goes away with it. */
export async function waitForEngine(page: Page): Promise<void> {
  await page.waitForFunction(() => (window as unknown as { __linetwin?: unknown }).__linetwin !== undefined, null, {
    timeout: 60_000,
  });
}

/** Move the replay scrubber to `iso` (Playwright's fill sets a range input like a drag does). */
export async function scrubTo(page: Page, iso: string): Promise<void> {
  await page.getByTestId("replay-scrubber").fill(String(Date.parse(iso)));
}

// ---------------------------------------------------------------- navigation

/** Live Twin: the 3D view and the machine strip. */
export async function openTwin(page: Page): Promise<void> {
  if ((await page.getByTestId("page-twin").count()) === 0) await page.getByTestId("nav-twin").click();
  await expect(page.getByTestId("machine-list")).toBeVisible({ timeout: 30_000 });
  await waitForEngine(page);
}

/** A machine's page (details, commands) on its live charts or its stored history. */
export async function openMachine(page: Page, machineId: string, view: "live" | "history" = "live"): Promise<void> {
  await page.getByTestId("nav-machines").click();
  await page.getByTestId(`machine-card-${machineId}`).click();
  await expect(page.getByTestId("details-panel")).toContainText(machineId);
  if (view === "history") await page.getByTestId("tab-history").click();
}

export type Tab = "prediction" | "alerts" | "whatif" | "scenario" | "sources";

/** The page that holds what used to be a bottom tab: AI Predictions, Simulation Lab or System. */
export async function openTab(page: Page, tab: Tab): Promise<void> {
  if (tab === "prediction" || tab === "alerts") await page.getByTestId("nav-predictions").click();
  else if (tab === "whatif" || tab === "scenario") await page.getByTestId("nav-lab").click();
  else {
    await page.getByTestId("nav-more").click();
    await page.getByTestId("nav-system").click();
  }
  await page.getByTestId(`tab-${tab}`).click();
}

export async function setTheme(page: Page, theme: "light" | "dark"): Promise<void> {
  await page.getByTestId(`theme-${theme}`).click();
  await expect.poll(() => page.evaluate(() => document.documentElement.dataset.theme)).toBe(theme);
}

// ---------------------------------------------------------------- state badges (machine strip on Live Twin)

export async function badgeOf(page: Page, machineId: string): Promise<string> {
  return (await page.getByTestId(`machine-item-${machineId}`).locator(".badge").first().textContent()) ?? "";
}

export async function expectBadge(page: Page, machineId: string, states: string[], timeout = 60_000): Promise<void> {
  await openTwin(page);
  await expect
    .poll(async () => badgeOf(page, machineId), { timeout, message: `${machineId} should become ${states.join(" or ")}` })
    .toMatch(new RegExp(`^(${states.join("|")})$`));
}

// ---------------------------------------------------------------- opening the dashboard

/** Open the dashboard; with `operatorKey` (a backend with keys) enter it first. Ends on Live Twin. */
export async function openDashboard(page: Page, operatorKey?: string): Promise<void> {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/");
  if (operatorKey !== undefined) {
    // without a key the backend refuses: the status panel opens by itself and says so
    await expect(page.getByTestId("role")).toContainText("no key", { timeout: 30_000 });
    await applyKey(page, operatorKey);
  }
  await expect(page.getByTestId("page-overview")).toBeVisible({ timeout: 60_000 });
  await openTwin(page);
  expect(errors, "no page errors while loading").toEqual([]);
}

/** Enter the key in the status panel and check the role and the connection there. */
export async function applyKey(page: Page, key: string): Promise<void> {
  if ((await page.getByTestId("status-panel").count()) === 0) await page.getByTestId("status-button").click();
  await page.locator("#api-key").fill(key);
  await page.getByRole("button", { name: "Apply" }).click();
  // Once the key is accepted the panel no longer has to stay open and closes by itself (with a
  // short exit animation). Wait for that to settle: the button reports the connected stream, then
  // open the panel (only if it is really closed: aria-expanded, not a panel still fading out) and
  // wait for it before reading the role.
  const button = page.getByTestId("status-button");
  await expect(button).toHaveAttribute("aria-label", /\(connected\)/, { timeout: 30_000 });
  if ((await button.getAttribute("aria-expanded")) !== "true") await button.click();
  await expect(page.getByTestId("status-panel")).toBeVisible();
  await expect(page.getByTestId("role")).toContainText("operator", { timeout: 30_000 });
  await expect(page.getByTestId("connection-pill")).toContainText("Connected", { timeout: 30_000 });
  await page.keyboard.press("Escape");
}

/** The chart (canvas, with its axis labels) lies fully inside its card's visible area. */
export async function expectChartInsidePanel(page: Page, testId: string): Promise<void> {
  const canvas = page.getByTestId(testId).locator("canvas");
  await expect(canvas).toBeVisible();
  const panel = await page.getByTestId(testId).locator("xpath=ancestor::section[contains(concat(' ', @class, ' '), ' card ')][1]").boundingBox();
  const box = await canvas.boundingBox();
  if (panel === null || box === null) throw new Error("no layout box");
  expect(box.height, `${testId} has room to draw`).toBeGreaterThanOrEqual(120);
  expect(box.y + box.height, `${testId} bottom (axis labels) inside the panel`).toBeLessThanOrEqual(panel.y + panel.height + 0.5);
  expect(box.x + box.width).toBeLessThanOrEqual(panel.x + panel.width + 0.5);
}
