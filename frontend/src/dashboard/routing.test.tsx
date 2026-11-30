// @vitest-environment jsdom
/** Routing: every page is a real URL, deep links work, sub-pills are links, unknown URLs go home. */
import { cleanup, fireEvent, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { SourcesResponse } from "../api/types.ts";
import { pathOf, renderDashboard, type Route } from "../test/dashboard.tsx";

const SOURCES: SourcesResponse = {
  active: "file",
  capabilities: [],
  health: { kind: "file", status: "CONNECTED", connected: true, messages: 4, reconnects: 0, lastMessageAt: null, lastError: null },
  configured: ["file", "mock"],
  switches: 0,
  ingest: {
    messagesIn: 4,
    published: 4,
    late: 0,
    latePct: 0,
    quarantined: 0,
    quarantinedByReason: {},
    partial: 0,
    partialPct: 0,
    duplicates: 0,
    latency: { count: 4, meanS: 0.001, p95S: 0.002 },
  },
};
const sourcesRoute: Route = (c) => (pathOf(c) === "/sources" ? { body: SOURCES } : undefined);

afterEach(() => {
  cleanup();
});

const ROUTES: [string, string][] = [
  ["/", "page-overview"],
  ["/twin", "page-twin"],
  ["/machines", "page-machines"],
  ["/machines/CNC-01", "page-machine"],
  ["/machines/CNC-01/history", "page-machine"],
  ["/predictions", "page-predictions"],
  ["/predictions/alerts", "page-alerts"],
  ["/lab", "page-lab-whatif"],
  ["/lab/fault-injection", "page-lab-faults"],
  ["/replay", "page-replay"],
  ["/research", "page-research"],
  ["/system", "page-system-data"],
  ["/system/drift", "page-system-drift"],
  ["/system/audit", "page-system-audit"],
  ["/about", "page-about"],
];

describe("routes", () => {
  it.each(ROUTES)("%s renders its page", (route, testId) => {
    renderDashboard({ route, routes: [sourcesRoute] });
    expect(screen.getByTestId(testId)).toBeTruthy();
    // the shell is on every page
    expect(screen.getByTestId("nav-overview")).toBeTruthy();
    expect(screen.getByTestId("theme-toggle")).toBeTruthy();
  });

  it("a deep link to a machine selects it everywhere", () => {
    const h = renderDashboard({ route: "/machines/INSP-01" });
    expect(h.model.selection.get()).toBe("INSP-01");
    expect(screen.getByTestId("details-panel").textContent).toContain("INSP-01");
  });

  it("an unknown machine says so instead of showing an empty page", () => {
    renderDashboard({ route: "/machines/XYZ-99" });
    expect(screen.getByText(/There is no machine XYZ-99 on this line/)).toBeTruthy();
  });

  it("an unknown URL goes to the Overview", () => {
    renderDashboard({ route: "/no/such/page" });
    expect(screen.getByTestId("page-overview")).toBeTruthy();
  });

  it("sub-pills are links: AI Predictions -> Alerts and back", () => {
    renderDashboard({ route: "/predictions" });
    expect(screen.getByTestId("prediction-panel")).toBeTruthy();
    fireEvent.click(screen.getByTestId("tab-alerts"));
    expect(screen.getByTestId("alerts-panel")).toBeTruthy();
    expect(screen.queryByTestId("prediction-panel")).toBeNull();
    fireEvent.click(screen.getByTestId("tab-prediction"));
    expect(screen.getByTestId("prediction-panel")).toBeTruthy();
  });

  it("System has Data & Integration, Drift and Command audit", () => {
    renderDashboard({ route: "/system", routes: [sourcesRoute] });
    expect(screen.getByTestId("page-system-data").textContent).toMatch(/Ingestion|ingestion/);
    fireEvent.click(screen.getByTestId("tab-drift"));
    expect(screen.getByTestId("drift-none").textContent).toContain("No model drift");
    fireEvent.click(screen.getByTestId("tab-audit"));
    expect(screen.getByTestId("page-system-audit")).toBeTruthy();
  });
});
