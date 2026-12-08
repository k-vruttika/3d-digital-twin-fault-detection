// @vitest-environment jsdom
/** The Overview page and the pure helpers behind the v2 pages. */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { Prediction, PredictResponse } from "../api/types.ts";
import { cloneLine, LINE } from "../test/fakes.ts";
import { alert, pathOf, reading, renderDashboard, type Route } from "../test/dashboard.tsx";
import { alertRaiseEvents, focusMachine, humanize, lineStatusText, shortModel, timelineGroups } from "./pages/overview/overviewModel.ts";
import { H, placeMachines, W } from "./pages/overview/twinLayout.ts";
import { renderMarkdown } from "./research/markdown.tsx";
import { inferenceOffText } from "./state/predictions.ts";

afterEach(() => {
  cleanup();
});

const T = "2026-01-01T00:00:05Z";

function pred(over: Partial<Prediction> = {}): Prediction {
  return {
    machineId: "CNC-01",
    ts: T,
    horizonS: 30,
    probs: { NORMAL: 0.1, WARNING: 0.82, FAULT: 0.08 },
    calibrated: true,
    conformalSet: ["WARNING", "FAULT"],
    ttfS: 140,
    ttfInterval: [60, 220],
    anomalyScore: 0.01,
    attributions: [{ sensor: "vib", part: "spindle_bearing", weight: 0.7 }],
    reliability: "OK",
    modelVersion: "linetwin-gru v1 (gru seed 0) + linetwin-autoencoder v1 (autoencoder seed 0)",
    alarm: true,
    anomalyFlag: false,
    anomalyThreshold: 0.18,
    attributionsTs: "2026-01-01T00:00:04Z",
    ...over,
  };
}

const predictRoute: Route = (c) =>
  pathOf(c) === "/predict"
    ? {
        body: {
          inference: {
            enabled: true,
            state: "ready",
            model: "gru",
            modelVersion: "linetwin-gru v1 (gru seed 0) + linetwin-autoencoder v1 (autoencoder seed 0)",
            windowS: 30,
            primaryHorizonS: 30,
            predictionStaleS: 5,
          },
          machines: { "CNC-01": { gate: { status: "predict", runLen: 30, window: 30, alarm: false, predictedFault: false, unusual: false }, predictions: {} } },
        } as unknown as PredictResponse,
      }
    : undefined;

describe("Overview page", () => {
  it("focuses the machine with the most urgent alert; a sub-pill changes the focus", () => {
    const h = renderDashboard({ alerts: [alert({ alertId: "a", machineId: "INSP-01", severity: "CRITICAL" })] });
    expect(screen.getByTestId("focus-card").textContent).toContain("INSP-01");
    fireEvent.click(screen.getByTestId("sub-CNC-01"));
    expect(h.model.selection.get()).toBe("CNC-01");
    expect(screen.getByTestId("focus-card").textContent).toContain("CNC-01");
    expect(screen.getByTestId("sub-CNC-01").getAttribute("aria-current")).toBe("page");
    fireEvent.click(screen.getByTestId("sub-all"));
    expect(h.model.selection.get()).toBeNull();
    expect(screen.getByTestId("focus-card").textContent).toContain("INSP-01");
  });

  it("shows the line status and the focus machine's vitals, a missing value as a dash at once", () => {
    const h = renderDashboard({ states: { "CNV-01": "RUNNING", "CNC-01": "RUNNING", "INSP-01": "BLOCKED", "CNV-02": "RUNNING" } });
    expect(screen.getByTestId("line-status").textContent).toBe("3 running · 1 blocked");
    act(() => {
      h.model.select("CNC-01");
      h.model.applyReading(reading("CNC-01", "RUNNING", 9, { vib: null, temp: 54.2 }));
    });
    expect(screen.getByTestId("vital-vib").getAttribute("aria-label")).toBe("–");
    // the exact new value is there immediately (the number only glides on screen)
    expect(screen.getByTestId("vital-temp").getAttribute("aria-label")).toBe("54.2");
  });

  it("the twin preview tags every machine with its live state and accents the focus machine", () => {
    const h = renderDashboard({ states: { "CNV-01": "BLOCKED", "CNC-01": "RUNNING", "INSP-01": "RUNNING", "CNV-02": "RUNNING" } });
    act(() => {
      h.model.select("CNC-01");
    });
    expect(screen.getByTestId("twin-tag-CNV-01").textContent).toBe("CNV-01 · BLOCKED");
    expect(screen.getByTestId("twin-tag-CNC-01").getAttribute("class")).toContain("svg-tag-accent");
    expect(screen.getByTestId("twin-tag-CNV-01").getAttribute("class")).not.toContain("svg-tag-accent");
  });

  it("AI prediction card: the set in words, time to fault, explanation, DEGRADED and unusual behaviour", async () => {
    const h = renderDashboard({ routes: [predictRoute] });
    act(() => {
      h.model.select("CNC-01");
    });
    await waitFor(() => {
      expect(h.model.inference.get()).not.toBeNull();
    });
    act(() => {
      h.model.setPrediction(pred({ reliability: "DEGRADED", anomalyFlag: true }));
    });
    const card = screen.getByTestId("overview-prediction");
    expect(within(card).getByTestId("overview-prediction-set").textContent).toBe("Most likely WARNING (0.82) · cannot rule out FAULT");
    expect(card.textContent).toContain("about 140 s (interval 60–220 s)");
    expect(card.textContent).toContain("vibration → spindle bearing");
    expect(within(card).getByTestId("overview-prediction-degraded").textContent).toBe("DEGRADED");
    expect(within(card).getByTestId("overview-prediction-unusual").textContent).toContain("Unusual behaviour · cause unknown");
  });

  it("Alerts card: most urgent first, unusual behaviour in its own words and purple", () => {
    renderDashboard({
      alerts: [
        alert({ alertId: "w", machineId: "CNV-01", severity: "WARNING", kind: "machine_warning", message: "CNV-01 is WARNING", acknowledged: true }),
        alert({ alertId: "u", machineId: "CNC-01", severity: "WARNING", kind: "unusual_behaviour", message: "CNC-01: unusual behaviour, cause unknown" }),
      ],
    });
    const card = screen.getByTestId("alerts-card");
    expect(card.textContent).toContain("2 active");
    expect(within(card).getByRole("button", { name: "About this card" })).toBeTruthy(); // ISA-18.2 note behind the ⓘ
    const rows = within(card).getAllByRole("link").filter((l) => l.className === "alert-row");
    expect(rows[0]?.textContent).toContain("Unusual behaviour · cause unknown"); // unacknowledged first
    expect(rows[0]?.querySelector(".dot")?.getAttribute("data-tone")).toBe("unusual");
  });

  it("About these predictions stays visible on the Overview, under the AI prediction (not in a tooltip)", () => {
    renderDashboard();
    const card = screen.getByTestId("overview-prediction");
    const line = within(card).getByTestId("about-line");
    expect(line.textContent).toContain("About these predictions");
    expect(line.textContent).toContain("trained on simulator data only");
    expect(line.textContent).toContain("early warning on real machines was not shown");
    expect(line.closest("[role=tooltip]")).toBeNull();
  });

  it("Overview shows only the line status, twin, AI prediction and alerts", () => {
    renderDashboard();
    expect(screen.getByTestId("line-status")).toBeTruthy();
    expect(screen.getByTestId("twin-card")).toBeTruthy();
    expect(screen.getByTestId("overview-prediction")).toBeTruthy();
    expect(screen.getByTestId("alerts-card")).toBeTruthy();
    expect(screen.queryByTestId("about-card")).toBeNull();
    expect(screen.queryByTestId("sub-buffers")).toBeNull();
    expect(screen.queryByTestId("sub-sources")).toBeNull();
  });

  it("Buffers (System, Data & Integration): inferred from neighbour states, never a count", () => {
    renderDashboard({ route: "/system", states: { "CNV-01": "BLOCKED", "CNC-01": "FAULT", "INSP-01": "STARVED", "CNV-02": "STARVED" } });
    const card = screen.getByTestId("buffers-card");
    expect(card.textContent).toContain("no counts are reported");
    expect(card.textContent).toContain("CNV-01 → CNC-01 · FULL");
  });

  it("timeline: markers for alert raises in the window, merged under a numbered badge", () => {
    renderDashboard({
      alerts: [
        alert({ alertId: "f1", machineId: "CNC-01", kind: "machine_fault", ts: "2026-01-01T00:00:01Z" }),
        alert({ alertId: "f2", machineId: "INSP-01", kind: "machine_fault", ts: "2026-01-01T00:00:02Z" }),
        alert({ alertId: "u", machineId: "CNC-01", kind: "unusual_behaviour", severity: "WARNING", ts: "2026-01-01T00:00:03Z" }),
      ],
    });
    const events = screen.getAllByTestId("timeline-event");
    expect(events.map((e) => e.getAttribute("data-kind"))).toEqual(["fault", "unusual"]);
    expect(events[0]?.textContent).toContain("00:00:01 fault");
    expect(events[0]?.querySelector("b")?.textContent).toBe("2");
    expect(screen.getByTestId("timeline-live").getAttribute("aria-pressed")).toBe("true");
  });
});

describe("Overview helpers", () => {
  it("focusMachine: most urgent alert first, then the worst state, then the first machine", () => {
    const order = ["A", "B", "C"];
    expect(focusMachine(order, { A: "RUNNING", B: "RUNNING", C: "RUNNING" }, [])).toBe("A");
    expect(focusMachine(order, { A: "RUNNING", B: "BLOCKED", C: "FAULT" }, [])).toBe("C");
    expect(focusMachine(order, { A: "RUNNING", B: "RUNNING", C: "FAULT" }, [alert({ alertId: "x", machineId: "B", severity: "WARNING" })])).toBe("B");
  });

  it("lineStatusText counts states, most common first", () => {
    expect(lineStatusText(["A", "B", "C", "D"], { A: "RUNNING", B: "RUNNING", C: "BLOCKED", D: null })).toBe("2 running · 1 blocked · 1 no data");
  });

  it("timelineGroups merges consecutive events of a kind and keeps the newest markers", () => {
    const ev = [
      { ts: 1, kind: "fault" as const, label: "fault", machineId: "A" },
      { ts: 2, kind: "fault" as const, label: "fault", machineId: "B" },
      { ts: 3, kind: "unusual" as const, label: "unusual", machineId: "A" },
      { ts: 4, kind: "predicted" as const, label: "predicted", machineId: "A" },
    ];
    expect(timelineGroups(ev, null, null, 4).map((g) => [g.kind, g.count])).toEqual([["fault", 2], ["unusual", 1], ["predicted", 1]]);
    expect(timelineGroups(ev, 3, null, 4).map((g) => g.kind)).toEqual(["unusual", "predicted"]);
    expect(timelineGroups(ev, null, null, 2).map((g) => g.kind)).toEqual(["unusual", "predicted"]);
    const raises = alertRaiseEvents([alert({ alertId: "z", machineId: "A", kind: "predicted_warning" })], new Map());
    expect(raises[0]?.kind).toBe("predicted");
  });

  it("placeMachines fits any line into the preview", () => {
    const big = cloneLine(LINE);
    big.topology.order = Array.from({ length: 12 }, (_, i) => big.topology.order[i % 4] ?? "CNC-01");
    for (const line of [LINE, big]) {
      const p = placeMachines(line);
      expect(p).toHaveLength(line.topology.order.length);
      const first = p[0];
      const last = p.at(-1);
      expect(first !== undefined && first.cx - first.hw).toBeGreaterThanOrEqual(0);
      expect(last !== undefined && last.cx + last.hw).toBeLessThanOrEqual(W);
      for (const m of p) {
        expect(m.by - m.hd - m.h).toBeGreaterThanOrEqual(0);
        expect(m.by + m.hd).toBeLessThanOrEqual(H);
      }
    }
    // the line runs down along the belt axis
    const four = placeMachines(LINE);
    expect((four.at(-1)?.by ?? 0) - (four[0]?.by ?? 0)).toBeGreaterThan(0);
  });

  it("small words: humanize, shortModel, inferenceOffText", () => {
    expect(humanize("vib")).toBe("vibration");
    expect(humanize("spindle_bearing")).toBe("spindle bearing");
    expect(shortModel("linetwin-gru v1 (gru seed 0) + linetwin-autoencoder v1")).toBe("GRU v1");
    expect(shortModel("gru")).toBe("GRU");
    expect(inferenceOffText("live inference is off (start the backend with --inference)")).toBe(
      "Live inference is off (start the backend with --inference)",
    );
    expect(inferenceOffText(null)).toBe("Live inference is off.");
  });
});

describe("research reports (markdown)", () => {
  it("renders headings, tables, lists and resolves plots by file name", () => {
    const md = ["## Data", "", "| item | value |", "|---|---|", "| runs | 200 |", "", "- **bold** and `code`", "", "![plot](E1_plot.png)"].join("\n");
    const { container } = renderMarkdownInto(md);
    expect(container.querySelector("h3")?.textContent).toBe("Data");
    expect(container.querySelector("td")?.textContent).toBe("runs");
    expect(container.querySelector("li strong")?.textContent).toBe("bold");
    expect(container.querySelector("li code")?.textContent).toBe("code");
    expect(container.querySelector("img")?.getAttribute("src")).toBe("/assets/E1_plot.png");
  });
});


function renderMarkdownInto(md: string) {
  return render(<div>{renderMarkdown(md, (src) => `/assets/${src}`)}</div>);
}
