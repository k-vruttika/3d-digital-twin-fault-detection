// @vitest-environment jsdom
/** The dashboard with a plant of three lines (ADR 0033): line selector, filtering, labels, Reset view. */
import { act, cleanup, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { MachineState, Prediction, PredictResponse } from "../api/types.ts";
import { LINE, LINE_PLANT } from "../test/fakes.ts";
import { pathOf, renderDashboard, type Route } from "../test/dashboard.tsx";
import { H, placePlant, PLANT_TAG_ROOM, W } from "./pages/overview/twinLayout.ts";
import { lineDisplayName, lineOf, NO_MODEL_TEXT, plantLines, shownLine, simulationSpeed, trainedOnText } from "./state/lines.ts";

afterEach(() => {
  cleanup();
});

const ALL = LINE_PLANT.topology.order;
const RUNNING: Record<string, MachineState> = Object.fromEntries(ALL.map((id) => [id, "RUNNING"]));
const LINE2 = ["L2-CNV-01", "L2-CNC-01", "L2-INSP-01", "L2-CNV-02"];

function plant(route = "/", routes: Route[] = []) {
  return renderDashboard({ line: LINE_PLANT, states: RUNNING, route, routes });
}

function predictRoute(noModel: Record<string, string> = {}): Route {
  return (c) =>
    pathOf(c) === "/predict"
      ? {
          body: {
            inference: { enabled: true, state: "ready", model: "gru", modelVersion: "linetwin-gru v1", windowS: 30, primaryHorizonS: 30, predictionStaleS: 5, trainedOnLine: "line1", noModel },
            machines: Object.fromEntries(
              ALL.filter((id) => noModel[id] === undefined).map((id) => [id, { gate: { status: "predict", runLen: 30, window: 30, alarm: false, predictedFault: false, unusual: false }, predictions: {} }]),
            ),
          } as unknown as PredictResponse,
        }
      : undefined;
}

function pred(machineId: string): Prediction {
  return {
    machineId,
    ts: "2026-01-01T00:00:05Z",
    horizonS: 30,
    probs: { NORMAL: 0.97, WARNING: 0.02, FAULT: 0.01 },
    calibrated: true,
    conformalSet: ["NORMAL"],
    ttfS: null,
    ttfInterval: null,
    anomalyScore: 0.01,
    attributions: [],
    reliability: "OK",
    modelVersion: "linetwin-gru v1",
    alarm: false,
    anomalyFlag: false,
    trainedOnLine: "line1",
  } as unknown as Prediction;
}

describe("line helpers", () => {
  it("name the lines in plain words and cut the line response down to one line", () => {
    expect(plantLines(LINE)).toEqual([]);
    expect(plantLines(LINE_PLANT).map((g) => g.lineId)).toEqual(["line1", "line2", "line3"]);
    expect(lineOf(LINE_PLANT, "L3-CNC-01")?.name).toBe("Line 3");
    expect(lineOf(LINE, "CNC-01")).toBeNull();
    expect(lineDisplayName(LINE_PLANT, "line2")).toBe("Line 2");
    expect(lineDisplayName(null, "line7")).toBe("Line 7");
    expect(trainedOnText(LINE_PLANT, "line1")).toBe("Model trained on Line 1 data");
    expect(trainedOnText(LINE, null)).toBeNull();
    const sub = shownLine(LINE_PLANT, "line2");
    expect(sub.topology.order).toEqual(LINE2);
    expect(sub.buffers.map((b) => b.id)).toEqual(["L2-B1", "L2-B2", "L2-B3"]);
    expect(shownLine(LINE_PLANT, "line2")).toBe(sub); // same object: stores keep their identity
    expect(shownLine(LINE_PLANT, null)).toBe(LINE_PLANT);
    expect(shownLine(LINE, "line2")).toBe(LINE);
  });

  it("the Overview preview: one row per line, inside the stage, the name tags' room kept free", () => {
    const { placed, rows } = placePlant(LINE_PLANT);
    expect(rows.map((r) => [r.name, r.machineIds])).toEqual([
      ["Line 1", ["CNV-01", "CNC-01", "INSP-01", "CNV-02"]],
      ["Line 2", LINE2],
      ["Line 3", ["L3-CNV-01", "L3-CNC-01", "L3-INSP-01", "L3-CNV-02"]],
    ]);
    for (const m of placed) {
      expect(m.cx - m.hw, m.id).toBeGreaterThanOrEqual(PLANT_TAG_ROOM);
      expect(m.cx + m.hw, m.id).toBeLessThanOrEqual(W);
      expect(m.by + m.hd, m.id).toBeLessThanOrEqual(H);
    }
    const rowY = rows.map((r) => placed.find((m) => m.id === r.machineIds[0])?.by ?? 0);
    expect(rowY[0]).toBeLessThan(rowY[1] ?? 0);
    expect(rowY[1]).toBeLessThan(rowY[2] ?? 0);
  });
});

describe("line selector", () => {
  it("is not shown for a one-line run", () => {
    renderDashboard();
    expect(screen.queryByTestId("subpills-lines")).toBeNull();
  });

  it("Line 1 / Line 2 / Line 3 / All lines; picking a line filters the pages and flies the 3D camera", async () => {
    const h = plant("/twin");
    const pills = within(screen.getByTestId("subpills-lines"));
    expect(pills.getAllByRole("button").map((b) => b.textContent)).toEqual(["Line 1", "Line 2", "Line 3", "All lines"]);
    expect(screen.getByTestId("line-pill-all").getAttribute("aria-pressed")).toBe("true");
    // all lines: every machine in a compact strip
    await waitFor(() => {
      expect(screen.getAllByRole("option")).toHaveLength(12);
    });
    expect(screen.getByTestId("machine-strip").className).toContain("compact");
    expect(screen.getByText("3D digital twin · 3 LINES")).toBeTruthy();

    fireEvent.click(screen.getByTestId("line-pill-line2"));
    expect(h.model.lineFilter.get()).toBe("line2");
    expect(h.engine.framed.at(-1)).toEqual(["line2", undefined]);
    expect(screen.getAllByRole("option").map((o) => o.id)).toEqual(LINE2.map((id) => `machine-${id}`));
    expect(screen.getByTestId("machine-strip").className).not.toContain("compact");
    expect(screen.getByText("3D digital twin · LINE 2")).toBeTruthy();

    // a click on a line's sign in the 3D view picks that line everywhere
    act(() => {
      h.engine.clickLine("line3");
    });
    expect(h.model.lineFilter.get()).toBe("line3");
    expect(screen.getByTestId("line-pill-line3").getAttribute("aria-pressed")).toBe("true");

    fireEvent.click(screen.getByTestId("reset-view"));
    expect(h.engine.resets).toBe(1);
    fireEvent.click(screen.getByTestId("line-pill-all"));
    expect(h.model.lineFilter.get()).toBeNull();
    expect(h.engine.framed.at(-1)).toEqual([null, undefined]);
  });

  it("picking a line lets go of a selected machine on another line", () => {
    const h = plant("/twin");
    act(() => {
      h.model.select("CNC-01");
    });
    fireEvent.click(screen.getByTestId("line-pill-line2"));
    expect(h.model.selection.get()).toBeNull();
    act(() => {
      h.model.select("L2-CNC-01");
    });
    fireEvent.click(screen.getByTestId("line-pill-line2"));
    expect(h.model.selection.get()).toBe("L2-CNC-01");
  });

  it("the Overview: all lines show one row per line; a picked line shows its own machine pills", () => {
    const h = plant("/");
    expect(screen.getByTestId("twin-line-line1").textContent).toBe("Line 1 · 4/4 running");
    expect(screen.queryByTestId("subpills-overview")).toBeNull();
    // a running machine on a running line gets no tag of its own with all lines; the focus does
    expect(screen.queryByTestId("twin-tag-L2-CNC-01")).toBeNull();
    fireEvent.click(screen.getByTestId("twin-line-line2"));
    expect(h.model.lineFilter.get()).toBe("line2");
    const pills = within(screen.getByTestId("subpills-overview"));
    expect(pills.getAllByRole("link").map((l) => l.textContent)).toEqual(["All machines", ...LINE2]);
    expect(screen.getByTestId("twin-tag-L2-CNC-01").textContent).toBe("L2-CNC-01 · RUNNING");
    expect(screen.getByTestId("line-status").textContent).toBe("4 running");
  });

  it("Machines and AI Predictions follow the picked line", () => {
    const h = plant("/machines");
    expect(screen.getAllByTestId(/^machine-card-/)).toHaveLength(12);
    act(() => {
      h.model.selectLine("line3");
    });
    expect(screen.getAllByTestId(/^machine-card-/).map((c) => c.getAttribute("data-testid"))).toEqual([
      "machine-card-L3-CNV-01",
      "machine-card-L3-CNC-01",
      "machine-card-L3-INSP-01",
      "machine-card-L3-CNV-02",
    ]);
  });
});

describe("model labels in a plant", () => {
  it("says which line the model was trained on, in plain words", async () => {
    const h = plant("/predictions", [predictRoute()]);
    await waitFor(() => {
      expect(h.model.inference.get()).not.toBeNull();
    });
    expect(screen.getByTestId("prediction-trained-on").textContent).toContain("Model trained on Line 1 data");
  });

  it("the machine cards say it too, under the +30 s prediction", async () => {
    const h = plant("/machines", [predictRoute()]);
    await waitFor(() => {
      expect(h.model.inference.get()).not.toBeNull();
    });
    act(() => {
      h.model.setPrediction(pred("L2-CNC-01"));
    });
    const card = within(screen.getByTestId("machine-card-L2-CNC-01"));
    expect(card.getByTestId("details-prediction-trained").textContent).toContain("Model trained on Line 1 data");
  });

  it("a machine the models do not fit says 'No model for this line'", async () => {
    const h = plant("/predictions", [predictRoute({ "L3-CNC-01": "no model for this line: its sensors differ from line1's CNC machines" })]);
    await waitFor(() => {
      expect(h.model.inference.get()).not.toBeNull();
    });
    expect(screen.getByTestId("prediction-gate-L3-CNC-01").textContent).toBe(NO_MODEL_TEXT);
  });
});

describe("simulation speed", () => {
  it("a faster demo says so on every page: 'Simulation 5×'; real time and unknown say nothing", () => {
    expect(simulationSpeed({ ...LINE_PLANT, simulationSpeed: 1 })).toBeNull();
    expect(simulationSpeed({ ...LINE_PLANT, simulationSpeed: null })).toBeNull();
    expect(simulationSpeed(null)).toBeNull();
    renderDashboard({ line: { ...LINE_PLANT, simulationSpeed: 5 }, states: RUNNING });
    const chip = screen.getByTestId("sim-speed");
    expect(chip.textContent).toBe("Simulation 5×");
    expect(chip.getAttribute("title")).toContain("one second on screen is 5 seconds of machine time");
    cleanup();
    renderDashboard({ line: { ...LINE_PLANT, simulationSpeed: 1 }, states: RUNNING });
    expect(screen.queryByTestId("sim-speed")).toBeNull();
  });
});
