// @vitest-environment jsdom
/** The machine strip (Live Twin) and the machine page's details. */
import { act, cleanup, fireEvent, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { renderDashboard } from "../test/dashboard.tsx";

afterEach(() => {
  cleanup();
});

describe("machine strip (Live Twin)", () => {
  it("moves the selection with ArrowRight / ArrowLeft as well as Up / Down", () => {
    const h = renderDashboard({ route: "/twin" });
    const list = screen.getByTestId("machine-list");
    fireEvent.keyDown(list, { key: "ArrowRight" });
    expect(h.model.selection.get()).toBe("CNV-01");
    fireEvent.keyDown(list, { key: "ArrowRight" });
    expect(h.model.selection.get()).toBe("CNC-01");
    fireEvent.keyDown(list, { key: "ArrowLeft" });
    expect(h.model.selection.get()).toBe("CNV-01");
    fireEvent.keyDown(list, { key: "Escape" });
    expect(h.model.selection.get()).toBeNull();
  });

  it("shows what the data says about a buffer, never a count", () => {
    renderDashboard({ route: "/twin", states: { "CNV-01": "BLOCKED", "CNC-01": "FAULT", "INSP-01": "STARVED", "CNV-02": "STARVED" } });
    expect(screen.getByTestId("machine-item-CNV-01").querySelector(".strip-flow")?.getAttribute("data-buffer")).toBe("FULL");
    expect(screen.getByTestId("machine-item-CNC-01").querySelector(".strip-flow")?.getAttribute("data-buffer")).toBe("EMPTY");
  });

  it("links the selected machine to its page", () => {
    const h = renderDashboard({ route: "/twin" });
    expect(screen.queryByTestId("twin-open-details")).toBeNull();
    act(() => {
      h.model.select("INSP-01");
    });
    fireEvent.click(screen.getByTestId("twin-open-details"));
    expect(screen.getByTestId("page-machine")).toBeTruthy();
    expect(screen.getByTestId("details-panel").textContent).toContain("INSP-01");
  });
});

describe("machine page", () => {
  it("keeps the state label text exact while showing the cause on its own line", () => {
    const h = renderDashboard({ route: "/machines/CNV-01", states: { "CNV-01": "BLOCKED", "CNC-01": "FAULT", "INSP-01": "RUNNING", "CNV-02": "RUNNING" } });
    act(() => {
      h.model.applyLine({ status: "STOPPED", rootCauses: { "CNV-01": { cause: "CNC-01", unknown: false } }, impacted: {} });
    });
    const label = screen.getByTestId("details-state-label");
    expect(label.textContent).toBe("BLOCKED by CNC-01");
    expect(label.querySelector(".state-cause")?.textContent).toBe(" by CNC-01");
    expect(h.model.selection.get()).toBe("CNV-01");
  });

  it("switches between live charts and stored history as real URLs", () => {
    renderDashboard({ route: "/machines/CNC-01" });
    expect(screen.getByTestId("tab-live").getAttribute("aria-current")).toBe("page");
    fireEvent.click(screen.getByTestId("tab-history"));
    expect(screen.getByTestId("tab-history").getAttribute("aria-current")).toBe("page");
  });
});
