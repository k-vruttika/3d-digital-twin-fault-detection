// @vitest-environment jsdom
/** Graphics mode (Lite graphics): the store, the <html> attribute, and the status panel toggle. */
import { cleanup, fireEvent, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { graphicsStore, motionReduced, setGraphics } from "./graphics.ts";
import { renderDashboard } from "../test/dashboard.tsx";

afterEach(() => {
  cleanup();
  setGraphics("full");
});

describe("graphics mode", () => {
  it("sets data-graphics on <html>, keeps the choice, and lite skips motion", () => {
    setGraphics("lite");
    expect(document.documentElement.dataset.graphics).toBe("lite");
    expect(localStorage.getItem("linetwin.graphics")).toBe("lite");
    expect(motionReduced()).toBe(true);
    setGraphics("full");
    expect(document.documentElement.dataset.graphics).toBe("full");
    expect(graphicsStore.get()).toBe("full");
  });

  it("the status panel toggles Lite graphics", () => {
    renderDashboard();
    fireEvent.click(screen.getByTestId("status-button"));
    const toggle = screen.getByTestId("graphics-toggle");
    expect(toggle.getAttribute("aria-pressed")).toBe("false");
    fireEvent.click(toggle);
    expect(graphicsStore.get()).toBe("lite");
    expect(screen.getByTestId("graphics-toggle").getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByTestId("graphics-toggle").textContent).toBe("Lite graphics");
  });
});
