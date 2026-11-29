// @vitest-environment jsdom
/** Top navigation: active pill, More menu, theme toggle (kept in localStorage), status panel. */
import { act, cleanup, fireEvent, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { INITIAL_AUTH } from "./state/auth.ts";
import { setTheme, themeStore } from "./theme.ts";
import { renderDashboard } from "../test/dashboard.tsx";

afterEach(() => {
  cleanup();
  act(() => {
    setTheme("dark");
  });
});

const PILLS = ["nav-overview", "nav-twin", "nav-machines", "nav-predictions", "nav-lab", "nav-replay", "nav-research"];

describe("top navigation", () => {
  it("has a pill per page and marks the current one", () => {
    renderDashboard({ route: "/" });
    for (const id of PILLS) expect(screen.getByTestId(id)).toBeTruthy();
    expect(screen.getByTestId("nav-overview").getAttribute("aria-current")).toBe("page");
    expect(screen.getByTestId("nav-twin").getAttribute("aria-current")).toBeNull();
  });

  it("navigates and moves the active pill (a machine page belongs to Machines)", () => {
    renderDashboard({ route: "/" });
    fireEvent.click(screen.getByTestId("nav-machines"));
    expect(screen.getByTestId("page-machines")).toBeTruthy();
    expect(screen.getByTestId("nav-machines").getAttribute("aria-current")).toBe("page");
    expect(screen.getByTestId("nav-overview").getAttribute("aria-current")).toBeNull();
    fireEvent.click(screen.getByTestId("machine-card-CNC-01"));
    expect(screen.getByTestId("page-machine")).toBeTruthy();
    expect(screen.getByTestId("nav-machines").getAttribute("aria-current")).toBe("page");
  });

  it("More opens System and About, and is the active pill there", () => {
    renderDashboard({ route: "/" });
    expect(screen.queryByTestId("nav-system")).toBeNull();
    fireEvent.click(screen.getByTestId("nav-more"));
    expect(screen.getByTestId("nav-more").getAttribute("aria-expanded")).toBe("true");
    fireEvent.click(screen.getByTestId("nav-system"));
    expect(screen.getByTestId("page-system-data")).toBeTruthy();
    expect(screen.getByTestId("nav-more").className).toContain("active");
    expect(screen.getByTestId("nav-more").getAttribute("aria-expanded")).toBe("false"); // the menu closed
    fireEvent.click(screen.getByTestId("nav-more"));
    fireEvent.click(screen.getByTestId("nav-about"));
    expect(screen.getByTestId("page-about")).toBeTruthy();
  });
});

describe("theme toggle", () => {
  it("switches data-theme on <html>, marks the choice and remembers it", () => {
    renderDashboard();
    fireEvent.click(screen.getByTestId("theme-light"));
    expect(document.documentElement.dataset.theme).toBe("light");
    expect(screen.getByTestId("theme-light").getAttribute("aria-checked")).toBe("true");
    expect(screen.getByTestId("theme-dark").getAttribute("aria-checked")).toBe("false");
    expect(localStorage.getItem("linetwin.theme")).toBe("light");
    fireEvent.click(screen.getByTestId("theme-dark"));
    expect(document.documentElement.dataset.theme).toBe("dark");
    expect(themeStore.get()).toBe("dark");
    expect(localStorage.getItem("linetwin.theme")).toBe("dark");
  });
});

describe("status panel", () => {
  it("opens with the connection, the API key field and the label mode; Escape closes it", () => {
    renderDashboard();
    expect(screen.queryByTestId("status-panel")).toBeNull();
    fireEvent.click(screen.getByTestId("status-button"));
    expect(screen.getByTestId("connection-pill").textContent).toContain("Connected");
    expect(document.getElementById("api-key")).not.toBeNull();
    expect(screen.getByRole("button", { name: /labels/ })).toBeTruthy();
    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.getByTestId("status-button").getAttribute("aria-expanded")).toBe("false");
  });

  it("stays open while the backend needs a key, so the key field is never out of reach", () => {
    renderDashboard({ auth: { ...INITIAL_AUTH, status: "needsKey" } });
    expect(screen.getByTestId("status-panel")).toBeTruthy();
    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.getByTestId("status-panel")).toBeTruthy();
  });
});
