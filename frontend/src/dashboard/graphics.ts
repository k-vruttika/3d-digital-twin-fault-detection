/**
 * Graphics mode: "full" (glass blur, endless decorative animations) or "lite" (same colours and
 * layout, solid semi-transparent backgrounds instead of blur, no endless animations, numbers
 * change without a tween). A display preference kept in localStorage, like the theme; without a
 * saved choice it follows prefers-reduced-motion (reduce -> lite). CSS reads `data-graphics` on
 * <html>.
 *
 * Lite is the quick fix on weak or GPU-less machines (software rendering), where re-rasterising
 * blurred layers every frame can stall the page for seconds. The e2e tests run in lite mode
 * (Playwright emulates reduced motion, playwright.config.ts).
 *
 * The same module pauses endless CSS animations while the tab is hidden (`data-hidden` on <html>)
 * and offers `usePauseOffscreen` for animated elements that can scroll out of view.
 */
import { useEffect, useRef, type RefObject } from "react";

import { createStore, useStore } from "./state/store.ts";

export type GraphicsMode = "full" | "lite";

const GRAPHICS_KEY = "linetwin.graphics";
const REDUCED_MOTION = "(prefers-reduced-motion: reduce)";

function mediaMatches(query: string): boolean {
  try {
    return typeof matchMedia === "function" && matchMedia(query).matches;
  } catch {
    return false;
  }
}

function systemMode(): GraphicsMode {
  return mediaMatches(REDUCED_MOTION) ? "lite" : "full";
}

function savedMode(): GraphicsMode | null {
  try {
    const v = typeof localStorage === "undefined" ? null : localStorage.getItem(GRAPHICS_KEY);
    return v === "full" || v === "lite" ? v : null;
  } catch {
    return null;
  }
}

function applyGraphicsAttribute(mode: GraphicsMode): void {
  try {
    if (typeof document !== "undefined") document.documentElement.dataset.graphics = mode;
  } catch {
    // no document (e.g. a worker): nothing to style
  }
}

export const graphicsStore = createStore<GraphicsMode>(savedMode() ?? systemMode());
applyGraphicsAttribute(graphicsStore.get());

export function setGraphics(mode: GraphicsMode): void {
  applyGraphicsAttribute(mode);
  graphicsStore.set(mode);
  try {
    localStorage.setItem(GRAPHICS_KEY, mode);
  } catch {
    // storage disabled: the choice lasts for this page only
  }
}

export function useGraphics(): GraphicsMode {
  return useStore(graphicsStore);
}

/** True when motion should be skipped: lite mode (which reduced motion turns on by default) or reduced motion itself. */
export function motionReduced(): boolean {
  return graphicsStore.get() === "lite" || mediaMatches(REDUCED_MOTION);
}

// endless animations pause while the tab is hidden (browsers throttle, but do not always stop, them)
function applyHidden(): void {
  try {
    if (typeof document !== "undefined") document.documentElement.toggleAttribute("data-hidden", document.hidden);
  } catch {
    // no document
  }
}
if (typeof document !== "undefined") {
  applyHidden();
  document.addEventListener("visibilitychange", applyHidden);
}

/**
 * Marks the element `data-offscreen` while it is out of the viewport; CSS pauses the endless
 * animations inside it. A no-op without IntersectionObserver (jsdom).
 */
export function usePauseOffscreen<T extends Element>(): RefObject<T | null> {
  const ref = useRef<T | null>(null);
  useEffect(() => {
    const el = ref.current;
    if (el === null || typeof IntersectionObserver !== "function") return;
    const io = new IntersectionObserver((entries) => {
      for (const e of entries) e.target.toggleAttribute("data-offscreen", !e.isIntersecting);
    });
    io.observe(el);
    return () => {
      io.disconnect();
    };
  }, []);
  return ref;
}
