/**
 * Factory props in the 3D view on or off (pallets, crates, rack, cabinets, forklift, bollards; the
 * hall itself stays). A display preference kept in localStorage, like the theme; on by default.
 * Turning them off is the quick fix when the 3D view runs slowly on a weak machine.
 */
import { createStore, useStore } from "./state/store.ts";

const DECOR_KEY = "linetwin.props";

function savedDecor(): boolean | null {
  try {
    const v = typeof localStorage === "undefined" ? null : localStorage.getItem(DECOR_KEY);
    return v === "on" ? true : v === "off" ? false : null;
  } catch {
    return null;
  }
}

export const decorStore = createStore<boolean>(savedDecor() ?? true);

export function setDecor(on: boolean): void {
  decorStore.set(on);
  try {
    localStorage.setItem(DECOR_KEY, on ? "on" : "off");
  } catch {
    // storage disabled: the choice lasts for this page only
  }
}

export function useDecor(): boolean {
  return useStore(decorStore);
}
