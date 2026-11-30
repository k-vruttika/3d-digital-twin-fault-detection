/** Geometry of the Overview twin preview (pure; unit tested): boxes per machine kind, scaled to fit. */
import type { LineResponse, MachineKind } from "../../../api/types.ts";

export const W = 600;
export const H = 400;
export const MARGIN = 24;
export const CHAR_PX = 6.7;
export const TAG_H = 24;
/** Room above the highest model for its tag (and the focus tag's extra row), and below the lowest. */
const TAG_ROOM = 76;
const FOOT_ROOM = 14;
/** Largest scale: a short line does not blow up into cartoon size. */
const MAX_S = 1.45;
/** Gap between neighbours: along the belt axis (diagonal layout) and side by side (flat fallback). */
const GAP_DIAG = 52;
const GAP_FLAT = 34;

interface Box {
  hw: number;
  hd: number;
  h: number;
}

const SIZE: Record<MachineKind | "default", Box> = {
  CONVEYOR: { hw: 66, hd: 30, h: 18 },
  CNC: { hw: 80, hd: 38, h: 54 },
  INSPECTION: { hw: 52, hd: 24, h: 34 },
  default: { hw: 56, hd: 26, h: 28 },
};

export interface Placed {
  id: string;
  kind: MachineKind | undefined;
  /** centre of the footprint on screen; by is the footprint's ground y */
  cx: number;
  by: number;
  s: number;
  hw: number;
  hd: number;
  h: number;
}

interface Raw extends Box {
  id: string;
  kind: MachineKind | undefined;
  x: number;
  y: number;
}

/** Scale and offset a layout (unit scale) so it fills the stage, tags included. */
function fit(raw: Raw[]): Placed[] {
  const minX = Math.min(...raw.map((m) => m.x - m.hw));
  const maxX = Math.max(...raw.map((m) => m.x + m.hw));
  const minY = Math.min(...raw.map((m) => m.y - m.hd - modelTop(m, m.kind)));
  const maxY = Math.max(...raw.map((m) => m.y + m.hd));
  const s = Math.min(MAX_S, (W - 2 * MARGIN) / Math.max(1, maxX - minX), (H - TAG_ROOM - FOOT_ROOM) / Math.max(1, maxY - minY));
  const ox = (W - (maxX - minX) * s) / 2 - minX * s;
  const oy = TAG_ROOM + (H - TAG_ROOM - FOOT_ROOM - (maxY - minY) * s) / 2 - minY * s;
  return raw.map((m) => ({ id: m.id, kind: m.kind, cx: ox + m.x * s, by: oy + m.y * s, s, hw: m.hw * s, hd: m.hd * s, h: m.h * s }));
}

/**
 * The line in material-flow order, scaled to fill the stage. Machines sit along the isometric belt
 * axis (down and to the right, the way the conveyors run), which uses the stage's height; a long
 * line falls back to one row when that is larger.
 */
export function placeMachines(line: LineResponse): Placed[] {
  const sizes = line.topology.order.map((id) => {
    const kind = line.machines.find((m) => m.id === id)?.kind;
    return { id, kind, ...((kind === undefined ? undefined : (SIZE as Partial<Record<string, Box>>)[kind]) ?? SIZE.default) };
  });
  if (sizes.length === 0) return [];
  // diagonal: one step along u moves (hw/2, hd/2) on screen
  const diag: Raw[] = [];
  let x = 0;
  let y = 0;
  sizes.forEach((m, i) => {
    const prev = sizes[i - 1];
    if (prev !== undefined) {
      const dx = (prev.hw + m.hw) / 2 + GAP_DIAG;
      x += dx;
      y += (dx * (prev.hd / prev.hw + m.hd / m.hw)) / 2;
    }
    diag.push({ ...m, x, y });
  });
  const flat: Raw[] = [];
  x = 0;
  sizes.forEach((m, i) => {
    const prev = sizes[i - 1];
    if (prev !== undefined) x += prev.hw + m.hw + GAP_FLAT;
    flat.push({ ...m, x, y: 0 });
  });
  const a = fit(diag);
  const b = fit(flat);
  return (a[0]?.s ?? 0) >= (b[0]?.s ?? 0) ? a : b;
}

/** How tall the model is (px): where its tag and the focus ring go. */
export function modelTop(m: Box, kind: MachineKind | undefined): number {
  if (kind === "CNC") return m.h * 1.18;
  if (kind === "INSPECTION") return m.h * 1.6;
  if (kind === "CONVEYOR") return m.h * 1.2;
  return m.h;
}
