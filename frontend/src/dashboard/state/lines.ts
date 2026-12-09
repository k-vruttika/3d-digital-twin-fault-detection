/**
 * Production lines of a plant (ADR 0033), pure helpers: the lines `GET /line` lists, the part of the
 * line response one line covers, and the plain-words labels for which line the model learnt from.
 * A one-line run has no plant: every helper then leaves the line as it is.
 */
import type { LineResponse } from "../../api/types.ts";

export type LineGroup = NonNullable<LineResponse["lines"]>[number];

/** The lines of a plant; empty for a one-line run (no line selector then). */
export function plantLines(line: LineResponse | null): LineGroup[] {
  const groups = line?.lines ?? [];
  return groups.length > 1 ? groups : [];
}

/** The line a machine belongs to, in a plant; null for a one-line run or an unknown machine. */
export function lineOf(line: LineResponse | null, machineId: string): LineGroup | null {
  return plantLines(line).find((g) => g.machineIds.includes(machineId)) ?? null;
}

/** "line2" -> "Line 2" (the name GET /line gives wins; this is the fallback). */
export function lineDisplayName(line: LineResponse | null, lineId: string): string {
  const named = (line?.lines ?? []).find((g) => g.lineId === lineId)?.name;
  if (named !== undefined && named !== "") return named;
  const m = /^line[-_ ]?(\d+)$/i.exec(lineId);
  return m === null ? lineId : `Line ${m[1] ?? ""}`;
}

/** "Model trained on Line 1 data"; null when the backend gives no training line (a one-line run). */
export function trainedOnText(line: LineResponse | null, trainedOnLine: string | null | undefined): string | null {
  if (trainedOnLine === null || trainedOnLine === undefined || trainedOnLine === "") return null;
  return `Model trained on ${lineDisplayName(line, trainedOnLine)} data`;
}

export const NO_MODEL_TEXT = "No model for this line";

const cache = new WeakMap<LineResponse, Map<string, LineResponse>>();

/**
 * The line response cut down to one line of a plant (same object for the same inputs, so React
 * stores and memos keep their identity). `lineId` null, unknown, or a one-line run: unchanged.
 */
export function shownLine(line: LineResponse, lineId: string | null): LineResponse {
  if (lineId === null) return line;
  const group = plantLines(line).find((g) => g.lineId === lineId);
  if (group === undefined) return line;
  let byLine = cache.get(line);
  if (byLine === undefined) {
    byLine = new Map();
    cache.set(line, byLine);
  }
  const hit = byLine.get(lineId);
  if (hit !== undefined) return hit;
  const ids = new Set(group.machineIds);
  const pick = <T>(rec: Record<string, T>): Record<string, T> => Object.fromEntries(Object.entries(rec).filter(([id]) => ids.has(id)));
  const sub: LineResponse = {
    ...line,
    lineId: group.lineId,
    lines: [group],
    machines: line.machines.filter((m) => ids.has(m.id)),
    buffers: line.buffers.filter((b) => ids.has(b.from) && ids.has(b.to)),
    topology: {
      order: line.topology.order.filter((id) => ids.has(id)),
      upstream: pick(line.topology.upstream),
      downstream: pick(line.topology.downstream),
    },
  };
  byLine.set(lineId, sub);
  return sub;
}

/** The simulator's speed when it is not real time (a faster demo says so, ADR 0033); else null. */
export function simulationSpeed(line: LineResponse | null): number | null {
  const s = line?.simulationSpeed ?? null;
  return s === null || s === 1 ? null : s;
}
