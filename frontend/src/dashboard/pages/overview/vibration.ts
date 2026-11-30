/** Geometry of the Overview vibration area chart (pure; unit tested). */
import { gapRuns } from "../../charts/annotations.ts";
import type { ChartPoint } from "../../charts/series.ts";

export const VIB_WINDOW_S = 15 * 60;
export const VW = 300;
export const VH = 70;

export interface AreaGeometry {
  areas: string[];
  gaps: [number, number][];
  marker: number | null;
}

/** SVG geometry for the area chart: one closed path per run of values, gap spans, marker x. */
export function areaGeometry(points: readonly ChartPoint[], from: number, to: number, markerTs: number | null): AreaGeometry {
  const vals = points.filter((p) => p.y !== null).map((p) => p.y as number);
  if (vals.length === 0 || to <= from) return { areas: [], gaps: [], marker: null };
  let lo = Math.min(...vals);
  let hi = Math.max(...vals);
  const pad = Math.max((hi - lo) * 0.15, 0.05);
  lo -= pad;
  hi += pad;
  const x = (t: number): number => ((t - from) / (to - from)) * VW;
  const y = (v: number): number => VH - ((v - lo) / (hi - lo)) * (VH - 4);
  const areas: string[] = [];
  let run: ChartPoint[] = [];
  const close = (): void => {
    const first = run[0];
    const last = run.at(-1);
    if (first !== undefined && last !== undefined) {
      const line = run.map((p, i) => `${i === 0 ? "M" : "L"}${x(p.x).toFixed(1)} ${y(p.y as number).toFixed(1)}`).join(" ");
      areas.push(`${line} L${x(last.x).toFixed(1)} ${String(VH)} L${x(first.x).toFixed(1)} ${String(VH)} Z`);
    }
    run = [];
  };
  for (const p of points) {
    if (p.y === null) close();
    else run.push(p);
  }
  close();
  return {
    areas,
    gaps: gapRuns(points).map(([a, b]) => [x(a), x(b)] as [number, number]),
    marker: markerTs !== null && markerTs >= from && markerTs <= to ? x(markerTs) : null,
  };
}
