/**
 * Vibration card (Overview): the focus machine's measured vibration over the last 15 minutes as a
 * blush area. Measurements only (the backend makes no vibration forecast). Missing values stay gaps
 * and are hatched; the vertical line marks the newest alert raised in the window; the footer shows
 * the latest value and the change over the window.
 */
import { Activity } from "lucide-react";

import { useModel } from "../../context.ts";
import { formatTime } from "../../format.ts";
import { readingsToSeries } from "../../charts/series.ts";
import { useAlertMarkers } from "../../charts/useAlertMarkers.ts";
import { useRecentReadings } from "../../charts/useRecentReadings.ts";
import { GlassCard } from "../../ui/GlassCard.tsx";
import { AnimatedNumber } from "../../ui/AnimatedNumber.tsx";
import { useStore } from "../../state/store.ts";
import { areaGeometry, VH, VIB_WINDOW_S, VW } from "./vibration.ts";

export function VibrationCard({ focus }: { focus: string }) {
  const model = useModel();
  const readings = useRecentReadings(focus, VIB_WINDOW_S);
  const markers = useAlertMarkers(focus);
  const points = readingsToSeries(readings, "vib", model.cfg);
  const values = points.filter((p) => p.y !== null) as { x: number; y: number }[];
  const last = values.at(-1) ?? null;
  const first = values[0] ?? null;
  const asOf = useStore(model.asOf);
  // anchored on event time (the newest value, else the newest data shown), never the wall clock
  const to = last?.x ?? (asOf === null ? 0 : Date.parse(asOf));
  const from = to - VIB_WINDOW_S * 1000;
  const marker = markers.filter((m) => m.x >= from && m.x <= to).at(-1) ?? null;
  const g = areaGeometry(points, from, to, marker?.x ?? null);
  const delta = last !== null && first !== null && values.length > 1 ? last.y - first.y : null;
  return (
    <GlassCard
      title="Vibration"
      subtitle={`${focus} · last 15 min`}
      action={{ to: `/machines/${focus}`, label: `Charts for ${focus}`, icon: <Activity size={16} /> }}
      testId="vibration-card"
    >
      {g.areas.length === 0 ? (
        <p className="empty">No vibration data in the last 15 minutes.</p>
      ) : (
        <svg className="wave" viewBox={`0 0 ${String(VW)} ${String(VH)}`} preserveAspectRatio="none" role="img" aria-label={`${focus} vibration, last 15 minutes`}>
          <defs>
            <pattern id="vib-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <line x1="0" y1="0" x2="0" y2="6" className="hatch-line" />
            </pattern>
          </defs>
          {g.gaps.map(([a, b]) => (
            <rect key={`${String(a)}-${String(b)}`} x={a} width={b - a} height={VH} fill="url(#vib-hatch)" data-testid="vib-gap">
              <title>no data</title>
            </rect>
          ))}
          {g.areas.map((d) => (
            <path key={d} className="wave-area" d={d} />
          ))}
          {g.marker !== null && marker !== null && (
            <line className="wave-marker" x1={g.marker} x2={g.marker} y1={0} y2={VH}>
              <title>{marker.label}</title>
            </line>
          )}
        </svg>
      )}
      <div className="foot">
        <span>
          Now: <b><AnimatedNumber value={last?.y ?? null} decimals={2} testId="vib-now" /></b> mm/s
        </span>
        {delta !== null && (
          <span className="delta" title={`change since ${formatTime(first?.x ?? null)}`}>
            {delta >= 0 ? "+" : "−"}
            {Math.abs(delta).toFixed(1)} {delta >= 0 ? "▲" : "▼"}
          </span>
        )}
      </div>
    </GlassCard>
  );
}
