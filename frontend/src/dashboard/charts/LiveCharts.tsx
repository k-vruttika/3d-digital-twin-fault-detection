/**
 * Live sensor charts for the selected machine: one small chart per sensor over the last
 * `liveWindowS` seconds of event time (data: useRecentReadings).
 */
import { useMemo } from "react";

import type { LineResponse, SensorField } from "../../api/types.ts";
import { useModel } from "../context.ts";
import { axisTitle } from "../format.ts";
import { useStore } from "../state/store.ts";
import { readingsToSeries } from "./series.ts";
import { SensorChart } from "./SensorChart.tsx";
import { useAlertMarkers } from "./useAlertMarkers.ts";
import { useRecentReadings } from "./useRecentReadings.ts";

function MachineLiveCharts({ id, line }: { id: string; line: LineResponse }) {
  const model = useModel();
  const mode = useStore(model.modeStore);
  const cfg = model.cfg;
  const readings = useRecentReadings(id, cfg.liveWindowS, cfg.liveRefreshMs);
  const markers = useAlertMarkers(id);

  const sensors = useMemo(() => (line.machines.find((m) => m.id === id)?.sensors ?? []) as SensorField[], [line, id]);
  const series = useMemo(() => {
    const last = readings.at(-1);
    const xMax = last === undefined ? null : Date.parse(last.ts);
    return sensors.map((s) => ({
      sensor: s,
      points: readingsToSeries(readings, s, cfg),
      xMin: xMax === null ? null : xMax - cfg.liveWindowS * 1000,
      xMax,
    }));
  }, [readings, sensors, cfg]);

  return (
    <div data-testid="live-charts">
      <p className="small muted">
        {id}: last {Math.round(cfg.liveWindowS / 60)} min of event time
        {mode === "replay" ? " (paused in replay mode; see History)" : ""}. Gaps are missing values. No alarm limits are
        drawn: the backend provides none.
      </p>
      <div className="chart-grid">
        {series.map((s) => (
          <SensorChart
            key={s.sensor}
            testId={`live-chart-${s.sensor}`}
            data={{ label: s.sensor, yTitle: axisTitle(s.sensor, line.sensors[s.sensor]), points: s.points, xMin: s.xMin, xMax: s.xMax, markers }}
          />
        ))}
      </div>
    </div>
  );
}

export function LiveCharts() {
  const model = useModel();
  const id = useStore(model.selection);
  const line = useStore(model.line);
  if (id === null || line === null) return <p className="muted">Select a machine to see its live sensor charts.</p>;
  // Keyed by machine: switching machines starts with a fresh buffer.
  return <MachineLiveCharts key={id} id={id} line={line} />;
}
