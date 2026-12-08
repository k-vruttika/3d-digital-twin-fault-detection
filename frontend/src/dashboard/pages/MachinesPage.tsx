/**
 * Machines: one glass card per machine (state, key readings, alerts, the +30 s prediction) linking to
 * its detail page. Machine detail: readings, live and history charts, prediction, alerts, commands.
 */
import { motion } from "motion/react";
import { useEffect } from "react";
import { Link, useParams } from "react-router-dom";

import type { SensorField } from "../../api/types.ts";
import { stateLabel } from "../../engine/visuals.ts";
import { HistoryPanel } from "../charts/HistoryPanel.tsx";
import { LiveCharts } from "../charts/LiveCharts.tsx";
import { CommandPanel } from "../components/CommandPanel.tsx";
import { DetailsPanel } from "../components/DetailsPanel.tsx";
import { PredictionSummary } from "../components/PredictionPanel.tsx";
import { useModel } from "../context.ts";
import { displayUnit, formatValue } from "../format.ts";
import { lineOf } from "../state/lines.ts";
import { rootCauseOf } from "../state/model.ts";
import { useStore } from "../state/store.ts";
import { LineSelector } from "../shell/LineSelector.tsx";
import { SubPills } from "../shell/SubPills.tsx";
import { useShownLine } from "../useShownLine.ts";
import { toneOfState } from "../shell/nav.ts";
import { GlassCard } from "../ui/GlassCard.tsx";
import { CARD } from "../ui/motion.ts";
import { Tag } from "../ui/Tag.tsx";
import { Page } from "./Page.tsx";

const KEY_SENSORS: SensorField[] = ["speed", "vib", "temp", "load"];

export function MachinesPage() {
  const model = useModel();
  const line = useShownLine();
  const full = useStore(model.line);
  const machines = useStore(model.machines);
  const lineView = useStore(model.lineView);
  const alerts = useStore(model.alerts);
  const conn = useStore(model.connection);
  if (line === null) {
    return (
      <Page>
        <p className="empty">Waiting for the line layout…</p>
      </Page>
    );
  }
  return (
    <Page testId="page-machines">
      <LineSelector />
      <div className="machine-grid">
        {line.topology.order.map((id) => {
          const cfg = line.machines.find((m) => m.id === id);
          const m = machines[id];
          const state = m?.state ?? null;
          const label = stateLabel({ state, rootCause: rootCauseOf(lineView, id), reason: m?.reason ?? null, parts: [], connected: conn.status === "connected" });
          const n = [...alerts.values()].filter((a) => a.machineId === id && a.active).length;
          return (
            <motion.div key={id} variants={CARD}>
              <Link to={`/machines/${id}`} className="card machine-card" data-testid={`machine-card-${id}`}>
                <header className="card-head">
                  <div>
                    <h3>{id}</h3>
                    <p className="mono card-sub">{cfg?.name ?? ""}</p>
                    {(line.lines ?? []).length > 1 && <p className="micro card-line">{lineOf(full, id)?.name ?? ""}</p>}
                  </div>
                  <Tag tone={toneOfState(state)}>{label}</Tag>
                </header>
                <dl className="mini-readings">
                  {KEY_SENSORS.filter((s) => cfg === undefined || cfg.sensors.includes(s)).map((s) => {
                    const v = m?.reading === null || m?.reading === undefined ? null : (m.reading as unknown as Record<string, number | null>)[s];
                    const spec = line.sensors[s];
                    return (
                      <div key={s}>
                        <dt className="lab">{s}</dt>
                        <dd>
                          <span className="num">{formatValue(v, s)}</span> <em>{spec === undefined ? "" : displayUnit(spec.unit)}</em>
                        </dd>
                      </div>
                    );
                  })}
                </dl>
                <PredictionSummary id={id} />
                <p className="mono">
                  {n === 0 ? "no active alerts" : `${String(n)} active alert${n === 1 ? "" : "s"}`}
                  {m?.dataQuality?.status === "DEGRADED" ? " · data quality DEGRADED" : ""}
                </p>
              </Link>
            </motion.div>
          );
        })}
      </div>
    </Page>
  );
}

export function MachineDetailPage({ view }: { view: "live" | "history" }) {
  const { id = "" } = useParams();
  const model = useModel();
  const line = useStore(model.line);
  const known = line?.machines.some((m) => m.id === id) ?? false;
  useEffect(() => {
    if (known) model.select(id);
  }, [model, id, known]);
  if (line !== null && !known) {
    return (
      <Page>
        <p className="empty">
          There is no machine {id} on this line. <Link to="/machines">All machines</Link>
        </p>
      </Page>
    );
  }
  return (
    <Page testId="page-machine">
      <div className="detail-grid">
        <GlassCard className="detail-main" label={`Details of ${id}`}>
          <DetailsPanel />
        </GlassCard>
        <div className="detail-side">
          <GlassCard label={`Commands for ${id}`}>
            <CommandPanel />
          </GlassCard>
        </div>
        <GlassCard title="Sensor charts" info={view === "live" ? `Live readings of ${id}.` : `Stored history of ${id}.`} className="detail-charts">
          <SubPills
            id="machine-charts"
            label="Charts"
            items={[
              { key: "live", label: "Live charts", to: `/machines/${id}`, active: view === "live", testId: "tab-live" },
              { key: "history", label: "History", to: `/machines/${id}/history`, active: view === "history", testId: "tab-history" },
            ]}
          />
          {view === "live" ? <LiveCharts /> : <HistoryPanel />}
        </GlassCard>
      </div>
    </Page>
  );
}
