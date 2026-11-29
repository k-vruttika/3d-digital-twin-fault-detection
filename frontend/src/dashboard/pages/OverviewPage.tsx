/**
 * Overview (the mockup, design-ref/linetwin_blush_*.png): focus machine and vitals, sub-pills for the
 * focus (All machines / one machine) and two other views (Buffers, Data sources, `?show=`), the card
 * grid (live twin preview, vibration, AI prediction, alerts, about these predictions) and the timeline.
 */
import { Maximize2 } from "lucide-react";
import { useSearchParams } from "react-router-dom";

import { bufferStatus } from "../../engine/visuals.ts";
import { SourcesPanel } from "../components/SourcesPanel.tsx";
import { useModel } from "../context.ts";
import { useStore } from "../state/store.ts";
import { SubPills, type SubPill } from "../shell/SubPills.tsx";
import { Timeline } from "../shell/Timeline.tsx";
import { GlassCard } from "../ui/GlassCard.tsx";
import { Page } from "./Page.tsx";
import { AboutCard } from "./overview/AboutCard.tsx";
import { AlertsCard } from "./overview/AlertsCard.tsx";
import { focusMachine, shortModel } from "./overview/overviewModel.ts";
import { PredictionCard } from "./overview/PredictionCard.tsx";
import { TopRow } from "./overview/TopRow.tsx";
import { TwinPreview } from "./overview/TwinPreview.tsx";
import { VibrationCard } from "./overview/VibrationCard.tsx";

const NO_DATA = new Set(["STALE", "OFFLINE"]);

function BuffersCard() {
  const model = useModel();
  const line = useStore(model.line);
  const machines = useStore(model.machines);
  if (line === null) return null;
  return (
    <GlassCard title="Buffers" subtitle="inferred from neighbour states · no counts are reported" className="span-all" testId="buffers-card">
      <ul className="buffer-rows">
        {line.buffers.map((b) => {
          const s = bufferStatus(b.from, machines[b.from]?.state ?? null, b.to, machines[b.to]?.state ?? null);
          return (
            <li key={b.id} className="alert-row" data-testid={`buffer-${b.id}`}>
              <i className="dot" data-tone={s.status === "FLOWING" ? "ok" : s.status === "UNKNOWN" ? "idle" : "warn"} aria-hidden="true" />
              <span>
                <span className="alert-title">
                  {b.from} → {b.to} · {s.status}
                </span>
                <span className="mono">
                  {b.id} · capacity {b.capacity} · {s.why}
                </span>
              </span>
            </li>
          );
        })}
      </ul>
    </GlassCard>
  );
}

export function OverviewPage() {
  const model = useModel();
  const line = useStore(model.line);
  const machines = useStore(model.machines);
  const alerts = useStore(model.alerts);
  const selection = useStore(model.selection);
  const [params] = useSearchParams();
  const show = params.get("show");

  if (line === null) {
    return (
      <Page>
        <p className="empty">Waiting for the line layout…</p>
      </Page>
    );
  }
  const order = line.topology.order;
  const states = Object.fromEntries(order.map((id) => [id, machines[id]?.state ?? null]));
  const focus = selection !== null && order.includes(selection) ? selection : (focusMachine(order, states, alerts.values()) ?? order[0] ?? "");

  // machine pills and "All machines" set the focus and leave the Buffers / Data sources view
  const pills: SubPill[] = [
    {
      key: "all",
      label: "All machines",
      to: "/",
      active: show === null && selection === null,
      onSelect: () => {
        model.select(null);
      },
      testId: "sub-all",
    },
    ...order.map((id) => {
      const st = machines[id]?.state ?? null;
      return {
        key: id,
        label: id,
        to: "/",
        active: show === null && selection === id,
        dim: st === null || NO_DATA.has(st),
        onSelect: () => {
          model.select(id);
        },
        testId: `sub-${id}`,
      };
    }),
    { key: "buffers", label: "Buffers", to: "/?show=buffers", active: show === "buffers", testId: "sub-buffers" },
    { key: "sources", label: "Data sources", to: "/?show=sources", active: show === "sources", testId: "sub-sources" },
  ];

  return (
    <Page testId="page-overview">
      <TopRow focus={focus} line={line} />
      <SubPills id="overview" label="Overview views" items={pills} />
      {show === "buffers" ? (
        <div className="grid grid-single">
          <BuffersCard />
        </div>
      ) : show === "sources" ? (
        <div className="grid grid-single">
          <GlassCard title="Data sources" subtitle="active source, ingestion and data quality" className="span-all" testId="sources-card">
            <SourcesPanel />
          </GlassCard>
        </div>
      ) : (
        <div className="grid grid-overview">
          <GlassCard
            title="Live twin"
            subtitle={<TwinSubtitle />}
            action={{ to: "/twin", label: "Open the 3D twin", icon: <Maximize2 size={16} /> }}
            className="twin-card"
            testId="twin-card"
          >
            <TwinPreview line={line} focus={focus} onSelect={(id) => { model.select(id); }} />
          </GlassCard>
          <VibrationCard focus={focus} />
          <PredictionCard focus={focus} />
          <AlertsCard />
          <AboutCard />
        </div>
      )}
      <Timeline />
    </Page>
  );
}

/** "real-time · mock · model GRU v1": the real source and model, never hard-coded. */
function TwinSubtitle() {
  const model = useModel();
  const sources = useStore(model.sources);
  const mode = useStore(model.modeStore);
  const info = useStore(model.inference)?.inference ?? null;
  const name = info?.enabled === true ? shortModel(info.modelVersion ?? info.model ?? null) : null;
  return (
    <>
      {mode === "replay" ? "replay" : "real-time"} · {sources?.active ?? "source"}
      {name !== null ? ` · model ${name}` : ""}
    </>
  );
}
