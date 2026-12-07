/**
 * Overview: only what an operator needs at a glance. The line status and the focus machine's vitals
 * (top row), machine pills to change the focus, and three cards: the live twin preview, the AI
 * prediction (with a visible "About these predictions" line) and the active alerts; the timeline
 * below. Sensor charts are on Machines, buffers and data sources on System.
 */
import { Maximize2 } from "lucide-react";

import { useModel } from "../context.ts";
import { useStore } from "../state/store.ts";
import { SubPills, type SubPill } from "../shell/SubPills.tsx";
import { Timeline } from "../shell/Timeline.tsx";
import { GlassCard } from "../ui/GlassCard.tsx";
import { Page } from "./Page.tsx";
import { AlertsCard } from "./overview/AlertsCard.tsx";
import { focusMachine, shortModel } from "./overview/overviewModel.ts";
import { PredictionCard } from "./overview/PredictionCard.tsx";
import { TopRow } from "./overview/TopRow.tsx";
import { TwinPreview } from "./overview/TwinPreview.tsx";

const NO_DATA = new Set(["STALE", "OFFLINE"]);

export function OverviewPage() {
  const model = useModel();
  const line = useStore(model.line);
  const machines = useStore(model.machines);
  const alerts = useStore(model.alerts);
  const selection = useStore(model.selection);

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

  // "All machines" lets the focus follow the machine that needs attention; a machine pill pins it
  const pills: SubPill[] = [
    {
      key: "all",
      label: "All machines",
      to: "/",
      active: selection === null,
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
        active: selection === id,
        dim: st === null || NO_DATA.has(st),
        onSelect: () => {
          model.select(id);
        },
        testId: `sub-${id}`,
      };
    }),
  ];

  return (
    <Page testId="page-overview">
      <TopRow focus={focus} line={line} />
      <SubPills id="overview" label="Focus machine" items={pills} />
      <div className="grid grid-overview">
        <GlassCard
          title="Live twin"
          info={<TwinInfo />}
          action={{ to: "/twin", label: "Open the 3D twin", icon: <Maximize2 size={16} /> }}
          className="twin-card"
          testId="twin-card"
        >
          <TwinPreview line={line} focus={focus} onSelect={(id) => { model.select(id); }} />
        </GlassCard>
        <PredictionCard focus={focus} />
        <AlertsCard />
      </div>
      <Timeline />
    </Page>
  );
}

/** "Real-time view from the mock source · model GRU v1": the real source and model, never hard-coded. */
function TwinInfo() {
  const model = useModel();
  const sources = useStore(model.sources);
  const mode = useStore(model.modeStore);
  const info = useStore(model.inference)?.inference ?? null;
  const name = info?.enabled === true ? shortModel(info.modelVersion ?? info.model ?? null) : null;
  return (
    <>
      {mode === "replay" ? "Replay" : "Real-time"} view of the line from the {sources?.active ?? "active"} source
      {name !== null ? `, predictions by ${name}` : ""}. Click a machine to focus it; open the full 3D twin with the corner button.
    </>
  );
}
