/**
 * Replay: scrub back through the stored history (the REPLAY band with play / speeds / scrubber
 * appears above while replay is on), the stored history chart of the chosen machine, and the
 * timeline strip.
 */
import { useEffect } from "react";

import { HistoryPanel } from "../charts/HistoryPanel.tsx";
import { ReplayButton } from "../components/ReplayBar.tsx";
import { useModel, useServices } from "../context.ts";
import { useStore } from "../state/store.ts";
import { LineSelector } from "../shell/LineSelector.tsx";
import { SubPills } from "../shell/SubPills.tsx";
import { useShownLine } from "../useShownLine.ts";
import { Timeline } from "../shell/Timeline.tsx";
import { GlassCard } from "../ui/GlassCard.tsx";
import { Page } from "./Page.tsx";

export function ReplayPage() {
  const model = useModel();
  const { replay } = useServices();
  const line = useShownLine();
  const selection = useStore(model.selection);
  const rs = useStore(replay.state);
  const order = line?.topology.order ?? [];
  const shown = selection !== null && order.includes(selection) ? selection : (order[0] ?? null);
  // the history chart follows the selection: start on the first machine when none is selected
  useEffect(() => {
    if (selection === null && shown !== null) model.select(shown);
  }, [model, selection, shown]);
  return (
    <Page testId="page-replay" className="page-fill">
      <LineSelector />
      <SubPills
        id="replay"
        label="Machine"
        items={order.map((id) => ({
          key: id,
          label: id,
          active: shown === id,
          onSelect: () => {
            model.select(id);
          },
          testId: `replay-machine-${id}`,
        }))}
      />
      <div className="grid grid-single grid-fill">
        <GlassCard
          title="History"
          subtitle={rs.active ? "replay on" : undefined}
          info={rs.active ? "The whole dashboard shows the line as of the scrubbed time." : "Stored history: enter replay to scrub through it."}
          className="span-all history-card"
        >
          <div className="card-tools">
            <ReplayButton replay={replay} />
          </div>
          {shown === null ? <p className="empty">Waiting for the line layout…</p> : <HistoryPanel />}
        </GlassCard>
      </div>
      <Timeline />
    </Page>
  );
}
