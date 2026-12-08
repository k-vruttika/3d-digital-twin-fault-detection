/**
 * Live Twin: the Three.js twin full size inside glass, with its machine labels (key labels or all
 * labels), Replay (scrub the twin back in time), and the machine strip below it (a listbox: arrow keys
 * move the selection, Escape clears).
 */
import { Link } from "react-router-dom";

import { MachineList } from "../components/MachineList.tsx";
import { ReplayButton } from "../components/ReplayBar.tsx";
import { TwinView } from "../components/TwinView.tsx";
import { useModel, useServices } from "../context.ts";
import { setDecor, useDecor } from "../decor.ts";
import { useStore } from "../state/store.ts";
import { LineSelector } from "../shell/LineSelector.tsx";
import { GlassCard } from "../ui/GlassCard.tsx";
import { Page } from "./Page.tsx";

export function LiveTwinPage() {
  return (
    <Page testId="page-twin" className="page-fill">
      <LineSelector />
      <GlassCard
        title="Live twin"
        info="3D view of the line. Drag to orbit, scroll to zoom, click a machine to select it. With several lines, click a line's name on the floor (or pick it above) to fly to it."
        className="twin-full"
        testId="twin-full-card"
        tools={<TwinTools />}
      >
        <div className="twin-host">
          <TwinView />
        </div>
        <div className="strip-host">
          <MachineList />
        </div>
      </GlassCard>
    </Page>
  );
}

/** The twin's few controls, in the card header: labels, replay, and the selected machine's details. */
function TwinTools() {
  const model = useModel();
  const { replay } = useServices();
  const labelMode = useStore(model.labelMode);
  const selection = useStore(model.selection);
  const decor = useDecor();
  return (
    <>
      <button
        type="button"
        className="chip-button"
        aria-pressed={labelMode === "all"}
        onClick={() => {
          model.setLabelMode(labelMode === "all" ? "auto" : "all");
        }}
        title="Show every 3D label (default: only machines and buffers that need attention)"
        data-testid="label-toggle"
      >
        {labelMode === "all" ? "All labels" : "Key labels"}
      </button>
      <button
        type="button"
        className="chip-button"
        aria-pressed={decor}
        onClick={() => {
          setDecor(!decor);
        }}
        title="Factory decoration (pallets, rack, forklift, cable tray, fences, and the grey extra lines, which have no data): turn it off if the 3D view runs slowly."
        data-testid="props-toggle"
      >
        {decor ? "Props on" : "Props off"}
      </button>
      <button
        type="button"
        className="chip-button"
        onClick={() => {
          model.resetView();
        }}
        title="Back to the default view of the line you picked (or of every line), after orbiting or zooming"
        data-testid="reset-view"
      >
        Reset view
      </button>
      <ReplayButton replay={replay} />
      {selection !== null && (
        <Link className="chip-button" to={`/machines/${selection}`} data-testid="twin-open-details">
          {selection} details →
        </Link>
      )}
    </>
  );
}
