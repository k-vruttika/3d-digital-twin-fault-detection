/**
 * Simulation Lab: sub-pills What-if and Fault injection. Both act on the simulator behind the active
 * source and say so ("SIMULATION ONLY", "a simulation, not a promise"). Fault injection needs the
 * source's `scenario` capability; without it the page says why.
 */
import { ScenarioPanel } from "../components/ScenarioPanel.tsx";
import { WhatIfPanel } from "../components/WhatIfPanel.tsx";
import { useModel } from "../context.ts";
import { useStore } from "../state/store.ts";
import { LineSelector } from "../shell/LineSelector.tsx";
import { SubPills } from "../shell/SubPills.tsx";
import { GlassCard } from "../ui/GlassCard.tsx";
import { Page } from "./Page.tsx";

export function LabPage({ tab }: { tab: "whatif" | "faults" }) {
  const sources = useStore(useModel().sources);
  const scenario = (sources?.capabilities ?? []).includes("scenario");
  return (
    <Page testId={`page-lab-${tab}`}>
      {tab === "faults" && <LineSelector />}
      <SubPills
        id="lab"
        label="Simulation Lab"
        items={[
          { key: "whatif", label: "What-if", to: "/lab", active: tab === "whatif", testId: "tab-whatif" },
          { key: "faults", label: "Fault injection", to: "/lab/fault-injection", active: tab === "faults", testId: "tab-scenario" },
        ]}
      />
      <div className="grid grid-single">
        {tab === "whatif" ? (
          <GlassCard title="What-if" subtitle="simulation only" info="Forks the simulation, changes one setting and compares the projected outcome with the current one." className="span-all">
            <WhatIfPanel />
          </GlassCard>
        ) : (
          <GlassCard title="Fault injection" subtitle="simulation only" info="Injects a fault into the simulator behind the active source, to show how the twin and the predictions react." className="span-all">
            {scenario ? (
              <ScenarioPanel />
            ) : (
              <>
                <div className="sim-only" role="note">
                  SIMULATION ONLY: injects a fault into the simulator behind the active source
                </div>
                <p className="empty" data-testid="scenario-unavailable">
                  Not available: the active source ({sources?.active ?? "unknown"}) has no simulator behind it. Run the mock source to inject faults.
                </p>
              </>
            )}
          </GlassCard>
        )}
      </div>
    </Page>
  );
}
