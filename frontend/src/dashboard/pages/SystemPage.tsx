/**
 * System (under More): sub-pills Data & Integration (active source, ingestion counters, data quality,
 * source switching), Drift (model drift notices and per-machine reliability) and Command audit.
 */
import { BuffersCard } from "../components/BuffersCard.tsx";
import { CommandAudit } from "../components/CommandAudit.tsx";
import { SourcesPanel } from "../components/SourcesPanel.tsx";
import { useModel } from "../context.ts";
import { activeDrift, gateView, predictionAt } from "../state/predictions.ts";
import { useStore } from "../state/store.ts";
import { SubPills } from "../shell/SubPills.tsx";
import { GlassCard } from "../ui/GlassCard.tsx";
import { Page } from "./Page.tsx";

function DriftView() {
  const model = useModel();
  const alerts = useStore(model.alerts);
  const line = useStore(model.line);
  const machines = useStore(model.machines);
  const predictions = useStore(model.predictions);
  const inference = useStore(model.inference);
  const mode = useStore(model.modeStore);
  const asOf = useStore(model.asOf);
  const notices = activeDrift(alerts.values());
  const primary = model.primaryHorizonS();
  return (
    <>
      {notices.length === 0 ? (
        <p className="empty" data-testid="drift-none">
          No model drift: every machine's speed and load are within what the models were trained on.
        </p>
      ) : (
        <ul className="alert-rows" data-testid="drift-list">
          {notices.map((n) => (
            <li key={n.machineId} className="alert-row">
              <i className="dot" data-tone="warn" aria-hidden="true" />
              <span>
                <span className="alert-title">Model drift · {n.machineId}</span>
                <span className="mono">{n.message}</span>
              </span>
            </li>
          ))}
        </ul>
      )}
      <h4 className="lab section-lab">Reliability per machine (+{primary} s)</h4>
      <table className="audit">
        <tbody>
          {(line?.topology.order ?? []).map((id) => {
            const p = predictionAt(predictions[id], primary);
            const gate = gateView(inference, mode, id, machines[id]?.state ?? null, p, asOf, model.predictionStaleMs());
            return (
              <tr key={id}>
                <th scope="row" className="mono">
                  {id}
                </th>
                <td>
                  {gate.status === "predict" && p !== null ? (
                    p.reliability === "DEGRADED" ? (
                      <span className="badge-degraded">DEGRADED</span>
                    ) : (
                      "OK"
                    )
                  ) : (
                    <span className="muted">{gate.text}</span>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="note">Drift is measured on speed and load only, never on vibration or temperature, which a developing fault changes.</p>
    </>
  );
}

export function SystemPage({ tab }: { tab: "data" | "drift" | "audit" }) {
  return (
    <Page testId={`page-system-${tab}`}>
      <SubPills
        id="system"
        label="System"
        items={[
          { key: "data", label: "Data & Integration", to: "/system", active: tab === "data", testId: "tab-sources" },
          { key: "drift", label: "Drift", to: "/system/drift", active: tab === "drift", testId: "tab-drift" },
          { key: "audit", label: "Command audit", to: "/system/audit", active: tab === "audit", testId: "tab-audit" },
        ]}
      />
      <div className="grid grid-single">
        {tab === "data" && (
          <GlassCard title="Data & Integration" info="The active data source, ingestion counters and data quality." className="span-all">
            <SourcesPanel />
          </GlassCard>
        )}
        {tab === "data" && <BuffersCard />}
        {tab === "drift" && (
          <GlassCard title="Drift" info="Operating conditions (speed, load) compared with the training data." className="span-all">
            <DriftView />
          </GlassCard>
        )}
        {tab === "audit" && (
          <GlassCard title="Command audit" info="Every command sent on the line, newest first." className="span-all">
            <CommandAudit />
          </GlassCard>
        )}
      </div>
    </Page>
  );
}
