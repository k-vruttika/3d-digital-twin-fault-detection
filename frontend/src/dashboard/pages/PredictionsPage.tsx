/** AI Predictions: sub-pills Predictions (table, selected machine, the full "About these predictions") and Alerts. */
import { AlertsPanel } from "../components/AlertsPanel.tsx";
import { PredictionPanel } from "../components/PredictionPanel.tsx";
import { useModel } from "../context.ts";
import { groupAlerts } from "../state/alerts.ts";
import { useStore } from "../state/store.ts";
import { LineSelector } from "../shell/LineSelector.tsx";
import { SubPills } from "../shell/SubPills.tsx";
import { GlassCard } from "../ui/GlassCard.tsx";
import { Page } from "./Page.tsx";

export function PredictionsPage({ tab }: { tab: "predictions" | "alerts" }) {
  const alerts = useStore(useModel().alerts);
  const unacked = groupAlerts(alerts.values()).activeUnacked.length;
  return (
    <Page testId={`page-${tab}`}>
      <LineSelector />
      <SubPills
        id="predictions"
        label="AI Predictions"
        items={[
          { key: "predictions", label: "Predictions", to: "/predictions", active: tab === "predictions", testId: "tab-prediction" },
          {
            key: "alerts",
            label: unacked > 0 ? `Alerts · ${String(unacked)} unacked` : "Alerts",
            to: "/predictions/alerts",
            active: tab === "alerts",
            testId: "tab-alerts",
          },
        ]}
      />
      <div className="grid grid-single">
        {tab === "predictions" ? (
          <GlassCard title="Predictions" info="Per machine, at +10 s and +30 s: calibrated probabilities and conformal sets." className="span-all">
            <PredictionPanel />
          </GlassCard>
        ) : (
          <GlassCard title="Alerts" info="Ordered as in ISA-18.2: active unacknowledged, then active acknowledged, then cleared but not yet acknowledged." className="span-all">
            <AlertsPanel />
          </GlassCard>
        )}
      </div>
    </Page>
  );
}
