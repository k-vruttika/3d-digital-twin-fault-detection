/**
 * AI prediction card (Overview), for the focus machine at the primary horizon: the most likely class
 * and its calibrated probability, the conformal set in words ("Most likely WARNING · cannot rule out
 * FAULT"), time to fault with its interval, what the explanation points at, reliability (DEGRADED
 * badge) and the unusual-behaviour flag. When no prediction can be shown, the gate says why.
 */
import { Clock } from "lucide-react";

import { useModel } from "../../context.ts";
import { confidenceText, gateView, inferenceOffText, predictionAt, topClass, ttfText } from "../../state/predictions.ts";
import { useStore } from "../../state/store.ts";
import { GlassCard } from "../../ui/GlassCard.tsx";
import { Tag } from "../../ui/Tag.tsx";
import { humanize } from "./overviewModel.ts";

export function PredictionCard({ focus }: { focus: string }) {
  const model = useModel();
  const predictions = useStore(model.predictions);
  const machines = useStore(model.machines);
  const inference = useStore(model.inference);
  const mode = useStore(model.modeStore);
  const asOf = useStore(model.asOf);
  const info = inference?.inference ?? null;
  const primary = model.primaryHorizonS();
  const p = predictionAt(predictions[focus], primary);
  const gate = gateView(inference, mode, focus, machines[focus]?.state ?? null, p, asOf, model.predictionStaleMs());
  const show = gate.status === "predict" && p !== null;
  const reliability = show ? p.reliability : null;
  const subtitle = `+${String(primary)} s horizon${reliability === null ? "" : ` · reliability ${reliability}`}`;

  return (
    <GlassCard title="AI prediction" subtitle={subtitle} action={{ to: "/predictions", label: "All predictions", icon: <Clock size={16} /> }} testId="overview-prediction">
      {info !== null && !info.enabled ? (
        <p className="empty" data-testid="overview-prediction-off">
          {inferenceOffText(info.reason ?? null)}
        </p>
      ) : !show ? (
        <p className="empty" data-testid="overview-prediction-gate">
          {gate.text ?? "No prediction yet."}
        </p>
      ) : (
        <>
          <div className="pred-head">
            <span className="pred-class" data-tone={topClass(p).cls}>
              {topClass(p).cls}
            </span>
            <span className="mono pred-prob">{topClass(p).prob.toFixed(2)}</span>
            {p.reliability === "DEGRADED" && (
              <span className="badge-degraded" data-testid="overview-prediction-degraded">
                DEGRADED
              </span>
            )}
          </div>
          <p className="pred-set" data-testid="overview-prediction-set">
            {confidenceText(p)}
          </p>
          <dl className="pred-facts">
            <div>
              <dt>Time to fault</dt>
              <dd>{ttfText(p, info?.supervised?.ttfCapS ?? null)}</dd>
            </div>
            <div>
              <dt>Explained by</dt>
              <dd>
                {(p.attributions ?? []).length === 0
                  ? "– (only while WARNING or FAULT is predicted)"
                  : (p.attributions ?? [])
                      .slice(0, 2)
                      .map((a) => `${humanize(a.sensor)} → ${humanize(a.part)}`)
                      .join(", ")}
              </dd>
            </div>
          </dl>
          {p.anomalyFlag === true && (
            <Tag tone="unusual" testId="overview-prediction-unusual">
              Unusual behaviour · cause unknown
            </Tag>
          )}
        </>
      )}
    </GlassCard>
  );
}
