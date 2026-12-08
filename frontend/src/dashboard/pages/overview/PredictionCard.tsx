/**
 * AI prediction card (Overview), for the focus machine at the primary horizon: the most likely class
 * and its calibrated probability, the conformal set in words ("Most likely WARNING · cannot rule out
 * FAULT"), time to fault with its interval, what the explanation points at, reliability (DEGRADED
 * badge) and the unusual-behaviour flag. When no prediction can be shown, the gate says why.
 */
import { Clock } from "lucide-react";
import { Link } from "react-router-dom";

import { useModel } from "../../context.ts";
import { confidenceText, gateView, inferenceOffText, predictionAt, topClass, ttfText } from "../../state/predictions.ts";
import { trainedOnText } from "../../state/lines.ts";
import { useStore } from "../../state/store.ts";
import { GlassCard } from "../../ui/GlassCard.tsx";
import { Tag } from "../../ui/Tag.tsx";
import { humanize, shortModel } from "./overviewModel.ts";

export function PredictionCard({ focus }: { focus: string }) {
  const model = useModel();
  const predictions = useStore(model.predictions);
  const machines = useStore(model.machines);
  const inference = useStore(model.inference);
  const mode = useStore(model.modeStore);
  const asOf = useStore(model.asOf);
  const line = useStore(model.line);
  const info = inference?.inference ?? null;
  const primary = model.primaryHorizonS();
  const p = predictionAt(predictions[focus], primary);
  const gate = gateView(inference, mode, focus, machines[focus]?.state ?? null, p, asOf, model.predictionStaleMs());
  const show = gate.status === "predict" && p !== null;
  // a plant of several lines: which line the model learnt from, in plain words (ADR 0033)
  const trained = trainedOnText(line, p?.trainedOnLine ?? info?.trainedOnLine);
  const reliability = show ? p.reliability : null;
  // the horizon and the reliability stay visible (reliability is one of the honesty items)
  const subtitle = `+${String(primary)} s ahead${reliability === null ? "" : ` · reliability ${reliability}`}`;

  return (
    <GlassCard
      title="AI prediction"
      subtitle={subtitle}
      info="The most likely state of the focus machine at the horizon, with its calibrated probability; the conformal set says which other states cannot be ruled out."
      action={{ to: "/predictions", label: "All predictions", icon: <Clock size={16} /> }}
      testId="overview-prediction"
    >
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
          {trained !== null && (
            <p className="pred-trained" data-testid="overview-prediction-trained">
              {trained}
            </p>
          )}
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
      <AboutLine />
    </GlassCard>
  );
}

/**
 * The short, always-visible "About these predictions" (never behind a tooltip): what the model was
 * trained on and that early warning on real machines was not shown. The full notes are on AI Predictions.
 */
function AboutLine() {
  const model = useModel();
  const info = useStore(model.inference)?.inference ?? null;
  const name = shortModel(info?.modelVersion ?? info?.model ?? null);
  return (
    <p className="about-line" data-testid="about-line">
      <strong>About these predictions:</strong> {name === null ? "trained" : `${name}, trained`} on simulator data only; early
      warning on real machines was not shown.{" "}
      <Link className="text-link" to="/predictions">
        All notes →
      </Link>
    </p>
  );
}
