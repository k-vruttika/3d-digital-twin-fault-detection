/**
 * "About these predictions" (Overview): the honest short version, with the model and the data it
 * came from. The full notes (calibration, Mondrian sets, drift, unusual behaviour) are on the AI
 * Predictions page.
 */
import { Link } from "react-router-dom";

import { useModel } from "../../context.ts";
import { useStore } from "../../state/store.ts";
import { GlassCard } from "../../ui/GlassCard.tsx";
import { shortModel } from "./overviewModel.ts";

export function AboutCard() {
  const model = useModel();
  const info = useStore(model.inference)?.inference ?? null;
  const name = shortModel(info?.modelVersion ?? info?.model ?? null);
  return (
    <GlassCard title="About these predictions" testId="about-card">
      <p className="note">
        Models are trained on simulator data. Confidence is calibrated on clean simulated runs; early warning on real machines was not
        demonstrated (Phase 10).
      </p>
      <div className="chips">
        {name !== null && <span className="sp sp-static">{name}</span>}
        <span className="sp sp-static">simulation data</span>
      </div>
      <Link className="text-link" to="/predictions">
        All notes on these predictions →
      </Link>
    </GlassCard>
  );
}
