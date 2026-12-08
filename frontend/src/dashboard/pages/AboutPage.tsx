/** About (under More): what LineTwin is, the honest notes on the predictions, and the model card from the backend. */
import { AboutPredictions } from "../components/PredictionPanel.tsx";
import { useModel } from "../context.ts";
import { useStore } from "../state/store.ts";
import { GlassCard } from "../ui/GlassCard.tsx";
import { Page } from "./Page.tsx";

export function AboutPage() {
  const info = useStore(useModel().inference)?.inference ?? null;
  return (
    <Page testId="page-about">
      <div className="grid grid-two">
        <GlassCard title="LineTwin" info="A 3D digital twin of production line 1, driven by live machine data.">
          <p className="note">
            A desktop 3D digital twin of a small production line: conveyor → CNC → inspection station → output conveyor, with buffers between
            them. A physics-based simulator produces the machine data. The twin ingests it from interchangeable sources (JSON/CSV file replay,
            a mock REST/WebSocket server, MQTT, OPC UA), validates and stores it as events, and shows every machine's state in 3D and on this
            dashboard. Operators can send commands back to the machines and run what-if projections.
          </p>
          <p className="note">
            The project asks how reliable early fault warnings are under noise, missing data, changed operating conditions and unseen fault
            types, and whether the reported confidence still holds. The results are on the Research page.
          </p>
        </GlassCard>
        <GlassCard title="Model" subtitle={info?.modelVersion ?? info?.model ?? "inference state not known yet"}>
          {info === null ? (
            <p className="empty">The backend has not reported its inference state yet.</p>
          ) : !info.enabled ? (
            <p className="empty">Live inference is off. {info.reason ?? ""}</p>
          ) : (
            <p className="note">Live inference is {info.state}. The model card, from the backend, is part of the notes below.</p>
          )}
          <AboutPredictions />
        </GlassCard>
      </div>
    </Page>
  );
}
