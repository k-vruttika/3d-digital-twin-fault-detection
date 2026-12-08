/**
 * Buffers between the machines (System → Data & Integration): each buffer's status, inferred from
 * the states of its two neighbours. The line reports no buffer counts, so none are shown.
 */
import { bufferStatus } from "../../engine/visuals.ts";
import { useModel } from "../context.ts";
import { useStore } from "../state/store.ts";
import { GlassCard } from "../ui/GlassCard.tsx";

export function BuffersCard() {
  const model = useModel();
  const line = useStore(model.line);
  const machines = useStore(model.machines);
  if (line === null) return null;
  return (
    <GlassCard title="Buffers" subtitle="inferred from neighbour states · no counts are reported" className="span-all" testId="buffers-card">
      <ul className="buffer-rows">
        {line.buffers.map((b) => {
          const s = bufferStatus(b.from, machines[b.from]?.state ?? null, b.to, machines[b.to]?.state ?? null);
          return (
            <li key={b.id} className="alert-row" data-testid={`buffer-${b.id}`}>
              <i className="dot" data-tone={s.status === "FLOWING" ? "ok" : s.status === "UNKNOWN" ? "idle" : "warn"} aria-hidden="true" />
              <span>
                <span className="alert-title">
                  {b.from} → {b.to} · {s.status}
                </span>
                <span className="mono">
                  {b.id} · capacity {b.capacity} · {s.why}
                </span>
              </span>
            </li>
          );
        })}
      </ul>
    </GlassCard>
  );
}
