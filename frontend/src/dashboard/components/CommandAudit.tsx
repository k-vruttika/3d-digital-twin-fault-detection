/**
 * Command audit (System): every command on the line over the last `auditLookbackS` of event time
 * (GET /commands), newest first, with who issued it and its final status. Refreshes every 15 s.
 */
import { useEffect, useState } from "react";

import type { CommandRecord } from "../../api/types.ts";
import { useModel, useRest } from "../context.ts";
import { formatTime } from "../format.ts";
import { useStore } from "../state/store.ts";

const REFRESH_MS = 15_000;

export function CommandAudit() {
  const model = useModel();
  const rest = useRest();
  const asOf = useStore(model.asOf);
  const auth = useStore(model.auth);
  const [records, setRecords] = useState<CommandRecord[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const anchor = asOf === null ? null : Date.parse(asOf);
  const anchorMinute = anchor === null ? null : Math.floor(anchor / 60_000);

  useEffect(() => {
    let cancelled = false;
    const load = (): void => {
      const latest = model.asOf.get();
      const from = latest === null ? undefined : new Date(Date.parse(latest) - model.cfg.auditLookbackS * 1000).toISOString();
      rest
        .getCommands(from === undefined ? {} : { from })
        .then((r) => {
          if (cancelled) return;
          setRecords(Array.isArray(r.commands) ? [...r.commands].reverse() : []);
          setError(null);
        })
        .catch((e: unknown) => {
          if (!cancelled) setError(String(e));
        });
    };
    load();
    const id = setInterval(load, REFRESH_MS);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [rest, model, anchorMinute, auth.status]);

  if (error !== null && records === null) return <p className="error small">Could not load the command audit: {error}</p>;
  if (records === null) return <p className="empty">Loading…</p>;
  if (records.length === 0) return <p className="empty">No commands in the last {Math.round(model.cfg.auditLookbackS / 60)} minutes.</p>;
  return (
    <table className="audit" data-testid="command-audit">
      <thead>
        <tr>
          <th scope="col">Time</th>
          <th scope="col">Machine</th>
          <th scope="col">Command</th>
          <th scope="col">Issued by</th>
          <th scope="col">Status</th>
        </tr>
      </thead>
      <tbody>
        {records.map((r) => {
          const last = (r.acks ?? []).at(-1);
          return (
            <tr key={r.command.commandId}>
              <td className="mono">{formatTime(r.command.ts)}</td>
              <td className="mono">{r.command.machineId}</td>
              <td>
                {r.command.type}
                {Object.keys(r.command.params ?? {}).length > 0 && <span className="muted"> {JSON.stringify(r.command.params)}</span>}
              </td>
              <td>{r.command.issuedBy}</td>
              <td>
                {last?.status ?? "…"}
                {last?.reason ? <span className="muted"> ({last.reason})</span> : null}
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
