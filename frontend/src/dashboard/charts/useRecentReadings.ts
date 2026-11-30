/**
 * The last `windowS` seconds of event time for one machine: prefilled from `/history` (raw), then
 * fed from the stream. Readings arrive outside React (model.onReading) and are flushed into state
 * at most once per animation frame. Used by the live charts and the Overview vibration card. The
 * prefill waits for the first data (an early mount would have nothing to anchor it on).
 */
import { useEffect, useRef, useState } from "react";

import type { Reading } from "../../api/types.ts";
import { useModel, useRest } from "../context.ts";
import { useStore } from "../state/store.ts";
import { trimWindow } from "./series.ts";

const EPS_MS = 1;

function merge(older: readonly Reading[], newer: readonly Reading[], windowS: number): Reading[] {
  const first = newer[0];
  const keep = first === undefined ? older : older.filter((r) => Date.parse(r.ts) < Date.parse(first.ts));
  return trimWindow([...keep, ...newer], windowS);
}

export function useRecentReadings(id: string, windowS: number): Reading[] {
  const model = useModel();
  const rest = useRest();
  const [readings, setReadings] = useState<Reading[]>([]);
  // The prefill is anchored on the newest data shown; a view that mounts before any data has
  // arrived (Overview, before the key is applied) prefills once the first data is there.
  const started = useStore(model.asOf) !== null;
  const pending = useRef<Reading[]>([]);
  const frame = useRef<number | null>(null);

  useEffect(() => {
    let cancelled = false;
    const flush = (): void => {
      frame.current = null;
      const batch = pending.current;
      pending.current = [];
      if (batch.length > 0) setReadings((prev) => trimWindow([...prev, ...batch], windowS));
    };
    const off = model.onReading((r) => {
      if (r.machineId !== id || model.mode !== "live") return;
      pending.current.push(r);
      if (frame.current === null) {
        frame.current =
          typeof requestAnimationFrame === "function" ? requestAnimationFrame(flush) : (setTimeout(flush, 16) as unknown as number);
      }
    });
    // Prefill with the last window before the newest reading we know of (event time).
    const latest = model.machines.get()[id]?.reading?.ts ?? model.asOf.get();
    if (latest !== null) {
      const to = Date.parse(latest) + EPS_MS;
      const from = to - windowS * 1000;
      rest
        .getHistory({ from: new Date(from).toISOString(), to: new Date(to).toISOString(), resolution: "raw", machines: [id] })
        .then((h) => {
          if (!cancelled) setReadings((live) => merge(h.readings ?? [], live, windowS));
        })
        .catch(() => {
          // no history (e.g. store disabled): the series fills from the stream
        });
    }
    return () => {
      cancelled = true;
      off();
      if (frame.current !== null && typeof cancelAnimationFrame === "function") cancelAnimationFrame(frame.current);
      frame.current = null;
    };
  }, [id, model, rest, windowS, started]);

  return readings;
}
