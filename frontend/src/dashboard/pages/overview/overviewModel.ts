/** Pure helpers behind the Overview page (unit tested). */
import type { Alert, MachineState } from "../../../api/types.ts";
import { formatTime } from "../../format.ts";
import { GROUP_ORDER, groupAlerts } from "../../state/alerts.ts";
import type { StatusTone } from "../../ui/Tag.tsx";

const SEVERITY: Record<Alert["severity"], number> = { CRITICAL: 3, WARNING: 2, INFO: 1 };
const STATE_WEIGHT: Partial<Record<MachineState, number>> = { FAULT: 3, WARNING: 2, BLOCKED: 1, STARVED: 1 };

/**
 * The machine Overview focuses on when no machine is selected: the one with the most urgent
 * alert (active unacknowledged first, then by severity), else the worst state, else the first.
 */
export function focusMachine(order: readonly string[], states: Record<string, MachineState | null>, alerts: Iterable<Alert>): string | null {
  const groups = groupAlerts(alerts);
  for (const g of GROUP_ORDER) {
    const top = [...groups[g]].filter((a) => order.includes(a.machineId)).sort((x, y) => SEVERITY[y.severity] - SEVERITY[x.severity])[0];
    if (top !== undefined && g !== "clearedUnacked") return top.machineId;
  }
  let best: string | null = order[0] ?? null;
  let weight = 0;
  for (const id of order) {
    const w = STATE_WEIGHT[states[id] ?? "RUNNING"] ?? 0;
    if (w > weight) {
      weight = w;
      best = id;
    }
  }
  return best;
}

const STATE_ORDER: (MachineState | "no data")[] = ["RUNNING", "WARNING", "FAULT", "BLOCKED", "STARVED", "IDLE", "MAINTENANCE", "STALE", "OFFLINE", "no data"];

/** "2 running · 1 blocked": the line's machines by state, most common first, at most three groups. */
export function lineStatusText(order: readonly string[], states: Record<string, MachineState | null>): string {
  const counts = new Map<string, number>();
  for (const id of order) {
    const s = states[id] ?? "no data";
    counts.set(s, (counts.get(s) ?? 0) + 1);
  }
  if (counts.size === 0) return "no machines";
  return [...counts.entries()]
    .sort((a, b) => b[1] - a[1] || STATE_ORDER.indexOf(a[0] as MachineState) - STATE_ORDER.indexOf(b[0] as MachineState))
    .slice(0, 3)
    .map(([s, n]) => `${String(n)} ${s.toLowerCase()}`)
    .join(" · ");
}

const SENSOR_WORD: Record<string, string> = { vib: "vibration", temp: "temperature", speed: "speed", load: "load", current: "current" };

/** "vib" -> "vibration", "spindle_bearing" -> "spindle bearing". */
export function humanize(name: string): string {
  return SENSOR_WORD[name] ?? name.replace(/_/g, " ");
}

/** "linetwin-gru v1 (gru seed 0) + linetwin-autoencoder v1 (...)" -> "GRU v1". */
export function shortModel(version: string | null | undefined): string | null {
  if (version === null || version === undefined) return null;
  const m = /linetwin-([a-z0-9]+)\s+(v\d+)/i.exec(version);
  return m === null ? (version.split(" (")[0] ?? version).toUpperCase() : `${(m[1] ?? "").toUpperCase()} ${m[2] ?? ""}`;
}

// ---------------------------------------------------------------- timeline events

export type TimelineKind = "fault injected" | "fault" | "warning" | "unusual" | "predicted" | "drift" | "stoppage" | "offline" | "data quality" | "other";

export interface TimelineEvent {
  ts: number;
  kind: TimelineKind;
  label: string;
  machineId: string | null;
}

export interface TimelineGroup {
  ts: number;
  kind: TimelineKind;
  label: string;
  /** events merged into this marker (consecutive events of the same kind): the numbered badge */
  count: number;
}

const ALERT_KIND: Record<string, TimelineKind> = {
  machine_fault: "fault",
  machine_warning: "warning",
  unusual_behaviour: "unusual",
  predicted_warning: "predicted",
  predicted_fault: "predicted",
  model_drift: "drift",
  line_stoppage: "stoppage",
  machine_offline: "offline",
  data_quality: "data quality",
};

/** One event per alert raise (rev 0, active) from the alert events and current alerts. */
export function alertRaiseEvents(alerts: Iterable<Alert>, events: ReadonlyMap<string, readonly Alert[]>): TimelineEvent[] {
  const raises = new Map<string, Alert>();
  for (const list of events.values()) for (const e of list) if (e.rev === 0 && e.active) raises.set(e.alertId, e);
  for (const a of alerts) if (a.rev === 0 && a.active && !raises.has(a.alertId)) raises.set(a.alertId, a);
  const out: TimelineEvent[] = [];
  for (const a of raises.values()) {
    const ts = Date.parse(a.ts);
    if (!Number.isFinite(ts)) continue;
    const kind = ALERT_KIND[a.kind] ?? "other";
    out.push({ ts, kind, label: kind === "other" ? a.kind.replace(/_/g, " ") : kind, machineId: a.machineId });
  }
  return out;
}

/**
 * Timeline markers: events inside [from, to], oldest first, consecutive events of the same kind
 * merged (the badge counts them), at most `max` markers (the newest).
 */
export function timelineGroups(events: readonly TimelineEvent[], from: number | null, to: number | null, max: number): TimelineGroup[] {
  const inRange = events.filter((e) => (from === null || e.ts >= from) && (to === null || e.ts <= to)).sort((a, b) => a.ts - b.ts);
  const groups: TimelineGroup[] = [];
  for (const e of inRange) {
    const last = groups.at(-1);
    if (last !== undefined && last.kind === e.kind) {
      last.count += 1;
      continue;
    }
    groups.push({ ts: e.ts, kind: e.kind, label: e.label, count: 1 });
  }
  return groups.slice(-max);
}

export function timelineText(g: TimelineGroup): string {
  return `${formatTime(g.ts)} ${g.label}`;
}

// ---------------------------------------------------------------- alert rows

/** Title of an alert row ("Predicted WARNING · CNC-01", "Unusual behaviour · cause unknown"). */
export function alertTitle(a: Alert): string {
  switch (a.kind) {
    case "unusual_behaviour":
      return "Unusual behaviour · cause unknown";
    case "predicted_warning":
      return `Predicted WARNING · ${a.machineId}`;
    case "predicted_fault":
      return `Predicted FAULT · ${a.machineId}`;
    case "model_drift":
      return `Model drift · ${a.machineId}`;
    default:
      return a.message;
  }
}

export function alertTone(a: Alert): StatusTone {
  if (a.kind === "unusual_behaviour") return "unusual";
  if (a.kind === "predicted_fault") return "fault";
  if (a.kind === "predicted_warning" || a.kind === "model_drift") return "warn";
  return a.severity === "CRITICAL" ? "fault" : a.severity === "WARNING" ? "warn" : "idle";
}
