/**
 * Bottom timeline strip (Overview and Replay): a calendar button choosing the time window, markers
 * for real events in it (alert raises from the model; fault injections from the scenario log when
 * the source has the capability), consecutive events of one kind merged under a numbered badge, and
 * the REPLAY ↔ LIVE bar: the replay position (animated), REPLAY opens Replay, LIVE returns to live.
 */
import type { LucideIcon } from "lucide-react";
import { Activity, Calendar, Clock, Gauge, TriangleAlert, Waypoints } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";

import { useModel, useRest, useServices } from "../context.ts";
import { formatTime } from "../format.ts";
import { alertRaiseEvents, timelineGroups, timelineText, type TimelineEvent, type TimelineKind } from "../pages/overview/overviewModel.ts";
import { useStore } from "../state/store.ts";
import { EASE_OUT } from "../ui/motion.ts";

const WINDOWS: { label: string; s: number | null }[] = [
  { label: "15 min", s: 15 * 60 },
  { label: "1 h", s: 3600 },
  { label: "6 h", s: 6 * 3600 },
  { label: "24 h", s: 24 * 3600 },
  { label: "All", s: null },
];
const MAX_MARKERS = 4;
const SCENARIO_POLL_MS = 15_000;

const ICON: Partial<Record<TimelineKind, LucideIcon>> = {
  "fault injected": TriangleAlert,
  fault: TriangleAlert,
  warning: Gauge,
  unusual: Clock,
  predicted: Activity,
  drift: Waypoints,
};

function useScenarioEvents(): TimelineEvent[] {
  const model = useModel();
  const rest = useRest();
  const sources = useStore(model.sources);
  const capable = (sources?.capabilities ?? []).includes("scenario");
  const [events, setEvents] = useState<TimelineEvent[]>([]);
  useEffect(() => {
    if (!capable) return;
    let cancelled = false;
    const load = (): void => {
      rest
        .getScenarios({})
        .then((r) => {
          if (cancelled) return;
          setEvents(
            (Array.isArray(r.requests) ? r.requests : [])
              .filter((x) => x.request.action === "INJECT_FAULT")
              .map((x) => ({ ts: Date.parse(x.request.ts), kind: "fault injected" as const, label: "fault injected", machineId: x.request.machineId ?? null }))
              .filter((e) => Number.isFinite(e.ts)),
          );
        })
        .catch(() => undefined);
    };
    load();
    const id = setInterval(load, SCENARIO_POLL_MS);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [rest, capable]);
  return capable ? events : [];
}

export function Timeline() {
  const model = useModel();
  const { replay } = useServices();
  const navigate = useNavigate();
  const alerts = useStore(model.alerts);
  const alertEvents = useStore(model.alertEvents);
  const asOf = useStore(model.asOf);
  const rs = useStore(replay.state);
  const scenario = useScenarioEvents();
  const [windowS, setWindowS] = useState<number | null>(null);
  const [menu, setMenu] = useState(false);
  const menuRef = useRef<HTMLDivElement | null>(null);

  const to = asOf === null ? null : Date.parse(asOf);
  const from = windowS === null || to === null ? null : to - windowS * 1000;
  const groups = useMemo(
    () => timelineGroups([...alertRaiseEvents(alerts.values(), alertEvents), ...scenario], from, null, MAX_MARKERS),
    [alerts, alertEvents, scenario, from],
  );
  const start = from ?? groups[0]?.ts ?? to;
  const progress =
    rs.active && rs.start !== null && rs.end !== null && rs.t !== null && rs.end > rs.start ? (rs.t - rs.start) / (rs.end - rs.start) : 1;

  useEffect(() => {
    if (!menu) return;
    const onDown = (e: PointerEvent): void => {
      if (menuRef.current !== null && !menuRef.current.contains(e.target as Node)) setMenu(false);
    };
    document.addEventListener("pointerdown", onDown);
    return () => {
      document.removeEventListener("pointerdown", onDown);
    };
  }, [menu]);

  return (
    <div className="timeline" role="region" aria-label="Timeline" data-testid="timeline">
      <div className="tl-menu-anchor" ref={menuRef}>
        <button
          type="button"
          className="tl-cal"
          aria-haspopup="menu"
          aria-expanded={menu}
          aria-label={`Time window: ${WINDOWS.find((w) => w.s === windowS)?.label ?? "All"}`}
          onClick={() => {
            setMenu((m) => !m);
          }}
          data-testid="timeline-window"
        >
          <Calendar size={18} aria-hidden="true" />
        </button>
        <AnimatePresence>
          {menu && (
            <motion.div
              className="menu menu-up"
              role="menu"
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0, transition: { duration: 0.18, ease: EASE_OUT } }}
              exit={{ opacity: 0, transition: { duration: 0.12 } }}
            >
              {WINDOWS.map((w) => (
                <button
                  key={w.label}
                  type="button"
                  role="menuitemradio"
                  aria-checked={w.s === windowS}
                  className="menu-item"
                  onClick={() => {
                    setWindowS(w.s);
                    setMenu(false);
                  }}
                >
                  {w.label}
                </button>
              ))}
            </motion.div>
          )}
        </AnimatePresence>
      </div>
      <span className="tl-t">{start === null ? "–" : formatTime(start).slice(0, 5)}</span>
      <ol className="tl-events">
        {groups.length === 0 && <li className="tl-t">no events in this window</li>}
        {groups.map((g, i) => {
          const Icon = ICON[g.kind] ?? Activity;
          return (
            <li key={`${String(g.ts)}-${g.kind}`} className="tl-event" data-kind={g.kind} data-testid="timeline-event">
              {i > 0 && (
                <span className="tl-sep" aria-hidden="true">
                  · · ·
                </span>
              )}
              <span className="tl-i" aria-hidden="true">
                <Icon size={14} />
                {g.count > 1 && <b>{g.count}</b>}
              </span>
              <span className="tl-t">
                {timelineText(g)}
                {g.count > 1 && <span className="sr-only"> ({g.count} events)</span>}
              </span>
            </li>
          );
        })}
      </ol>
      <div className="tl-dark">
        <button
          type="button"
          className="tl-mode"
          aria-pressed={rs.active}
          onClick={() => {
            void navigate("/replay");
            if (!rs.active) void replay.enter();
          }}
          data-testid="timeline-replay"
        >
          REPLAY
        </button>
        <span className="tl-bar" aria-hidden="true">
          <span className="tl-progress" style={{ transform: `scaleX(${String(Math.max(0, Math.min(1, progress)))})` }} />
        </span>
        <button
          type="button"
          className="tl-mode"
          aria-pressed={!rs.active}
          onClick={() => {
            if (rs.active) replay.exit();
          }}
          data-testid="timeline-live"
        >
          LIVE <i className={rs.active ? "live-dot" : "live-dot on"} aria-hidden="true" />
        </button>
      </div>
    </div>
  );
}
