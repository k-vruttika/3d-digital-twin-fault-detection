/**
 * Alerts card (Overview): the most urgent alerts (ISA-18.2: active unacknowledged first, then active
 * acknowledged, then cleared unacknowledged; severity and recency within a group). New alerts slide
 * in; the dot of an active, unacknowledged warning or fault pulses. The full list is on AI
 * Predictions → Alerts.
 */
import { BellRing } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { Link } from "react-router-dom";

import { useModel } from "../../context.ts";
import { formatTime } from "../../format.ts";
import { alertTimes, GROUP_ORDER, groupAlerts } from "../../state/alerts.ts";
import { useStore } from "../../state/store.ts";
import { GlassCard } from "../../ui/GlassCard.tsx";
import { ITEM_IN } from "../../ui/motion.ts";
import { alertTitle, alertTone } from "./overviewModel.ts";

const SHOWN = 3;

export function AlertsCard() {
  const model = useModel();
  const alerts = useStore(model.alerts);
  const events = useStore(model.alertEvents);
  const groups = groupAlerts(alerts.values());
  const ordered = GROUP_ORDER.flatMap((g) => groups[g]);
  const active = groups.activeUnacked.length + groups.activeAcked.length;
  return (
    <GlassCard
      title="Alerts"
      subtitle={`${String(active)} active`}
      info="Ordered as in ISA-18.2: active unacknowledged first, then active acknowledged, then cleared but not yet acknowledged."
      action={{ to: "/predictions/alerts", label: "All alerts", icon: <BellRing size={16} /> }}
      testId="alerts-card"
    >
      {ordered.length === 0 ? (
        <p className="empty">No active alerts.</p>
      ) : (
        <ul className="alert-rows">
          <AnimatePresence initial={false}>
            {ordered.slice(0, SHOWN).map((a) => {
              const t = alertTimes(a, events.get(a.alertId) ?? []);
              const tone = alertTone(a);
              const pulse = a.active && !a.acknowledged && (tone === "warn" || tone === "fault");
              return (
                <motion.li key={a.alertId} layout {...ITEM_IN}>
                  <Link to="/predictions/alerts" className="alert-row" data-testid={`alerts-card-${a.alertId}`}>
                    <i className={pulse ? "dot pulse" : "dot"} data-tone={tone} aria-hidden="true" />
                    <span>
                      <span className="alert-title">{alertTitle(a)}</span>
                      <span className="mono">
                        raised {formatTime(t.raisedAt ?? a.ts)} · {a.acknowledged ? "acked" : "unacked"}
                        {!a.active && t.clearedAt !== null ? ` · cleared ${formatTime(t.clearedAt)}` : ""}
                        {a.kind === "unusual_behaviour" ? ` · ${a.machineId}` : ""}
                      </span>
                    </span>
                  </Link>
                </motion.li>
              );
            })}
          </AnimatePresence>
          {ordered.length > SHOWN && (
            <li className="mono more-line">
              <Link to="/predictions/alerts">+{ordered.length - SHOWN} more</Link>
            </li>
          )}
        </ul>
      )}
    </GlassCard>
  );
}
