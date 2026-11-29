/** Overview first row: the focus machine card, the line status and the focus machine's vitals. */
import { BriefcaseBusiness } from "lucide-react";
import { motion } from "motion/react";
import { Link } from "react-router-dom";

import type { LineResponse, Reading, SensorField } from "../../../api/types.ts";
import { DEFAULT_CONFIG } from "../../../engine/config.ts";
import { useModel } from "../../context.ts";
import { displayUnit } from "../../format.ts";
import { useStore } from "../../state/store.ts";
import { AnimatedNumber } from "../../ui/AnimatedNumber.tsx";
import { CARD } from "../../ui/motion.ts";
import { humanize, lineStatusText } from "./overviewModel.ts";

const VITALS: { sensor: SensorField; label: string }[] = [
  { sensor: "vib", label: "Vibration" },
  { sensor: "temp", label: "Temperature" },
  { sensor: "current", label: "Current" },
  { sensor: "load", label: "Load" },
];

function value(reading: Reading | null | undefined, sensor: SensorField): number | null {
  const v = reading === null || reading === undefined ? null : (reading as unknown as Record<string, number | null | undefined>)[sensor];
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

const decimalsOf = (sensor: string): number => (DEFAULT_CONFIG.sensorDecimals as Record<string, number | undefined>)[sensor] ?? 1;

export function TopRow({ focus, line }: { focus: string; line: LineResponse }) {
  const model = useModel();
  const machines = useStore(model.machines);
  const cfg = line.machines.find((m) => m.id === focus);
  const reading = machines[focus]?.reading ?? null;
  const speed = value(reading, "speed");
  const part = cfg?.parts[0] === undefined ? (cfg?.name ?? "") : humanize(cfg.parts[0]);
  const states = Object.fromEntries(line.topology.order.map((id) => [id, machines[id]?.state ?? null]));
  return (
    <div className="row1">
      <motion.div variants={CARD}>
        <Link to={`/machines/${focus}`} className="idcard" data-testid="focus-card" aria-label={`Focus machine ${focus}, open its details`}>
          <span className="machine-ico" aria-hidden="true">
            <BriefcaseBusiness size={30} strokeWidth={1.4} />
          </span>
          <span>
            <span className="lab">Focus machine</span>
            <span className="focus-id">{focus}</span>
            <span className="mono">
              {part}
              {speed !== null && ` · ${Math.round(speed).toLocaleString("en-US")} rpm`}
            </span>
          </span>
        </Link>
      </motion.div>
      <motion.div className="vitals" variants={CARD}>
        <div className="v">
          <span className="lab">Line status</span>
          <span className="num big" data-testid="line-status">
            {lineStatusText(line.topology.order, states)}
          </span>
        </div>
        {VITALS.filter((v) => cfg === undefined || cfg.sensors.includes(v.sensor)).map(({ sensor, label }) => {
          const spec = line.sensors[sensor];
          return (
            <div className="v" key={sensor}>
              <span className="lab">{label}</span>
              <span className="num">
                <AnimatedNumber value={value(reading, sensor)} decimals={decimalsOf(sensor)} testId={`vital-${sensor}`} />
                <em>{spec === undefined ? "" : displayUnit(spec.unit)}</em>
              </span>
            </div>
          );
        })}
      </motion.div>
    </div>
  );
}
