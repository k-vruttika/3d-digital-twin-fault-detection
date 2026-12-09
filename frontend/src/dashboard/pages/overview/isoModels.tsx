/**
 * Isometric machine models for the Overview twin preview (SVG, live data, no engine).
 *
 * Every machine is drawn in its own footprint (twinLayout.placeMachines) with one projection:
 * u and v run along the footprint diamond's edges (-1..1), z is height in px. Boxes show their top,
 * front-left and front-right faces and are drawn back to front. Motion (belt tread, boxes on the
 * belt, the inspection scan) runs only while the machine is RUNNING; CSS stops it for reduced motion.
 */
import { memo, type CSSProperties, type ReactNode } from "react";

import type { MachineKind } from "../../../api/types.ts";
import type { StatusTone } from "../../ui/Tag.tsx";
import type { Placed } from "./twinLayout.ts";

type Pt = [number, number];
type Tone = "body" | "dark" | "belt" | "item" | "glass" | "panel";

/** The machine's projection: footprint coordinates (u, v in -1..1) and height z (px) to screen. */
function projector(m: Placed): (u: number, v: number, z: number) => Pt {
  return (u, v, z) => [m.cx + ((u + v) * m.hw) / 2, m.by + ((u - v) * m.hd) / 2 - z];
}

const pts = (p: Pt[]): string => p.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");

interface BoxProps {
  m: Placed;
  u: [number, number];
  v: [number, number];
  z: [number, number];
  tone: Tone;
  className?: string;
}

/** An axis-aligned box in footprint coordinates: top, front-left (v = v0) and front-right (u = u1) faces. */
function Box({ m, u: [u0, u1], v: [v0, v1], z: [z0, z1], tone, className }: BoxProps) {
  const p = projector(m);
  return (
    <g className={className}>
      <polygon className={`iso-${tone}-left`} points={pts([p(u0, v0, z1), p(u1, v0, z1), p(u1, v0, z0), p(u0, v0, z0)])} />
      <polygon className={`iso-${tone}-right`} points={pts([p(u1, v0, z1), p(u1, v1, z1), p(u1, v1, z0), p(u1, v0, z0)])} />
      <polygon className={`iso-${tone}-top`} points={pts([p(u0, v0, z1), p(u1, v0, z1), p(u1, v1, z1), p(u0, v1, z1)])} />
    </g>
  );
}

/** A stack light at (u, v): pole and three lamps; the lamp of the machine's state is lit. */
function StackLight({ m, u, v, z, tone }: { m: Placed; u: number; v: number; z: number; tone: StatusTone }) {
  const s = m.s;
  const lamp = 5 * s;
  const w = 0.07;
  const dv = (w * m.hw) / m.hd;
  const lit: Record<"fault" | "warn" | "ok", boolean> = { fault: tone === "fault", warn: tone === "warn", ok: tone === "ok" };
  const p = projector(m);
  const [gx, gy] = p(u, v, z + 3 * lamp + 6 * s);
  const glowTone = tone === "fault" || tone === "warn" || tone === "ok" ? tone : null;
  return (
    <g className="stack-light">
      <Box m={m} u={[u - w / 3, u + w / 3]} v={[v - dv / 3, v + dv / 3]} z={[z, z + 6 * s]} tone="dark" />
      {(["ok", "warn", "fault"] as const).map((t, i) => (
        <Box
          key={t}
          m={m}
          u={[u - w / 2, u + w / 2]}
          v={[v - dv / 2, v + dv / 2]}
          z={[z + 6 * s + i * lamp, z + 6 * s + (i + 1) * lamp - 0.6]}
          tone="dark"
          className={`lamp lamp-${t}${lit[t] ? " lit" : ""}${lit[t] && t !== "ok" ? " pulse" : ""}`}
        />
      ))}
      {glowTone !== null && <circle className="lamp-glow" data-tone={glowTone} cx={gx} cy={gy - lamp} r={9 * s} />}
    </g>
  );
}

function Shadow({ m }: { m: Placed }) {
  return <ellipse className="iso-shadow" cx={m.cx} cy={m.by + 2} rx={m.hw * 1.05} ry={m.hd * 1.05} />;
}

/** A cardboard box riding the belt from u to u + travel (CSS moves it while running). */
function BeltItem({ m, u, travel, delay, z }: { m: Placed; u: number; travel: number; delay: number; z: number }) {
  const p = projector(m);
  const [x0, y0] = p(u, 0, z);
  const [x1, y1] = p(u + travel, 0, z);
  const style = { "--dx": `${(x1 - x0).toFixed(1)}px`, "--dy": `${(y1 - y0).toFixed(1)}px`, animationDelay: `${String(delay)}s` } as CSSProperties;
  return (
    <g className="belt-item" style={style}>
      <Box m={m} u={[u - 0.09, u + 0.09]} v={[-0.2, 0.2]} z={[z, z + 9 * m.s]} tone="item" />
    </g>
  );
}

function Conveyor({ m, tone }: { m: Placed; tone: StatusTone }) {
  const h = m.h;
  const p = projector(m);
  const legs: [number, number][] = [
    [-0.88, 0.3],
    [0.82, 0.3],
    [-0.88, -0.36],
    [0.82, -0.36],
  ];
  const [a0, a1] = [p(-0.94, 0, h * 1.1 + 0.3), p(0.94, 0, h * 1.1 + 0.3)];
  return (
    <>
      {legs.map(([u, v]) => (
        <Box key={`${String(u)}${String(v)}`} m={m} u={[u, u + 0.06]} v={[v, v + 0.06]} z={[0, h * 0.8]} tone="dark" />
      ))}
      <Box m={m} u={[-1, 1]} v={[-0.42, 0.42]} z={[h * 0.72, h * 1.0]} tone="dark" />
      <Box m={m} u={[-1.03, -0.95]} v={[-0.4, 0.4]} z={[h * 0.78, h * 1.12]} tone="body" />
      <Box m={m} u={[0.95, 1.03]} v={[-0.4, 0.4]} z={[h * 0.78, h * 1.12]} tone="body" />
      <Box m={m} u={[-0.95, 0.95]} v={[-0.34, 0.34]} z={[h * 0.98, h * 1.1]} tone="belt" />
      <line className="belt-tread" x1={a0[0]} y1={a0[1]} x2={a1[0]} y2={a1[1]} />
      {[-0.7, -0.15, 0.4].map((u, i) => (
        <BeltItem key={u} m={m} u={u} travel={0.55} delay={-i * 1.1} z={h * 1.1} />
      ))}
      <StackLight m={m} u={-0.92} v={0.46} z={h * 0.4} tone={tone} />
    </>
  );
}

function Cnc({ m, tone }: { m: Placed; tone: StatusTone }) {
  const h = m.h;
  const p = projector(m);
  const [tx, ty0] = p(0, 0.02, h * 0.74);
  const [, ty1] = p(0, 0.02, h * 0.52);
  const posts: [number, number][] = [
    [-0.86, 0.8],
    [0.8, 0.8],
    [-0.86, -0.86],
    [0.8, -0.86],
  ];
  return (
    <>
      <Box m={m} u={[-0.9, 0.9]} v={[-0.9, 0.9]} z={[0, h * 0.45]} tone="body" />
      {/* back posts, then the work area, then the front posts and the glass */}
      {posts.slice(0, 2).map(([u, v]) => (
        <Box key={`b${String(u)}`} m={m} u={[u, u + 0.06]} v={[v, v + 0.06]} z={[h * 0.45, h * 1.12]} tone="dark" />
      ))}
      <Box m={m} u={[-0.55, 0.55]} v={[-0.5, 0.5]} z={[h * 0.45, h * 0.5]} tone="dark" />
      <Box m={m} u={[-0.18, 0.18]} v={[-0.16, 0.22]} z={[h * 0.76, h * 1.05]} tone="panel" />
      <line className="spindle" x1={tx} y1={ty0} x2={tx} y2={ty1} />
      <Box m={m} u={[-0.9, 0.9]} v={[-0.9, 0.9]} z={[h * 0.45, h * 1.12]} tone="glass" />
      {posts.slice(2).map(([u, v]) => (
        <Box key={`f${String(u)}`} m={m} u={[u, u + 0.06]} v={[v, v + 0.06]} z={[h * 0.45, h * 1.12]} tone="dark" />
      ))}
      <Box m={m} u={[-0.92, 0.92]} v={[-0.92, 0.92]} z={[h * 1.12, h * 1.18]} tone="dark" />
      <Box m={m} u={[0.92, 1.08]} v={[-0.62, -0.12]} z={[h * 0.5, h * 0.86]} tone="panel" />
      <StackLight m={m} u={-0.78} v={0.78} z={h * 1.18} tone={tone} />
    </>
  );
}

function Inspection({ m, tone }: { m: Placed; tone: StatusTone }) {
  const h = m.h;
  const p = projector(m);
  const [cx, cy] = p(0, -0.05, h * 0.6);
  const [camX, camY] = p(0, 0.38, h * 1.22);
  const beam = pts([
    [camX - 3 * m.s, camY],
    [camX + 3 * m.s, camY],
    [cx + m.hw * 0.28, cy],
    [cx - m.hw * 0.28, cy],
  ]);
  return (
    <>
      <Box m={m} u={[-0.9, 0.9]} v={[-0.9, 0.9]} z={[0, h * 0.6]} tone="body" />
      <Box m={m} u={[-0.78, -0.68]} v={[0.66, 0.78]} z={[h * 0.6, h * 1.55]} tone="dark" />
      <Box m={m} u={[0.68, 0.78]} v={[0.66, 0.78]} z={[h * 0.6, h * 1.55]} tone="dark" />
      <Box m={m} u={[-0.82, 0.82]} v={[0.6, 0.8]} z={[h * 1.48, h * 1.6]} tone="dark" />
      <ellipse className="turntable" cx={cx} cy={cy} rx={m.hw * 0.5} ry={m.hd * 0.5} />
      <ellipse className="turntable-ring" cx={cx} cy={cy} rx={m.hw * 0.34} ry={m.hd * 0.34} />
      {[-0.28, 0.02, 0.3].map((u, i) => (
        <Box key={u} m={m} u={[u - 0.07, u + 0.07]} v={[-0.32 + i * 0.22, -0.18 + i * 0.22]} z={[h * 0.6, h * 0.6 + 6 * m.s]} tone="item" />
      ))}
      <polygon className="scan-beam" points={beam} />
      <Box m={m} u={[-0.13, 0.13]} v={[0.3, 0.62]} z={[h * 1.22, h * 1.48]} tone="panel" />
      <StackLight m={m} u={0.78} v={-0.78} z={h * 0.6} tone={tone} />
    </>
  );
}

function Generic({ m, tone }: { m: Placed; tone: StatusTone }) {
  return (
    <>
      <Box m={m} u={[-0.9, 0.9]} v={[-0.9, 0.9]} z={[0, m.h]} tone="body" />
      <StackLight m={m} u={-0.78} v={0.78} z={m.h} tone={tone} />
    </>
  );
}

/**
 * One machine model. Memoised: the preview re-renders on every reading, but a model only redraws
 * when its own tone or running flag changes (the footprint `m` is stable per line, see TwinPreview).
 */
export const MachineModel = memo(function MachineModel({ m, kind, tone, running }: { m: Placed; kind: MachineKind | undefined; tone: StatusTone; running: boolean }) {
  let body: ReactNode;
  if (kind === "CONVEYOR") body = <Conveyor m={m} tone={tone} />;
  else if (kind === "CNC") body = <Cnc m={m} tone={tone} />;
  else if (kind === "INSPECTION") body = <Inspection m={m} tone={tone} />;
  else body = <Generic m={m} tone={tone} />;
  return (
    <g className={running ? "iso-model running" : "iso-model"} data-kind={kind ?? "OTHER"}>
      <Shadow m={m} />
      {body}
    </g>
  );
});
