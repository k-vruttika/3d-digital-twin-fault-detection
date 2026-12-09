/**
 * Live twin preview (Overview): the line as isometric machine models in material-flow order
 * (isoModels.tsx: conveyors with belts and boxes riding them, the CNC in its glass enclosure, the
 * inspection gantry; stack lights show each machine's state), joined by a slowly moving dotted flow line, with a live tag per machine (state, or "predicted WARNING" when
 * the model expects trouble before the state shows it). The focus machine's tag uses the accent and
 * a status ring marks it while something is wrong. The real 3D twin is on the Live Twin page.
 * A plant of several lines with "All lines" (ADR 0033) shows one row per line with the line's name
 * and how many machines run (click: show that line); only the focus machine and machines that need
 * attention get a tag there, so twelve tags do not bury the models.
 */
import { useMemo, type KeyboardEvent } from "react";

import type { LineResponse, MachineState } from "../../../api/types.ts";
import { useModel } from "../../context.ts";
import { usePauseOffscreen } from "../../graphics.ts";
import { gateView, predictionAt, topClass } from "../../state/predictions.ts";
import { useStore } from "../../state/store.ts";
import { toneOfState } from "../../shell/nav.ts";
import type { StatusTone } from "../../ui/Tag.tsx";
import { MachineModel } from "./isoModels.tsx";
import { CHAR_PX, H, modelTop, placeMachines, placePlant, TAG_H, W, type PlantRow } from "./twinLayout.ts";

interface TagInfo {
  id: string;
  text: string;
  tone: StatusTone;
  focus: boolean;
  x: number;
  y: number;
  w: number;
}

const NORMAL_STATES: (MachineState | null)[] = ["RUNNING", "IDLE"];

export function TwinPreview({ line, focus, plant = false, onSelect }: { line: LineResponse; focus: string; plant?: boolean; onSelect: (id: string) => void }) {
  const model = useModel();
  const machines = useStore(model.machines);
  const predictions = useStore(model.predictions);
  const inference = useStore(model.inference);
  const mode = useStore(model.modeStore);
  const asOf = useStore(model.asOf);
  // belts, scan beams and the flow line stop animating while the preview is scrolled out of view
  const stage = usePauseOffscreen<HTMLDivElement>();
  // the footprints depend only on the line: computed once per line, so the memoised machine models
  // (isoModels.tsx) keep their props and skip re-rendering when a reading changes nothing they show
  const layout = useMemo(() => (plant ? placePlant(line) : { placed: placeMachines(line), rows: [] as PlantRow[] }), [line, plant]);
  const placed = layout.placed;
  const primary = model.primaryHorizonS();
  const staleMs = model.predictionStaleMs();

  // tag text and tone per machine
  const raw = placed.map((m) => {
    const state = machines[m.id]?.state ?? null;
    const p = predictionAt(predictions[m.id], primary);
    const gate = gateView(inference, mode, m.id, state, p, asOf, staleMs);
    const predicted = gate.status === "predict" && p !== null ? topClass(p).cls : null;
    const ahead = predicted !== null && predicted !== "NORMAL" && NORMAL_STATES.includes(state);
    const text = ahead ? `${m.id} · predicted ${predicted}` : `${m.id} · ${state ?? "NO DATA"}`;
    const tone: StatusTone = ahead ? (predicted === "FAULT" ? "fault" : "warn") : toneOfState(state);
    return { m, text, tone, state, ahead, top: modelTop(m, m.kind) };
  });

  // tags above their boxes; one that would overlap its left neighbour moves up a row
  const tags: TagInfo[] = [];
  for (const r of raw) {
    // a plant: tags only where they matter (the focus, a warning or fault, trouble predicted); a
    // stopped or offline line is summed up by its row tag ("Line 2 · 0/4 running")
    if (plant && r.m.id !== focus && !r.ahead && r.tone !== "warn" && r.tone !== "fault") continue;
    const w = 26 + r.text.length * CHAR_PX;
    const x = Math.min(W - 8 - w, Math.max(8, r.m.cx - w / 2));
    const clash = (yy: number): TagInfo | undefined => tags.find((t) => x < t.x + t.w + 8 && x + w + 8 > t.x && Math.abs(yy - t.y) < TAG_H + 6);
    let y = r.m.by - r.top - r.m.hd - 34 - (r.m.id === focus && !plant ? 30 : 0);
    // a plant: moving up would put the tag in the row above, so first try just under the machine
    if (plant && clash(y) !== undefined && clash(r.m.by + r.m.hd + 6) === undefined) y = r.m.by + r.m.hd + 6;
    for (const t of tags) if (x < t.x + t.w + 8 && x + w + 8 > t.x && Math.abs(y - t.y) < TAG_H + 6) y = t.y - TAG_H - 10;
    tags.push({ id: r.m.id, text: r.text, tone: r.tone, focus: r.m.id === focus, x, y: Math.max(8, y), w });
  }

  const focusInfo = raw.find((r) => r.m.id === focus);
  const ringTone: StatusTone | null =
    focusInfo === undefined ? null : focusInfo.ahead || focusInfo.tone === "warn" || focusInfo.tone === "fault" ? focusInfo.tone : null;
  // material flow: in along the first machine's belt axis, through every footprint, out past the last
  // (a plant: one flow line per production line; the lines are not linked)
  const flowOf = (row: typeof placed): string => {
    const first = row[0];
    const last = row.at(-1);
    if (first === undefined || last === undefined) return "";
    const diagonal = last.by - first.by > 1;
    const lead = (m: (typeof placed)[number], dir: number): string => `${(m.cx + dir * m.hw).toFixed(1)} ${(m.by + (diagonal ? dir * m.hd : 0)).toFixed(1)}`;
    return `M ${lead(first, -1)} ` + row.map((m) => `L ${m.cx.toFixed(1)} ${m.by.toFixed(1)}`).join(" ") + ` L ${lead(last, 1)}`;
  };
  const flow = plant ? layout.rows.map((r) => flowOf(placed.filter((m) => r.machineIds.includes(m.id)))).join(" ") : flowOf(placed);
  const rowTags = layout.rows.map((r) => {
    const running = r.machineIds.filter((id) => machines[id]?.state === "RUNNING").length;
    const text = `${r.name} · ${String(running)}/${String(r.machineIds.length)} running`;
    const tone: StatusTone = r.machineIds.some((id) => toneOfState(machines[id]?.state ?? null) === "fault")
      ? "fault"
      : r.machineIds.some((id) => toneOfState(machines[id]?.state ?? null) === "warn")
        ? "warn"
        : running === r.machineIds.length
          ? "ok"
          : "idle";
    const w = 26 + text.length * CHAR_PX;
    // to the left of the row, level with its belts (machine tags go above the models, so they never meet)
    const own = placed.filter((m) => r.machineIds.includes(m.id));
    const ground = own.length === 0 ? r.y : own.reduce((s, m) => s + m.by, 0) / own.length;
    return { ...r, text, tone, w, tx: Math.max(8, r.x - w - 14), ty: ground - TAG_H / 2 };
  });

  const onKey = (id: string) => (e: KeyboardEvent): void => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      onSelect(id);
    }
  };

  return (
    <div className="stage" data-testid="twin-preview" ref={stage}>
      <svg viewBox={`0 0 ${String(W)} ${String(H)}`} preserveAspectRatio="xMidYMid meet" role="img" aria-label={`Line ${line.lineId}: ${raw.map((r) => r.text).join(", ")}`}>
        <path className="flow-line" d={flow} />
        {ringTone !== null && focusInfo !== undefined && (
          <ellipse
            className="status-ring pulse"
            data-tone={ringTone}
            cx={focusInfo.m.cx}
            cy={focusInfo.m.by + 2}
            rx={focusInfo.m.hw * 1.25}
            ry={focusInfo.m.hd * 1.25}
            data-testid="twin-preview-ring"
          />
        )}
        {placed.map((m) => (
          <g
            key={m.id}
            role="button"
            tabIndex={0}
            aria-label={`Focus ${m.id}`}
            className={m.id === focus ? "iso-machine focus" : "iso-machine"}
            onClick={() => {
              onSelect(m.id);
            }}
            onKeyDown={onKey(m.id)}
          >
            <MachineModel m={m} kind={m.kind} tone={toneOfState(machines[m.id]?.state ?? null)} running={machines[m.id]?.state === "RUNNING"} />
          </g>
        ))}
        {rowTags.map((r) => (
          <g
            key={r.lineId}
            role="button"
            tabIndex={0}
            aria-label={`Show ${r.name}`}
            className="svg-tag svg-tag-line"
            data-tone={r.tone}
            transform={`translate(${r.tx.toFixed(1)} ${r.ty.toFixed(1)})`}
            onClick={() => {
              model.selectLine(r.lineId);
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                model.selectLine(r.lineId);
              }
            }}
            data-testid={`twin-line-${r.lineId}`}
          >
            <rect width={r.w} height={TAG_H} rx={TAG_H / 2} />
            <circle cx={13} cy={TAG_H / 2} r={3.5} />
            <text x={22} y={TAG_H / 2 + 4}>
              {r.text}
            </text>
          </g>
        ))}
        {tags.map((t) => (
          <g
            key={t.id}
            className={t.focus ? "svg-tag svg-tag-accent" : "svg-tag"}
            data-tone={t.tone}
            transform={`translate(${t.x.toFixed(1)} ${t.y.toFixed(1)})`}
            onClick={() => {
              onSelect(t.id);
            }}
            data-testid={`twin-tag-${t.id}`}
          >
            <rect width={t.w} height={TAG_H} rx={TAG_H / 2} />
            <circle cx={13} cy={TAG_H / 2} r={3.5} />
            <text x={22} y={TAG_H / 2 + 4}>
              {t.text}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
}
