/**
 * Line selector of a plant of several lines (ADR 0033): Line 1 / Line 2 / Line 3 / All lines as
 * sub-pills. The choice is shared by every page and moves the 3D camera to the line. A one-line
 * run shows nothing. A line with no live data is greyed (still selectable); its note says why.
 */
import { useModel } from "../context.ts";
import { plantLines } from "../state/lines.ts";
import { useStore, useStoreSelector } from "../state/store.ts";
import { SubPills, type SubPill } from "./SubPills.tsx";

const NO_DATA = new Set(["STALE", "OFFLINE"]);

export function LineSelector() {
  const model = useModel();
  const line = useStore(model.line);
  const filter = useStore(model.lineFilter);
  const groups = plantLines(line);
  // the lines with no live machine, as one string: re-renders only when that set changes
  const dead = useStoreSelector(model.machines, (ms) =>
    groups
      .filter((g) => g.machineIds.every((id) => { const st = ms[id]?.state ?? null; return st === null || NO_DATA.has(st); }))
      .map((g) => g.lineId)
      .join(","),
  );
  if (groups.length === 0) return null;
  const deadSet = new Set(dead.split(","));
  const items: SubPill[] = [
    ...groups.map((g) => ({
      key: g.lineId,
      label: g.name,
      active: filter === g.lineId,
      dim: deadSet.has(g.lineId),
      onSelect: () => {
        model.selectLine(g.lineId);
      },
      testId: `line-pill-${g.lineId}`,
    })),
    {
      key: "all",
      label: "All lines",
      active: filter === null,
      onSelect: () => {
        model.selectLine(null);
      },
      testId: "line-pill-all",
    },
  ];
  return <SubPills id="lines" label="Production line" items={items} />;
}
