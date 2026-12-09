/** A plant of three lines in the 3D engine (ADR 0033): layout, signs, camera focus, fading, Reset view. */
import { Vector3, type Object3D } from "three";
import { describe, expect, it } from "vitest";

import { createTestEngine, LINE, LINE_PLANT } from "../test/fakes.ts";
import { DEFAULT_CONFIG } from "./config.ts";
import { computeLayout, rectsOverlap } from "./layout.ts";
import type { LineEvent } from "./TwinEngine.ts";
import { flowTopology } from "./topology.ts";

const IDS = {
  line1: ["CNV-01", "CNC-01", "INSP-01", "CNV-02"],
  line2: ["L2-CNV-01", "L2-CNC-01", "L2-INSP-01", "L2-CNV-02"],
  line3: ["L3-CNV-01", "L3-CNC-01", "L3-INSP-01", "L3-CNV-02"],
};

function plantEngine(config = DEFAULT_CONFIG) {
  const t = createTestEngine({ autoStart: false, config });
  t.engine.loadLayout(LINE_PLANT);
  t.engine.tick((t.clock.now = 0));
  return t;
}

/** Run the frame loop for `seconds` (the camera flight advances in tick). */
function run(t: ReturnType<typeof createTestEngine>, seconds: number): void {
  for (let i = 0; i < Math.ceil(seconds / 0.05); i++) t.engine.tick((t.clock.now += 50));
}

function centreOf(engine: ReturnType<typeof createTestEngine>["engine"], lineId: string): Vector3 {
  const b = engine.currentLayout?.lines.find((l) => l.lineId === lineId)?.bounds;
  if (b === undefined) throw new Error(lineId);
  return new Vector3((b.minX + b.maxX) / 2, 0, (b.minZ + b.maxZ) / 2);
}

describe("plant layout", () => {
  it("orders the machines line by line and links no line to another", () => {
    const topo = flowTopology(LINE_PLANT);
    expect(topo.order).toEqual([...IDS.line1, ...IDS.line2, ...IDS.line3]);
    expect(topo.upstream.get("L2-CNV-01")).toBeNull();
    expect(topo.downstream.get("CNV-02")).toBeNull();
    const lineOf = (id: string): string | undefined => Object.entries(IDS).find(([, ids]) => ids.includes(id))?.[0];
    expect(topo.buffers.every((b) => lineOf(b.from) === lineOf(b.to))).toBe(true);
  });

  it("keeps Line 1 where a one-line run has it and puts each next line behind, a walkway apart", () => {
    const cfg = DEFAULT_CONFIG.layout;
    const plant = computeLayout(LINE_PLANT, cfg);
    const single = computeLayout(LINE, cfg);
    expect(plant.lines.map((l) => [l.lineId, l.name, l.machineIds])).toEqual([
      ["line1", "Line 1", IDS.line1],
      ["line2", "Line 2", IDS.line2],
      ["line3", "Line 3", IDS.line3],
    ]);
    for (const id of IDS.line1) expect(plant.machines.get(id)).toEqual(single.machines.get(id));
    const [a, b, c] = plant.lines.map((l) => l.bounds);
    if (a === undefined || b === undefined || c === undefined) throw new Error("three lines");
    expect(rectsOverlap(a, b) || rectsOverlap(b, c) || rectsOverlap(a, c)).toBe(false);
    expect(a.minZ - b.maxZ).toBeCloseTo(cfg.lineSpacing, 6);
    expect(b.minZ - c.maxZ).toBeCloseTo(cfg.lineSpacing, 6);
    // every machine sits inside its own line's area
    for (const area of plant.lines)
      for (const id of area.machineIds) {
        const p = plant.machines.get(id);
        expect(p !== undefined && p.z >= area.bounds.minZ && p.z <= area.bounds.maxZ, id).toBe(true);
      }
    // no buffer path crosses from one line's area to another
    for (const buf of plant.buffers) {
      const area = plant.lines.find((l) => l.machineIds.includes(buf.from));
      expect(area?.machineIds.includes(buf.to), buf.id).toBe(true);
    }
  });

  it("a one-line run has one line area and no signs", () => {
    const layout = computeLayout(LINE, DEFAULT_CONFIG.layout);
    expect(layout.lines).toHaveLength(1);
    const t = createTestEngine({ autoStart: false });
    t.engine.loadLayout(LINE);
    expect(t.engine.scene.getObjectByName("line-tag-line1")).toBeUndefined();
    t.engine.dispose();
  });
});

describe("plant in the engine", () => {
  it("stands a sign with the line's name at the start of each row", () => {
    const t = plantEngine();
    const layout = t.engine.currentLayout;
    if (layout === null) throw new Error("no layout");
    for (const area of layout.lines) {
      const sign = t.engine.scene.getObjectByName(`line-tag-${area.lineId}`);
      expect(sign, area.lineId).toBeDefined();
      const board = (sign as Object3D).children[0] as Object3D;
      // left of the row's first machine, level with the row, facing the default camera (+z)
      expect(board.position.x).toBeLessThan(area.bounds.minX);
      expect(board.position.z).toBeCloseTo((area.bounds.minZ + area.bounds.maxZ) / 2, 6);
      expect(board.rotation.x).toBe(0);
      expect(board.rotation.y).toBe(0);
    }
    expect(t.labels.texts).toEqual(expect.arrayContaining(["Line 1", "Line 2", "Line 3"]));
    t.engine.dispose();
  });

  it("picking a line flies the camera there; a click on its sign does the same and says so", () => {
    const t = plantEngine();
    const target = t.controls.target;
    t.engine.frameLine("line2");
    run(t, DEFAULT_CONFIG.cameraFlyS + 0.2);
    expect(t.engine.framedLine).toBe("line2");
    // centred on the line (and its sign, which stands left of the row) ...
    const area = t.engine.currentLayout?.lines.find((l) => l.lineId === "line2")?.bounds;
    expect(area !== undefined && target.x > area.minX - 4 && target.x < area.maxX).toBe(true);
    expect(target.z).toBeCloseTo(centreOf(t.engine, "line2").z, 6);

    const lines: LineEvent[] = [];
    t.engine.onLine((e) => lines.push(e));
    const sign = t.engine.scene.getObjectByName("line-tag-line3")?.children[0];
    if (sign === undefined) throw new Error("no sign");
    t.engine.camera.updateMatrixWorld();
    const v = sign.getWorldPosition(new Vector3()).project(t.engine.camera);
    const x = ((v.x + 1) / 2) * 800;
    const y = ((1 - v.y) / 2) * 600;
    expect(t.engine.pickAt(x, y)).toEqual({ kind: "line", id: "line3" });
    t.renderer.element.dispatch("pointerdown", { clientX: x, clientY: y });
    t.renderer.element.dispatch("pointerup", { clientX: x, clientY: y });
    expect(lines).toEqual([{ lineId: "line3" }]);
    expect(t.engine.selected).toBeNull(); // a sign is not a machine
    run(t, DEFAULT_CONFIG.cameraFlyS + 0.2);
    expect(target.z).toBeCloseTo(centreOf(t.engine, "line3").z, 6);
    t.engine.dispose();
  });

  it("a picked line is seen from higher up than all lines; Reset view comes back to it after orbiting", () => {
    const t = plantEngine();
    const all = t.engine.camera.position.clone();
    const elevation = (p: Vector3, c: Vector3): number => Math.atan2(p.y - c.y, Math.hypot(p.x - c.x, p.z - c.z));
    const allTarget = t.controls.target.clone();
    t.engine.frameLine("line1", false);
    const picked = t.engine.camera.position.clone();
    expect(elevation(picked, t.controls.target)).toBeGreaterThan(elevation(all, allTarget) + 0.2);
    // the user orbits and zooms ...
    t.engine.camera.position.add(new Vector3(7, -2, 3));
    t.controls.target.add(new Vector3(1, 0, -2));
    t.engine.resetView(false);
    expect(t.engine.camera.position.distanceTo(picked)).toBeLessThan(1e-6);
    // ... and with all lines, Reset view frames all of them again
    t.engine.frameLine(null, false);
    t.engine.camera.position.add(new Vector3(0, 5, 0));
    t.engine.resetView(false);
    expect(t.engine.camera.position.distanceTo(all)).toBeLessThan(1e-6);
    t.engine.dispose();
  });

  it("with one line picked, only that line's labels show and the other lines are faded", () => {
    const t = plantEngine();
    for (const id of ["CNC-01", "L2-CNC-01", "L3-CNC-01"])
      t.engine.applyStateChange({ machineId: id, state: "FAULT", previousState: "RUNNING", ts: "2026-01-01T00:00:05Z", reason: "test" });
    run(t, 0.1);
    for (const id of ["CNC-01", "L2-CNC-01", "L3-CNC-01"]) expect(t.engine.machineModel(id)?.indicators.label, id).toBe(true);
    t.engine.frameLine("line2");
    run(t, DEFAULT_CONFIG.cameraFlyS + 0.2);
    expect(t.engine.machineModel("L2-CNC-01")?.indicators.label).toBe(true);
    expect(t.engine.machineModel("CNC-01")?.indicators.label).toBe(false);
    expect(t.engine.machineModel("L3-CNC-01")?.indicators.label).toBe(false);
    expect(t.engine.inFocus("L2-CNV-01")).toBe(true);
    expect(t.engine.inFocus("CNV-01")).toBe(false);
    const opacity = (id: string): number => {
      let o = 1;
      t.engine.machineModel(id)?.root.traverse((x) => {
        const m = (x as { material?: { opacity?: number; visible?: boolean } }).material;
        if (m?.visible !== false && typeof m?.opacity === "number") o = Math.min(o, m.opacity);
      });
      return o;
    };
    expect(opacity("CNV-01")).toBeLessThanOrEqual(DEFAULT_CONFIG.lineTags.otherOpacity + 1e-9);
    expect(opacity("L2-CNV-01")).toBeGreaterThan(DEFAULT_CONFIG.lineTags.otherOpacity);
    // all lines again: everything is back
    t.engine.frameLine(null);
    run(t, DEFAULT_CONFIG.cameraFlyS + 0.2);
    expect(t.engine.machineModel("CNC-01")?.indicators.label).toBe(true);
    t.engine.dispose();
  });

  it("all lines with key labels: a machine only waiting on its neighbour keeps quiet, the cause keeps its label", () => {
    const t = plantEngine();
    const ts = "2026-01-01T00:00:05Z";
    t.engine.applyStateChange({ machineId: "L2-CNV-01", state: "MAINTENANCE", previousState: "RUNNING", ts, reason: "test" });
    t.engine.applyStateChange({ machineId: "L2-CNC-01", state: "STARVED", previousState: "RUNNING", ts, reason: "test" });
    run(t, 0.1);
    expect(t.engine.machineModel("L2-CNV-01")?.indicators.label).toBe(true);
    expect(t.engine.machineModel("L2-CNC-01")?.indicators.label).toBe(false);
    t.engine.frameLine("line2");
    run(t, DEFAULT_CONFIG.cameraFlyS + 0.2);
    expect(t.engine.machineModel("L2-CNC-01")?.indicators.label).toBe(true); // one line: every label
    t.engine.dispose();
  });

});
