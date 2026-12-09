/** The factory hall (config.scene.factory): decoration only, deterministic, switchable props, freed on dispose. */
import { GridHelper, Group, InstancedMesh, Mesh, MeshStandardMaterial, type Object3D } from "three";
import { describe, expect, it } from "vitest";

import { createTestEngine, LINE, LINE_PLANT } from "../test/fakes.ts";
import { DEFAULT_CONFIG, type FactoryConfig, type VisualConfig } from "./config.ts";
import { buildFactoryHall, greyOut, makeConcreteTexture, mixSrgb, seededRandom, wallColor } from "./factory.ts";
import { GeometryCache } from "./geometry/shared.ts";
import { computeLayout } from "./layout.ts";
import { ResourceTracker } from "./resources.ts";

const FACTORY: FactoryConfig = {
  margin: { side: 6, back: 9, front: 6 },
  wallHeight: 7,
  dadoHeight: 1.4,
  wallTone: 0.5,
  slab: 6,
  bayWidth: 6,
  columnSize: 0.35,
  windows: { bottom: 4.2, height: 1.6, glow: 0.5 },
  lamps: { spacing: 4, drop: 1.6, glow: 1.2 },
  markingInset: 1.1,
  lineWidth: 0.1,
  walkway: { offset: 1.6, width: 1.6 },
  extraLines: { count: 2, gap: 4.5, fade: 0.45 },
  details: { trayHeight: 3.2, pedestalGap: 0.6, fenceGap: 0.7, fenceHeight: 1.0, postSpacing: 1.6 },
  props: true,
  seed: 7,
  colors: {
    safety: 0xd9b84a,
    walkway: 0xe8e6df,
    steel: 0x4a525c,
    window: 0xcfe3ff,
    lamp: 0xfff1d6,
    wood: 0x8a6a45,
    crate: 0x9a8064,
    rack: 0x5a6676,
    rackShelf: 0x7d6a58,
    cabinet: 0x8a939c,
    forklift: 0x7c8088,
    ghost: 0xa4a8ae,
    ghostDark: 0x868b93,
    pedestal: 0x8f99a3,
    panel: 0x3b4048,
  },
};

const LAYOUT = computeLayout(LINE, DEFAULT_CONFIG.layout);
const BOUNDS = LAYOUT.bounds;
const DEPTH = BOUNDS.maxZ - BOUNDS.minZ;
const THEME = { floor: 0xcdcac4, background: 0xdcdde9 };

function withFactory(factory: FactoryConfig = FACTORY): VisualConfig {
  return { ...DEFAULT_CONFIG, scene: { factory } };
}

function build(cfg: FactoryConfig = FACTORY) {
  const shared = new ResourceTracker();
  const tracker = new ResourceTracker();
  const hall = buildFactoryHall({ cache: new GeometryCache(shared), tracker }, LAYOUT, cfg, THEME);
  return { hall, tracker };
}

function meshes(root: Object3D): Mesh[] {
  const out: Mesh[] = [];
  root.traverse((o) => {
    if ("isMesh" in o) out.push(o as Mesh);
  });
  return out;
}

/** Instance positions of a named instanced mesh, as a comparable list. */
function instancesOf(root: Object3D, name: string): number[][] {
  const mesh = root.getObjectByName(name);
  if (!(mesh instanceof InstancedMesh)) return [];
  const out: number[][] = [];
  for (let i = 0; i < mesh.count; i++) out.push([...mesh.instanceMatrix.array.slice(i * 16 + 12, i * 16 + 15)].map((v) => Math.round(v * 1000) / 1000));
  return out;
}

describe("factory hall helpers", () => {
  it("seededRandom: the same seed gives the same sequence, values in [0, 1)", () => {
    const a = seededRandom(42);
    const b = seededRandom(42);
    const xs = Array.from({ length: 50 }, () => a());
    expect(Array.from({ length: 50 }, () => b())).toEqual(xs);
    expect(xs.every((x) => x >= 0 && x < 1)).toBe(true);
    expect(seededRandom(43)()).not.toBe(xs[0]);
  });

  it("wallColor mixes the floor towards the background and clamps the tone", () => {
    expect(wallColor(0x000000, 0xffffff, 0)).toBe(0x000000);
    expect(wallColor(0x000000, 0xffffff, 1)).toBe(0xffffff);
    expect(wallColor(0x000000, 0xffffff, 2)).toBe(0xffffff);
    expect(wallColor(0x204060, 0x204060, 0.5)).toBe(0x204060);
  });

  it("mixSrgb mixes each channel on screen values and clamps", () => {
    expect(mixSrgb(0x000000, 0xffffff, 0.5)).toBe(0x808080);
    expect(mixSrgb(0x204060, 0x0, 0)).toBe(0x204060);
    expect(mixSrgb(0x204060, 0xffffff, 3)).toBe(0xffffff);
    expect(mixSrgb(0xff0000, 0x0000ff, 0.5)).toBe(0x800080);
  });

  it("the concrete texture repeats seamlessly with darker joints on its edges", () => {
    const tex = makeConcreteTexture(new ResourceTracker(), 7, 64);
    const data = tex.image.data as Uint8Array;
    const at = (x: number, y: number): number => data[(y * 64 + x) * 4] ?? 0;
    expect(at(0, 30)).toBeLessThan(at(30, 30)); // joint darker than the slab
    expect(at(30, 30)).toBeGreaterThan(180);
  });
});

describe("buildFactoryHall", () => {
  it("encloses the line and the extra lines: the floor reaches past them by the configured margins", () => {
    const { hall } = build();
    const minZ = BOUNDS.minZ - 2 * (DEPTH + 4.5) - 9;
    expect(hall.extent).toEqual({ minX: BOUNDS.minX - 6, maxX: BOUNDS.maxX + 6, minZ, maxZ: BOUNDS.maxZ + 6 });
    const floor = hall.root.getObjectByName("factory-floor") as Mesh;
    expect(floor.scale.x).toBeCloseTo(BOUNDS.maxX - BOUNDS.minX + 12);
    expect(floor.scale.y).toBeCloseTo(BOUNDS.maxZ + 6 - minZ);
    expect(floor.receiveShadow).toBe(true);
    // without extra lines the back wall comes back to the line
    expect(build({ ...FACTORY, extraLines: { count: 0, gap: 4.5, fade: 0.45 } }).hall.extent.minZ).toBeCloseTo(BOUNDS.minZ - 9);
  });

  it("is decoration only: nothing pickable, nothing casts a shadow, no labels", () => {
    const { hall } = build();
    const all = meshes(hall.root);
    expect(all.length).toBeGreaterThan(10);
    for (const m of all) {
      expect(m.userData.noPick, m.name).toBe(true);
      expect(m.castShadow, m.name).toBe(false);
    }
    // no sprite or text anywhere: only meshes and groups
    hall.root.traverse((o) => {
      expect(["Group", "Mesh"]).toContain(o.type);
    });
  });

  it("puts every prop outside the marked line area (they never stand in the line)", () => {
    const { hall } = build();
    const inset = FACTORY.markingInset;
    for (const name of ["factory-pallets", "factory-crates", "factory-rack-uprights", "factory-cabinets"]) {
      for (const [x, , z] of instancesOf(hall.props, name)) {
        const inside = (x ?? 0) > BOUNDS.minX - inset && (x ?? 0) < BOUNDS.maxX + inset && (z ?? 0) > BOUNDS.minZ - inset && (z ?? 0) < BOUNDS.maxZ + inset;
        expect(inside, `${name} at ${String(x)}, ${String(z)}`).toBe(false);
      }
    }
  });

  it("is deterministic: the same seed builds the same props", () => {
    const a = build().hall;
    const b = build().hall;
    expect(instancesOf(a.props, "factory-crates")).toEqual(instancesOf(b.props, "factory-crates"));
    expect(instancesOf(a.props, "factory-crates").length).toBeGreaterThan(10);
    const c = build({ ...FACTORY, seed: 8 }).hall;
    expect(instancesOf(c.props, "factory-crates")).not.toEqual(instancesOf(a.props, "factory-crates"));
  });

  it("starts with the props shown or hidden as configured", () => {
    expect(build().hall.props.visible).toBe(true);
    expect(build({ ...FACTORY, props: false }).hall.props.visible).toBe(false);
  });

  it("keeps the draw calls low: repeated parts are instanced", () => {
    const { hall } = build();
    const drawCalls = meshes(hall.root).length;
    const instances = meshes(hall.root)
      .filter((m): m is InstancedMesh => m instanceof InstancedMesh)
      .reduce((n, m) => n + m.count, 0);
    expect(drawCalls).toBeLessThan(45);
    expect(instances).toBeGreaterThan(drawCalls * 3);
  });
});

describe("decorative extra lines", () => {
  it("copy the line's machine shapes behind it, one set per extra line, all inside the switchable props", () => {
    const { hall } = build();
    const lines = hall.props.getObjectByName("factory-extra-lines");
    expect(lines).toBeDefined();
    const body = instancesOf(hall.props, "factory-extra-body");
    const machines = LAYOUT.machines.size;
    expect(body.length).toBeGreaterThanOrEqual(2 * machines);
    // every part stands behind the real line's footprint and its fence: never in or in front of it
    for (const name of ["factory-extra-body", "factory-extra-base"])
      for (const [, , z] of instancesOf(hall.props, name)) expect(z ?? 0).toBeLessThan(BOUNDS.minZ - 2);
    // the nearest copy sits one line depth plus the gap back
    const nearest = Math.max(...body.map(([, , z]) => z ?? -Infinity));
    expect(nearest).toBeLessThanOrEqual(BOUNDS.maxZ - (DEPTH + 4.5) + 1e-6);
    expect(build({ ...FACTORY, extraLines: { count: 0, gap: 4.5, fade: 0.45 } }).hall.props.getObjectByName("factory-extra-lines")).toBeUndefined();
  });

  it("are clearly decorative: neutral grey, not emissive, static and never pickable", () => {
    const { hall } = build();
    for (const name of ["factory-extra-body", "factory-extra-base"]) {
      const mesh = hall.props.getObjectByName(name) as InstancedMesh;
      const mat = mesh.material as MeshStandardMaterial;
      const hsl = { h: 0, s: 0, l: 0 };
      mat.color.getHSL(hsl, "srgb");
      expect(hsl.s, name).toBeLessThan(0.12); // grey: no state hue
      expect(mat.emissive.getHex(), name).toBe(0);
      expect(mesh.userData.noPick, name).toBe(true);
    }
  });

  it("fade towards the theme's floor, so they sit back in light and dark", () => {
    const colorOf = (floor: number): number => {
      const shared = new ResourceTracker();
      const hall = buildFactoryHall({ cache: new GeometryCache(shared), tracker: new ResourceTracker() }, LAYOUT, FACTORY, { floor, background: floor });
      return ((hall.props.getObjectByName("factory-extra-body") as InstancedMesh).material as MeshStandardMaterial).color.getHex();
    };
    expect(colorOf(0x2a2d35)).toBe(mixSrgb(FACTORY.colors.ghost, 0x2a2d35, 0.45));
    expect(colorOf(0x2a2d35)).toBeLessThan(colorOf(0xcdcac4)); // darker in the dark theme
  });
});

describe("detailed decorative lines (the engine's machine models)", () => {
  it("greyOut: neutral greys that keep light parts light, no glow, nothing pickable or tagged", () => {
    const light = new MeshStandardMaterial({ color: 0xff4040, emissive: 0x00ff00, emissiveIntensity: 2 });
    const dark = new MeshStandardMaterial({ color: 0x101830 });
    const root = new Group();
    const part = new Group();
    part.userData.part = "spindle";
    const mesh = new Mesh(undefined, light);
    mesh.castShadow = true;
    part.add(mesh, new Mesh(undefined, dark));
    root.add(part);
    greyOut({ root, materials: [light, dark], belt: null }, { dark: 0x404040, light: 0xc0c0c0, floor: 0x808080, fade: 0 });
    for (const m of [light, dark]) {
      const hsl = { h: 0, s: 0, l: 0 };
      m.color.getHSL(hsl, "srgb");
      expect(hsl.s).toBeLessThan(0.05);
      expect(m.emissive.getHex()).toBe(0);
    }
    expect(light.color.getHex()).toBeGreaterThan(dark.color.getHex());
    root.traverse((o) => {
      expect(o.userData.noPick).toBe(true);
      expect(o.userData.part).toBeUndefined();
    });
    expect(mesh.castShadow).toBe(false);
  });

  it("the engine fills the decorative lines with full grey machine copies; only real machines are picked", () => {
    const t = createTestEngine({ autoStart: false, config: withFactory() });
    const { engine } = t;
    engine.loadLayout(LINE);
    engine.tick((t.clock.now = 0));
    const lines = engine.scene.getObjectByName("factory-extra-lines");
    if (lines === undefined) throw new Error("no extra lines");
    const copies = lines.children.filter((o) => o.name.startsWith("factory-extra-") && o.type === "Group");
    expect(copies.length).toBe(2 * LINE.machines.length);
    expect(lines.getObjectByName("factory-extra-body")).toBeUndefined(); // no box fallback needed
    expect(instancesOf(lines, "factory-extra-crates").length).toBeGreaterThan(0); // static parts on the belts
    lines.traverse((o) => {
      expect(o.userData.noPick, o.name).toBe(true);
      expect(o.userData.part, o.name).toBeUndefined();
    });
    // the machine copies are neutral grey (the crates on their belts stay a muted cardboard brown)
    let meshCount = 0;
    for (const copy of copies) copy.traverse((o) => {
      if (o instanceof Mesh) {
        meshCount++;
        expect(o.castShadow).toBe(false);
        const mats = Array.isArray(o.material) ? o.material : [o.material];
        for (const m of mats as MeshStandardMaterial[]) {
          const hsl = { h: 0, s: 0, l: 0 };
          m.color.getHSL(hsl, "srgb");
          expect(hsl.s, o.name).toBeLessThan(0.12);
          expect(m.emissive.getHex(), o.name).toBe(0);
        }
      }
    });
    expect(meshCount).toBeGreaterThan(copies.length * 3); // real models, not single boxes
    // the real machines keep their ids and stay the only pick targets
    for (const id of ["CNV-01", "CNC-01", "INSP-01", "CNV-02"]) {
      const p = engine.screenPosition(id);
      if (p === null) throw new Error(id);
      expect(engine.pickAt(p.x, p.y), id).toEqual({ kind: "machine", id });
    }
    engine.setDecor(false);
    expect(engine.scene.getObjectByName("factory-props")?.visible).toBe(false); // the props chip hides the lines too
    engine.dispose();
    const after = engine.resourceCounts();
    expect([after.geometries, after.materials, after.textures, after.other]).toEqual([0, 0, 0, 0]);
  });
});

describe("line details", () => {
  it("one control pedestal (blank panel) and one cable drop per machine, behind the line; fence behind them", () => {
    const { hall } = build();
    const details = hall.props.getObjectByName("factory-line-details");
    expect(details).toBeDefined();
    const pedestals = instancesOf(hall.props, "factory-pedestals");
    expect(pedestals.length).toBe(LAYOUT.machines.size);
    expect(instancesOf(hall.props, "factory-pedestal-panels").length).toBe(LAYOUT.machines.size);
    for (const [, , z] of pedestals) expect(z ?? 0).toBeLessThan(BOUNDS.minZ);
    const rails = instancesOf(hall.props, "factory-fence-rails");
    expect(rails.length).toBeGreaterThan(0);
    const pedZ = Math.min(...pedestals.map(([, , z]) => z ?? 0));
    for (const [, , z] of rails) expect(z ?? 0).toBeLessThan(pedZ);
  });
});

describe("engine with config.scene.factory", () => {
  it("builds the hall instead of the plain floor and grid; picking is unchanged", () => {
    const t = createTestEngine({ autoStart: false, config: withFactory() });
    const { engine } = t;
    engine.loadLayout(LINE);
    engine.tick((t.clock.now = 0));
    expect(engine.scene.getObjectByName("factory-hall")).toBeDefined();
    let grids = 0;
    engine.scene.traverse((o) => {
      if (o instanceof GridHelper) grids++;
    });
    expect(grids).toBe(0);
    // every machine is still picked at its screen position, and the hall itself is never picked
    for (const id of ["CNV-01", "CNC-01", "INSP-01", "CNV-02"]) {
      const p = engine.screenPosition(id);
      if (p === null) throw new Error(id);
      expect(engine.pickAt(p.x, p.y), id).toEqual({ kind: "machine", id });
    }
    expect(engine.pickAt(2, 2)).toBeNull(); // the corner shows hall (wall or floor), never a target
    engine.dispose();
  });

  it("setDecor hides and shows the props; the choice survives a theme change (layout rebuild)", () => {
    const { engine } = createTestEngine({ autoStart: false, config: withFactory() });
    engine.loadLayout(LINE);
    const props = (): Object3D | undefined => engine.scene.getObjectByName("factory-props");
    expect(props()?.visible).toBe(true);
    engine.setDecor(false);
    expect(engine.decor).toBe(false);
    expect(props()?.visible).toBe(false);
    engine.setTheme({ floor: 0x2a2d35, background: 0x151a2c });
    expect(props()?.visible).toBe(false);
    engine.setDecor(true);
    expect(props()?.visible).toBe(true);
    engine.dispose();
  });

  it("starts from config props: false, and setDecor without a hall is harmless", () => {
    const off = createTestEngine({ autoStart: false, config: withFactory({ ...FACTORY, props: false }) });
    off.engine.loadLayout(LINE);
    expect(off.engine.decor).toBe(false);
    expect(off.engine.scene.getObjectByName("factory-props")?.visible).toBe(false);
    off.engine.dispose();
    const plain = createTestEngine({ autoStart: false });
    plain.engine.loadLayout(LINE);
    expect(() => {
      plain.engine.setDecor(false);
    }).not.toThrow();
    plain.engine.dispose();
  });

  it("frees the hall with the layout and on dispose", () => {
    const { engine } = createTestEngine({ autoStart: false, config: withFactory() });
    engine.loadLayout(LINE);
    const one = engine.resourceCounts();
    engine.loadLayout(LINE);
    engine.loadLayout(LINE);
    expect(engine.resourceCounts()).toEqual(one);
    engine.dispose();
    const after = engine.resourceCounts();
    expect([after.geometries, after.materials, after.textures, after.other]).toEqual([0, 0, 0, 0]);
  });
});

describe("the hall for a plant of three lines (ADR 0033)", () => {
  it("no grey decorative lines, an outlined area per line, the roof cut away from above", () => {
    const t = createTestEngine({ autoStart: false, config: withFactory() });
    t.engine.loadLayout(LINE_PLANT);
    t.engine.tick((t.clock.now = 0));
    expect(t.engine.scene.getObjectByName("factory-extra-lines")).toBeUndefined();
    const ceiling = t.engine.scene.getObjectByName("factory-ceiling");
    expect(ceiling).toBeDefined();
    t.engine.camera.position.set(0, 2, 30);
    t.engine.tick((t.clock.now += 16));
    expect(ceiling?.visible).toBe(true);
    t.engine.camera.position.set(0, 40, 30);
    t.engine.tick((t.clock.now += 16));
    expect(ceiling?.visible).toBe(false);
    t.engine.dispose();
  });
});
