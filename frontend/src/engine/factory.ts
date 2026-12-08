/**
 * The factory hall around the line (config.scene.factory, opt-in): a concrete floor with
 * expansion joints, yellow safety markings and a walkway, back and side walls with high windows,
 * steel columns and roof beams, hanging lamps, and a switchable group of props: pallets with crates,
 * a storage rack, cabinets, a forklift, bollards, grey decorative production lines behind the real
 * one, and details on the real line (cable tray, control pedestals, guard fence).
 *
 * Everything here is decoration: no labels, no data, never pickable, and nothing casts a shadow.
 * The decorative lines are static neutral-grey copies of the line's machine shapes: they never show
 * a state colour, never move, and carry no text, so they cannot be mistaken for machines with data.
 * Repeated parts are instanced (one draw call per kind), the textures are generated (nothing is
 * loaded), and the walls are one-sided (they face into the hall), so orbiting outside the hall
 * never hides the line. The layout is seeded: the same line always gets the same hall.
 */
import {
  Color,
  DataTexture,
  FrontSide,
  Group,
  InstancedMesh,
  Matrix4,
  Mesh,
  MeshStandardMaterial,
  Object3D,
  RepeatWrapping,
  RGBAFormat,
  SRGBColorSpace,
  type BufferGeometry,
} from "three";

import type { FactoryConfig } from "./config.ts";
import type { GeometryCache } from "./geometry/shared.ts";
import type { Bounds, LineLayout, Placement } from "./layout.ts";
import type { ResourceTracker } from "./resources.ts";

/**
 * A full machine model for a decorative line (the engine passes its own builder, so the copies
 * look like the real machines). Its materials are greyed out by the hall (greyOut).
 */
export interface GhostModel {
  root: Group;
  materials: MeshStandardMaterial[];
  /** Belt of a conveyor (local frame), for the static crates on it; null otherwise. */
  belt: { length: number; top: number } | null;
}

/** What the hall is built from: the engine's unit geometries and the layout's resource tracker. */
export interface HallContext {
  cache: GeometryCache;
  tracker: ResourceTracker;
  /**
   * Builds a full machine model for a decorative line (null: no model for this machine). Without
   * it the decorative lines are simple grey boxes.
   */
  ghost?: (placement: Placement) => GhostModel | null;
}

export interface FactoryHall {
  /** Everything (floor, markings, walls, steel, lamps, props). */
  root: Group;
  /** The switchable props (pallets, crates, rack, cabinets, forklift, bollards, extra lines, line details). */
  props: Group;
  /** The hall's floor rectangle (x0..x1, z0..z1). */
  extent: Bounds;
  /** Roof beams and hanging lamps: the engine hides them while the camera is above `ceilingY` (a cutaway). */
  ceiling: Group;
  ceilingY: number;
}

/** One placed box / plane / cylinder: centre, size (unit geometry scale) and a turn about y. */
interface Place {
  x: number;
  y: number;
  z: number;
  sx: number;
  sy: number;
  sz: number;
  rotY?: number;
  /** Turn about x (planes lie flat with -π/2). */
  rotX?: number;
}

/** Deterministic pseudo-random numbers (mulberry32): the same seed builds the same hall. */
export function seededRandom(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Wall colour: the floor colour mixed towards the background (0 = floor, 1 = background). */
export function wallColor(floor: number, background: number, tone: number): number {
  return new Color(floor).lerp(new Color(background), Math.min(1, Math.max(0, tone))).getHex();
}

/** Mix two colours in sRGB (as they look on screen): 0 = a, 1 = b; t is clamped. */
export function mixSrgb(a: number, b: number, t: number): number {
  const k = Math.min(1, Math.max(0, t));
  let out = 0;
  for (const shift of [16, 8, 0]) out |= Math.round(((a >> shift) & 0xff) * (1 - k) + ((b >> shift) & 0xff) * k) << shift;
  return out;
}

/** sRGB luminance of a colour, 0..1. */
function luminance(color: number): number {
  return (0.2126 * ((color >> 16) & 0xff) + 0.7152 * ((color >> 8) & 0xff) + 0.0722 * (color & 0xff)) / 255;
}

/**
 * Turn a machine model into a decorative copy: every material becomes a neutral grey (light parts
 * light, dark parts dark, between `dark` and `light`, then faded towards the floor by `fade`), no
 * glow; every mesh is unpickable, casts no shadow and loses its config-part tag, so nothing can
 * treat it as a real machine.
 */
export function greyOut(model: GhostModel, tone: { dark: number; light: number; floor: number; fade: number }): void {
  for (const mat of model.materials) {
    const grey = mixSrgb(mixSrgb(tone.dark, tone.light, luminance(mat.color.getHex())), tone.floor, tone.fade);
    mat.color.setHex(grey);
    mat.emissive.setHex(0x000000);
    mat.emissiveIntensity = 0;
  }
  model.root.traverse((o) => {
    o.userData.noPick = true;
    delete o.userData.part;
    if ("isMesh" in o) {
      o.castShadow = false;
      o.receiveShadow = false;
    }
  });
}

/**
 * One concrete slab as a greyscale texture (multiplied with the floor colour): fine grain, a few
 * soft blotches, and darker joint lines along two edges, so a repeat draws the expansion joints.
 */
export function makeConcreteTexture(tracker: ResourceTracker, seed: number, size = 128): DataTexture {
  const rnd = seededRandom(seed);
  // low-frequency blotches: a coarse random grid, bilinearly sampled
  const g = 8;
  const coarse = Array.from({ length: (g + 1) * (g + 1) }, () => rnd());
  const sample = (u: number, v: number): number => {
    const x = u * g;
    const y = v * g;
    const x0 = Math.floor(x);
    const y0 = Math.floor(y);
    const fx = x - x0;
    const fy = y - y0;
    const at = (i: number, j: number): number => coarse[Math.min(g, j) * (g + 1) + Math.min(g, i)] ?? 0.5;
    const top = at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx;
    const bottom = at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx;
    return top * (1 - fy) + bottom * fy;
  };
  const data = new Uint8Array(size * size * 4);
  const joint = Math.max(1, Math.round(size / 96));
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let v = 0.9 + (sample(x / size, y / size) - 0.5) * 0.12 + (rnd() - 0.5) * 0.06;
      if (x < joint || y < joint) v = 0.64; // the joint between two slabs
      const b = Math.round(Math.min(1, Math.max(0, v)) * 255);
      const i = (y * size + x) * 4;
      data[i] = b;
      data[i + 1] = b;
      data[i + 2] = b;
      data[i + 3] = 255;
    }
  }
  const tex = new DataTexture(data, size, size, RGBAFormat);
  tex.wrapS = RepeatWrapping;
  tex.wrapT = RepeatWrapping;
  tex.colorSpace = SRGBColorSpace;
  tex.needsUpdate = true;
  return tracker.track(tex);
}

/** One draw call for many copies of a unit geometry (never pickable, no shadows). */
function instanced(ctx: HallContext, geometry: BufferGeometry, material: MeshStandardMaterial, places: readonly Place[], name: string): InstancedMesh {
  const mesh = ctx.tracker.track(new InstancedMesh(geometry, material, Math.max(1, places.length)));
  const dummy = new Object3D();
  places.forEach((p, i) => {
    dummy.position.set(p.x, p.y, p.z);
    // YXZ: lay a plane flat (x) first, then turn it about the vertical (y)
    dummy.rotation.set(p.rotX ?? 0, p.rotY ?? 0, 0, "YXZ");
    dummy.scale.set(p.sx, p.sy, p.sz);
    dummy.updateMatrix();
    mesh.setMatrixAt(i, dummy.matrix);
  });
  if (places.length === 0) mesh.setMatrixAt(0, new Matrix4().makeScale(0, 0, 0));
  mesh.count = places.length;
  mesh.instanceMatrix.needsUpdate = true;
  mesh.computeBoundingSphere();
  mesh.castShadow = false;
  mesh.receiveShadow = false;
  mesh.userData.noPick = true;
  mesh.name = name;
  return mesh;
}

function material(ctx: HallContext, color: number, opts: { roughness?: number; metalness?: number; emissive?: number; emissiveIntensity?: number } = {}): MeshStandardMaterial {
  return ctx.tracker.track(
    new MeshStandardMaterial({
      color,
      roughness: opts.roughness ?? 0.85,
      metalness: opts.metalness ?? 0,
      emissive: opts.emissive ?? 0x000000,
      emissiveIntensity: opts.emissiveIntensity ?? 1,
      side: FrontSide,
    }),
  );
}

/** A flat strip on the floor (a plane laid down), from (x0, z0) to (x1, z1), `w` wide. */
function strip(x0: number, z0: number, x1: number, z1: number, w: number, y = 0.004): Place {
  const len = Math.hypot(x1 - x0, z1 - z0);
  return { x: (x0 + x1) / 2, y, z: (z0 + z1) / 2, sx: len, sy: w, sz: 1, rotX: -Math.PI / 2, rotY: -Math.atan2(z1 - z0, x1 - x0) };
}

/** Dashed strip: dashes of `dash` with `gap` between, along a straight line. */
function dashed(x0: number, z0: number, x1: number, z1: number, w: number, dash: number, gap: number): Place[] {
  const len = Math.hypot(x1 - x0, z1 - z0);
  const ux = (x1 - x0) / len;
  const uz = (z1 - z0) / len;
  const out: Place[] = [];
  for (let s = 0; s + dash <= len; s += dash + gap) out.push(strip(x0 + ux * s, z0 + uz * s, x0 + ux * (s + dash), z0 + uz * (s + dash), w));
  return out;
}

/** World-space half extents of a placement's footprint (its rotation taken into account). */
function halfExtents(p: Placement): { hx: number; hz: number } {
  const c = Math.abs(Math.cos(p.rotationY));
  const s = Math.abs(Math.sin(p.rotationY));
  const { length: L, width: Wd } = p.footprint;
  return { hx: (c * L + s * Wd) / 2, hz: (s * L + c * Wd) / 2 };
}

/**
 * The simplified shape of one machine kind in its own frame (x along the flow, y up, centred on the
 * footprint): `body` parts take the light grey, `base` parts the darker one. Shapes only: no belt,
 * no spindle, no lamp, nothing that could show a state.
 */
function ghostShape(kind: string, length: number, width: number): { body: Place[]; base: Place[] } {
  const L = length;
  const W = width;
  if (kind === "CONVEYOR") {
    const h = 0.85;
    const legs: Place[] = [];
    for (const lx of [-L / 2 + 0.2, 0, L / 2 - 0.2]) for (const lz of [-W * 0.32, W * 0.32]) legs.push({ x: lx, y: h / 2, z: lz, sx: 0.08, sy: h, sz: 0.08 });
    return { body: [{ x: 0, y: h, z: 0, sx: L, sy: 0.12, sz: W * 0.72 }], base: legs };
  }
  if (kind === "CNC")
    return {
      body: [{ x: 0, y: 0.5 + 0.8, z: 0, sx: L * 0.9, sy: 1.6, sz: W * 0.88 }],
      base: [{ x: 0, y: 0.25, z: 0, sx: L, sy: 0.5, sz: W }],
    };
  if (kind === "INSPECTION")
    return {
      body: [
        { x: 0, y: 0.35, z: 0, sx: L * 0.9, sy: 0.7, sz: W * 0.8 },
        { x: 0, y: 2.1, z: 0, sx: 0.14, sy: 0.14, sz: W * 0.9 },
      ],
      base: [
        { x: 0, y: 1.05, z: -W * 0.42, sx: 0.12, sy: 2.1, sz: 0.12 },
        { x: 0, y: 1.05, z: W * 0.42, sx: 0.12, sy: 2.1, sz: 0.12 },
      ],
    };
  return { body: [{ x: 0, y: 0.6, z: 0, sx: L * 0.9, sy: 1.2, sz: W * 0.9 }], base: [] };
}

/** A part from a placement's own frame into the world, moved back by `dz`. */
function toWorld(p: Placement, part: Place, dz: number): Place {
  const c = Math.cos(p.rotationY);
  const s = Math.sin(p.rotationY);
  return { ...part, x: p.x + part.x * c + part.z * s, z: p.z - part.x * s + part.z * c + dz, rotY: p.rotationY + (part.rotY ?? 0) };
}

/**
 * Build the hall around the line's footprint. `floor` and `background` are the theme colours (the
 * walls are mixed from them, so the hall follows the light / dark theme).
 */
export function buildFactoryHall(
  ctx: HallContext,
  line: Pick<LineLayout, "bounds" | "machines"> & { lines?: readonly { bounds: Bounds }[] },
  cfg: FactoryConfig,
  theme: { floor: number; background: number },
): FactoryHall {
  const { bounds } = line;
  const placements = [...line.machines.values()];
  const root = new Group();
  root.name = "factory-hall";
  root.userData.noPick = true;
  const props = new Group();
  props.name = "factory-props";
  props.visible = cfg.props;
  const c = cfg.colors;
  const { box, plane, cylinder } = ctx.cache;
  const rnd = seededRandom(cfg.seed);

  const x0 = bounds.minX - cfg.margin.side;
  const x1 = bounds.maxX + cfg.margin.side;
  // the decorative lines stand behind the real one, each moved back by the line's depth plus the gap
  const lineShift = bounds.maxZ - bounds.minZ + cfg.extraLines.gap;
  const extraCount = Math.max(0, Math.floor(cfg.extraLines.count));
  const z0 = bounds.minZ - extraCount * lineShift - cfg.margin.back;
  const z1 = bounds.maxZ + cfg.margin.front;
  const W = x1 - x0;
  const D = z1 - z0;
  const H = cfg.wallHeight;
  const cx = (x0 + x1) / 2;
  const cz = (z0 + z1) / 2;

  // ---------------------------------------------------------------- floor: concrete slabs
  const concrete = makeConcreteTexture(ctx.tracker, cfg.seed);
  concrete.repeat.set(W / cfg.slab, D / cfg.slab);
  const floorMat = material(ctx, theme.floor, { roughness: 0.92 });
  floorMat.map = concrete;
  const floor = new Mesh(plane, floorMat);
  floor.name = "factory-floor";
  floor.rotation.x = -Math.PI / 2;
  floor.scale.set(W, D, 1);
  floor.position.set(cx, 0, cz);
  floor.receiveShadow = true;
  floor.userData.noPick = true;
  root.add(floor);

  // ---------------------------------------------------------------- safety markings and walkway
  const m = cfg.markingInset;
  const rx0 = bounds.minX - m;
  const rx1 = bounds.maxX + m;
  const rz0 = bounds.minZ - m;
  const rz1 = bounds.maxZ + m;
  const lw = cfg.lineWidth;
  // a plant of several lines (ADR 0033): each line gets its own outlined floor area, a walkway runs
  // between neighbouring lines, and the start of each row is left free for the line's sign
  const areas = (line.lines ?? []).length > 1 ? (line.lines ?? []).map((l) => l.bounds) : [bounds];
  const plant = areas.length > 1;
  const yellow: Place[] = [];
  for (const a of areas) {
    const ax0 = a.minX - m;
    const ax1 = a.maxX + m;
    const az0 = a.minZ - m;
    const az1 = a.maxZ + m;
    yellow.push(strip(ax0, az0, ax1, az0, lw), strip(ax0, az1, ax1, az1, lw), strip(ax0, az0, ax0, az1, lw), strip(ax1, az0, ax1, az1, lw));
    // hatched keep-clear bands at the ends of the line (diagonal yellow bars); a plant's row start holds its sign
    for (const ex of plant ? [ax1 + 0.2] : [ax0 - 1.4, ax1 + 0.2]) {
      for (let k = 0; k < 6; k++) {
        const z = az0 + ((az1 - az0) * (k + 0.5)) / 6;
        yellow.push(strip(ex, z - 0.25, ex + 1.2, z + 0.25, lw * 1.4));
      }
      yellow.push(strip(ex, az0, ex + 1.2, az0, lw), strip(ex, az1, ex + 1.2, az1, lw));
    }
  }
  const walkZ0 = rz1 + cfg.walkway.offset;
  const walkZ1 = walkZ0 + cfg.walkway.width;
  const walkway: Place[] = [
    strip(x0 + 0.6, walkZ0, x1 - 0.6, walkZ0, lw),
    strip(x0 + 0.6, walkZ1, x1 - 0.6, walkZ1, lw),
    ...dashed(x0 + 1, (walkZ0 + walkZ1) / 2, x1 - 1, (walkZ0 + walkZ1) / 2, lw * 0.8, 0.9, 0.7),
  ];
  // walkways between neighbouring lines, centred in the free floor between their outlines
  const byDepth = [...areas].sort((a, b) => b.maxZ - a.maxZ);
  for (let k = 1; k < byDepth.length; k++) {
    const front = byDepth[k - 1];
    const back = byDepth[k];
    if (front === undefined || back === undefined) continue;
    const mid = (front.minZ - m + back.maxZ + m) / 2;
    const half = Math.min(cfg.walkway.width / 2, (front.minZ - back.maxZ - 2 * m) / 2 - 0.3);
    if (half <= 0) continue;
    walkway.push(
      strip(x0 + 0.6, mid - half, x1 - 0.6, mid - half, lw),
      strip(x0 + 0.6, mid + half, x1 - 0.6, mid + half, lw),
      ...dashed(x0 + 1, mid, x1 - 1, mid, lw * 0.8, 0.9, 0.7),
    );
  }
  root.add(
    instanced(ctx, plane, material(ctx, c.safety, { roughness: 0.6 }), yellow, "factory-markings"),
    instanced(ctx, plane, material(ctx, c.walkway, { roughness: 0.6 }), walkway, "factory-walkway"),
  );

  // ---------------------------------------------------------------- walls (one-sided, facing in)
  const wall = wallColor(theme.floor, theme.background, cfg.wallTone);
  const dado = new Color(wall).multiplyScalar(0.78).getHex();
  const dh = cfg.dadoHeight;
  const walls: Place[] = [
    { x: cx, y: H / 2, z: z0, sx: W, sy: H, sz: 1 },
    { x: x0, y: H / 2, z: cz, sx: D, sy: H, sz: 1, rotY: Math.PI / 2 },
    { x: x1, y: H / 2, z: cz, sx: D, sy: H, sz: 1, rotY: -Math.PI / 2 },
  ];
  const dados: Place[] = [
    { x: cx, y: dh / 2, z: z0 + 0.01, sx: W, sy: dh, sz: 1 },
    { x: x0 + 0.01, y: dh / 2, z: cz, sx: D, sy: dh, sz: 1, rotY: Math.PI / 2 },
    { x: x1 - 0.01, y: dh / 2, z: cz, sx: D, sy: dh, sz: 1, rotY: -Math.PI / 2 },
  ];
  // high window bands between the columns
  const bay = cfg.bayWidth;
  const wy = cfg.windows.bottom + cfg.windows.height / 2;
  const windows: Place[] = [];
  const backBays = Math.max(1, Math.round(W / bay));
  for (let k = 0; k < backBays; k++) windows.push({ x: x0 + (W * (k + 0.5)) / backBays, y: wy, z: z0 + 0.02, sx: (W / backBays) * 0.72, sy: cfg.windows.height, sz: 1 });
  const sideBays = Math.max(1, Math.round(D / bay));
  for (let k = 0; k < sideBays; k++) {
    const z = z0 + (D * (k + 0.5)) / sideBays;
    const w = (D / sideBays) * 0.72;
    windows.push({ x: x0 + 0.02, y: wy, z, sx: w, sy: cfg.windows.height, sz: 1, rotY: Math.PI / 2 });
    windows.push({ x: x1 - 0.02, y: wy, z, sx: w, sy: cfg.windows.height, sz: 1, rotY: -Math.PI / 2 });
  }
  root.add(
    instanced(ctx, plane, material(ctx, wall, { roughness: 0.95 }), walls, "factory-walls"),
    instanced(ctx, plane, material(ctx, dado, { roughness: 0.95 }), dados, "factory-dado"),
    instanced(ctx, plane, material(ctx, c.window, { roughness: 0.2, emissive: c.window, emissiveIntensity: cfg.windows.glow }), windows, "factory-windows"),
  );

  // ---------------------------------------------------------------- steel: columns and roof beams
  const cs = cfg.columnSize;
  const columns: Place[] = [];
  for (let k = 0; k <= backBays; k++) columns.push({ x: x0 + (W * k) / backBays, y: H / 2, z: z0 + cs / 2 + 0.02, sx: cs, sy: H, sz: cs });
  for (let k = 1; k <= sideBays; k++) {
    const z = z0 + (D * k) / sideBays;
    columns.push({ x: x0 + cs / 2 + 0.02, y: H / 2, z, sx: cs, sy: H, sz: cs });
    columns.push({ x: x1 - cs / 2 - 0.02, y: H / 2, z, sx: cs, sy: H, sz: cs });
  }
  const beams: Place[] = [{ x: cx, y: H - 0.2, z: z0 + cs, sx: W, sy: 0.4, sz: 0.25 }];
  for (let k = 0; k <= backBays; k++) beams.push({ x: x0 + (W * k) / backBays, y: H - 0.2, z: cz, sx: 0.25, sy: 0.4, sz: D });
  const steel = material(ctx, c.steel, { roughness: 0.5, metalness: 0.55 });
  const ceiling = new Group();
  ceiling.name = "factory-ceiling";
  root.add(instanced(ctx, box, steel, columns, "factory-columns"), ceiling);
  ceiling.add(instanced(ctx, box, steel, beams, "factory-beams"));

  // ---------------------------------------------------------------- hanging lamps over the line
  const lampY = H - cfg.lamps.drop;
  const shades: Place[] = [];
  const glows: Place[] = [];
  const cables: Place[] = [];
  // a plant: one lamp row straight over each line, so no lamp hangs between the camera and a line
  const lampRows = plant ? areas.map((a) => (a.minZ + a.maxZ) / 2) : [bounds.minZ - 0.5, bounds.maxZ + 0.5];
  for (let k = 1; k <= extraCount; k++) lampRows.push((bounds.minZ + bounds.maxZ) / 2 - k * lineShift);
  const lampCols = Math.max(2, Math.round((bounds.maxX - bounds.minX) / cfg.lamps.spacing) + 1);
  for (const z of lampRows)
    for (let k = 0; k < lampCols; k++) {
      const x = bounds.minX + ((bounds.maxX - bounds.minX) * k) / (lampCols - 1);
      shades.push({ x, y: lampY, z, sx: 0.7, sy: 0.22, sz: 0.7 });
      glows.push({ x, y: lampY - 0.12, z, sx: 0.56, sy: 0.02, sz: 0.56 });
      cables.push({ x, y: (lampY + H - 0.4) / 2, z, sx: 0.02, sy: H - 0.4 - lampY, sz: 0.02 });
    }
  ceiling.add(
    instanced(ctx, cylinder, material(ctx, c.steel, { roughness: 0.4, metalness: 0.6 }), shades, "factory-lamp-shades"),
    instanced(ctx, cylinder, material(ctx, c.lamp, { roughness: 0.3, emissive: c.lamp, emissiveIntensity: cfg.lamps.glow }), glows, "factory-lamp-glow"),
    instanced(ctx, box, steel, cables, "factory-lamp-cables"),
  );

  // ---------------------------------------------------------------- props (switchable)
  const pallets: Place[] = [];
  const crates: Place[] = [];
  const stack = (px: number, pz: number, rotY: number): void => {
    pallets.push({ x: px, y: 0.07, z: pz, sx: 1.2, sy: 0.14, sz: 1.0, rotY });
    const layers = 1 + Math.floor(rnd() * 3);
    for (let l = 0; l < layers; l++)
      for (let i = 0; i < 2; i++)
        for (let j = 0; j < 2; j++) {
          if (l === layers - 1 && rnd() < 0.3) continue; // an incomplete top layer
          const s = 0.5 + rnd() * 0.04;
          const ox = (i - 0.5) * 0.56;
          const oz = (j - 0.5) * 0.46;
          const cr = Math.cos(rotY);
          const sr = Math.sin(rotY);
          crates.push({ x: px + ox * cr + oz * sr, y: 0.14 + s / 2 + l * 0.52, z: pz - ox * sr + oz * cr, sx: s, sy: s, sz: s * 0.9, rotY: rotY + (rnd() - 0.5) * 0.08 });
        }
  };
  // pallet stacks along the back wall, between the columns
  const backZ = z0 + 1.6;
  for (let k = 0; k < backBays; k++) {
    if (rnd() < 0.25) continue;
    const bx = x0 + (W * (k + 0.5)) / backBays;
    stack(bx - 0.75, backZ, 0);
    if (rnd() < 0.6) stack(bx + 0.75, backZ, 0);
  }
  // a storage rack along the left wall: uprights, three shelves, crates on the shelves
  const uprights: Place[] = [];
  const shelves: Place[] = [];
  const rackX = x0 + 1.2;
  const rackZ0 = Math.max(z0 + 3.5, bounds.minZ - 2);
  const rackZ1 = Math.min(z1 - 2, bounds.maxZ + 3);
  const rackLen = rackZ1 - rackZ0;
  if (rackLen > 2) {
    const sections = Math.max(1, Math.floor(rackLen / 2.6));
    const sl = rackLen / sections;
    for (let s = 0; s <= sections; s++)
      for (const dx of [-0.5, 0.5]) uprights.push({ x: rackX + dx, y: 1.6, z: rackZ0 + s * sl, sx: 0.08, sy: 3.2, sz: 0.08 });
    for (const h of [0.25, 1.3, 2.35]) {
      shelves.push({ x: rackX, y: h, z: (rackZ0 + rackZ1) / 2, sx: 1.1, sy: 0.06, sz: rackLen });
      for (let s = 0; s < sections; s++)
        for (let q = 0; q < 3; q++) {
          if (rnd() < 0.3) continue;
          const sz = 0.48 + rnd() * 0.12;
          crates.push({ x: rackX + (rnd() - 0.5) * 0.2, y: h + 0.03 + sz / 2, z: rackZ0 + s * sl + (sl * (q + 0.5)) / 3, sx: 0.7, sy: sz, sz: 0.6 });
        }
    }
  }
  // bollards at the corners of the marked line area
  const bollards: Place[] = [];
  for (const bx of [rx0 - 0.5, rx1 + 0.5]) for (const bz of [rz0 - 0.5, rz1 + 0.5]) bollards.push({ x: bx, y: 0.5, z: bz, sx: 0.16, sy: 1.0, sz: 0.16 });
  props.add(
    instanced(ctx, box, material(ctx, c.wood, { roughness: 0.9 }), pallets, "factory-pallets"),
    instanced(ctx, box, material(ctx, c.crate, { roughness: 0.8 }), crates, "factory-crates"),
    instanced(ctx, box, material(ctx, c.rack, { roughness: 0.5, metalness: 0.4 }), uprights, "factory-rack-uprights"),
    instanced(ctx, box, material(ctx, c.rackShelf, { roughness: 0.6, metalness: 0.3 }), shelves, "factory-rack-shelves"),
    instanced(ctx, cylinder, material(ctx, c.safety, { roughness: 0.5 }), bollards, "factory-bollards"),
  );

  // a cabinet against the right wall (a plain box: no screen, no text that could read as data)
  const cabMat = material(ctx, c.cabinet, { roughness: 0.6, metalness: 0.3 });
  const cabinets: Place[] = [];
  for (let k = 0; k < 3; k++) cabinets.push({ x: x1 - 0.45, y: 1.0, z: bounds.minZ - 1 + k * 0.85, sx: 0.6, sy: 2.0, sz: 0.8 });
  props.add(instanced(ctx, box, cabMat, cabinets, "factory-cabinets"));

  // a parked forklift near the front right corner
  const fork = new Group();
  fork.name = "factory-forklift";
  const fBody = material(ctx, c.forklift, { roughness: 0.55, metalness: 0.2 });
  const fDark = material(ctx, c.steel, { roughness: 0.6, metalness: 0.5 });
  const part = (mat: MeshStandardMaterial, geometry: BufferGeometry, p: Place): void => {
    const mesh = new Mesh(geometry, mat);
    mesh.position.set(p.x, p.y, p.z);
    mesh.rotation.set(p.rotX ?? 0, p.rotY ?? 0, 0);
    mesh.scale.set(p.sx, p.sy, p.sz);
    mesh.userData.noPick = true;
    fork.add(mesh);
  };
  part(fBody, box, { x: 0, y: 0.55, z: 0, sx: 1.0, sy: 0.7, sz: 1.6 });
  part(fBody, box, { x: 0, y: 1.05, z: 0.35, sx: 0.9, sy: 0.3, sz: 0.7 });
  part(fDark, box, { x: 0, y: 1.6, z: -0.05, sx: 0.06, sy: 1.0, sz: 0.06 }); // roof posts
  part(fDark, box, { x: 0, y: 2.1, z: 0.2, sx: 0.95, sy: 0.05, sz: 0.9 });
  part(fDark, box, { x: 0, y: 1.2, z: -0.9, sx: 0.8, sy: 2.2, sz: 0.1 }); // mast
  for (const dx of [-0.25, 0.25]) part(fDark, box, { x: dx, y: 0.08, z: -1.35, sx: 0.1, sy: 0.05, sz: 0.9 }); // forks
  for (const dx of [-0.52, 0.52]) for (const dz of [-0.5, 0.5]) part(fDark, cylinder, { x: dx, y: 0.25, z: dz, sx: 0.5, sy: 0.18, sz: 0.5 });
  for (const w of fork.children.slice(-4)) w.rotation.z = Math.PI / 2; // wheels: cylinder axis along x
  fork.position.set(x1 - 2.6, 0, z1 - 1.8);
  fork.rotation.y = 0.6;
  props.add(fork);

  // ---------------------------------------------------------------- decorative extra lines (switchable)
  const ghostBody: Place[] = [];
  const ghostBase: Place[] = [];
  const ghostOutline: Place[] = [];
  const ghostModels: Group[] = [];
  const ghostCrates: Place[] = [];
  const tone = { dark: c.ghostDark, light: c.ghost, floor: theme.floor, fade: cfg.extraLines.fade };
  for (let k = 1; k <= extraCount; k++) {
    const dz = -k * lineShift;
    for (const p of placements) {
      const model = ctx.ghost?.(p) ?? null;
      if (model !== null) {
        // the real machine's model, greyed out and static (nothing ever animates it)
        greyOut(model, tone);
        model.root.name = `factory-extra-${p.id}-${String(k)}`;
        model.root.position.set(p.x, p.y, p.z + dz);
        model.root.rotation.y = p.rotationY;
        ghostModels.push(model.root);
        if (model.belt !== null) {
          // a few parts resting on the belt, so the copy reads as a production line (never moving)
          const size = 0.26;
          const n = Math.max(1, Math.floor(model.belt.length / 0.9));
          for (let i = 0; i < n; i++) {
            if (rnd() < 0.35) continue;
            const lx = -model.belt.length / 2 + (model.belt.length * (i + 0.5)) / n;
            ghostCrates.push(toWorld(p, { x: lx, y: model.belt.top + size / 2, z: 0, sx: size, sy: size, sz: size }, dz));
          }
        }
        continue;
      }
      const shape = ghostShape(p.kind, p.footprint.length, p.footprint.width);
      for (const part of shape.body) ghostBody.push(toWorld(p, part, dz));
      for (const part of shape.base) ghostBase.push(toWorld(p, part, dz));
    }
    // a plain walkway-coloured outline on the floor (no hatching: only the real line has a keep-clear zone)
    const oz0 = rz0 + dz;
    const oz1 = rz1 + dz;
    ghostOutline.push(strip(rx0, oz0, rx1, oz0, lw), strip(rx0, oz1, rx1, oz1, lw), strip(rx0, oz0, rx0, oz1, lw), strip(rx1, oz0, rx1, oz1, lw));
  }
  if (extraCount > 0) {
    const fade = (color: number): number => mixSrgb(color, theme.floor, cfg.extraLines.fade);
    const lines = new Group();
    lines.name = "factory-extra-lines";
    lines.userData.noPick = true;
    lines.add(instanced(ctx, plane, material(ctx, fade(c.walkway), { roughness: 0.6 }), ghostOutline, "factory-extra-outline"), ...ghostModels);
    if (ghostBody.length > 0)
      lines.add(
        instanced(ctx, box, material(ctx, fade(c.ghost), { roughness: 0.9 }), ghostBody, "factory-extra-body"),
        instanced(ctx, box, material(ctx, fade(c.ghostDark), { roughness: 0.9 }), ghostBase, "factory-extra-base"),
      );
    if (ghostCrates.length > 0) lines.add(instanced(ctx, box, material(ctx, fade(c.crate), { roughness: 0.85 }), ghostCrates, "factory-extra-crates"));
    props.add(lines);
  }

  // ---------------------------------------------------------------- details on the real line (switchable)
  const d = cfg.details;
  const pedestals: Place[] = [];
  const panels: Place[] = [];
  const tray: Place[] = [];
  const drops: Place[] = [];
  const posts: Place[] = [];
  const rails: Place[] = [];
  // one row per layout row and depth: the lines of a plant all have a row 0, at different depths
  const rows = new Map<string, Placement[]>();
  for (const p of placements) {
    const key = `${String(p.row)}@${p.z.toFixed(2)}`;
    rows.set(key, [...(rows.get(key) ?? []), p]);
  }
  for (const row of rows.values()) {
    let minX = Infinity;
    let maxX = -Infinity;
    let minZ = Infinity;
    for (const p of row) {
      const { hx, hz } = halfExtents(p);
      minX = Math.min(minX, p.x - hx);
      maxX = Math.max(maxX, p.x + hx);
      minZ = Math.min(minZ, p.z - hz);
    }
    // one pedestal behind every machine, all in a straight row; the tray runs above them
    const pz = minZ - d.pedestalGap;
    for (const p of row) {
      pedestals.push({ x: p.x, y: 0.6, z: pz, sx: 0.36, sy: 1.2, sz: 0.3 });
      panels.push({ x: p.x, y: 0.95, z: pz + 0.152, sx: 0.28, sy: 0.32, sz: 1 }); // blank front panel
      drops.push({ x: p.x, y: (1.2 + d.trayHeight) / 2, z: pz - 0.1, sx: 0.05, sy: d.trayHeight - 1.2, sz: 0.05 });
    }
    tray.push({ x: (minX + maxX) / 2, y: d.trayHeight, z: pz - 0.1, sx: maxX - minX + 1, sy: 0.08, sz: 0.4 });
    const hangers = Math.max(1, Math.round((maxX - minX) / cfg.lamps.spacing));
    for (let i = 0; i <= hangers; i++)
      drops.push({ x: minX + ((maxX - minX) * i) / hangers, y: (d.trayHeight + H - 0.4) / 2, z: pz - 0.1, sx: 0.03, sy: H - 0.4 - d.trayHeight, sz: 0.03 }); // hangers
    // a low guard fence behind the pedestals: posts and two rails
    const fz = pz - d.fenceGap;
    const fx0 = minX - 0.5;
    const fx1 = maxX + 0.5;
    const n = Math.max(1, Math.round((fx1 - fx0) / d.postSpacing));
    for (let i = 0; i <= n; i++) posts.push({ x: fx0 + ((fx1 - fx0) * i) / n, y: d.fenceHeight / 2, z: fz, sx: 0.06, sy: d.fenceHeight, sz: 0.06 });
    for (const h of [d.fenceHeight * 0.5, d.fenceHeight]) rails.push({ x: (fx0 + fx1) / 2, y: h, z: fz, sx: fx1 - fx0, sy: 0.05, sz: 0.04 });
  }
  const detailGroup = new Group();
  detailGroup.name = "factory-line-details";
  detailGroup.add(
    instanced(ctx, box, material(ctx, c.pedestal, { roughness: 0.6, metalness: 0.3 }), pedestals, "factory-pedestals"),
    instanced(ctx, plane, material(ctx, c.panel, { roughness: 0.4 }), panels, "factory-pedestal-panels"),
    instanced(ctx, box, steel, [...tray, ...drops, ...posts], "factory-tray-and-posts"),
    instanced(ctx, box, material(ctx, c.safety, { roughness: 0.5 }), rails, "factory-fence-rails"),
  );
  props.add(detailGroup);

  root.add(props);
  return { root, props, extent: { minX: x0, maxX: x1, minZ: z0, maxZ: z1 }, ceiling, ceilingY: lampY - 0.4 };
}
