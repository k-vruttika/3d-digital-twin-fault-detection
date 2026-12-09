/**
 * TwinEngine: the framework-agnostic 3D digital twin of the line (Three.js, no React; ADR 0016).
 *
 * Feed it a layout (`GET /line`) and live data (WS snapshot and messages, or a replay) and it
 * renders every machine's state. All data is applied through the public methods below; the
 * engine never talks to the network itself (see api/bind.ts).
 *
 * Renderer, controls, label textures, clocks and the frame loop are injectable, so the engine
 * runs headless in tests.
 */
import {
  Color,
  DirectionalLight,
  Fog,
  GridHelper,
  Group,
  HemisphereLight,
  Mesh,
  MeshBasicMaterial,
  MeshStandardMaterial,
  PCFShadowMap,
  PerspectiveCamera,
  PMREMGenerator,
  Raycaster,
  Scene,
  Vector2,
  Vector3,
  ACESFilmicToneMapping,
  WebGLRenderer,
  type Camera,
  type Object3D,
  type Texture,
} from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";

import type {
  Alert,
  DataQualityReport,
  LineMachine,
  LineResponse,
  LineViewModel,
  MachineState,
  MachineView,
  Prediction,
  Reading,
  RootCauseView,
  StateChange,
} from "../api/types.ts";
import { DEFAULT_CONFIG, type VisualConfig } from "./config.ts";
import { buildMachine } from "./geometry/machines.ts";
import { buildTransfer } from "./geometry/transfer.ts";
import { GeometryCache, makeBeltTexture, type BuildContext } from "./geometry/shared.ts";
import { BufferModel } from "./buffers.ts";
import { buildFactoryHall, type FactoryHall, type GhostModel } from "./factory.ts";
import { FpsMeter } from "./fps.ts";
import { ItemFlow } from "./items.ts";
import { bufferLabelVisible, machineLabelVisible, type LabelMode } from "./labelPolicy.ts";
import { canvasLabelFactory, type LabelTextureFactory } from "./labels.ts";
import { computeLayout, footprintOf, type Bounds, type LineLayout, type Placement } from "./layout.ts";
import { MachineModel } from "./machineModel.ts";
import { pickTarget, type PickTarget } from "./picking.ts";
import { ListenerRegistry, ResourceTracker } from "./resources.ts";
import { bufferTooltip, machineTooltip, type TooltipModel } from "./tooltip.ts";
import { TooltipView } from "./tooltipView.ts";
import { animationRate, bufferStatus, machineVisual, stateLabel, type VisualInput } from "./visuals.ts";

export type EngineMode = "live" | "replay";
export type { LabelMode } from "./labelPolicy.ts";

/** Scene colours the host page may change (light / dark theme). */
export interface EngineTheme {
  background: number;
  replayBackground: number;
  floor: number;
  grid: number;
}

/** Pixels of the canvas covered by host UI (a HUD), per edge. */
const WAITING_STATES: readonly (MachineState | null)[] = ["STARVED", "BLOCKED"];

export interface ViewInsets {
  top: number;
  right: number;
  bottom: number;
  left: number;
}

export interface SelectEvent {
  machineId: string | null;
}

/** A line plaque was clicked (a plant of several lines); the camera flies to that line. */
export interface LineEvent {
  lineId: string;
}

export interface HoverEvent {
  target: PickTarget | null;
  tooltip: TooltipModel | null;
  /** Pointer position relative to the container (px). */
  x: number;
  y: number;
}

interface EngineEvents {
  select: (e: SelectEvent) => void;
  hover: (e: HoverEvent) => void;
  line: (e: LineEvent) => void;
}

interface Framing {
  target: Vector3;
  position: Vector3;
}

export interface RendererLike {
  readonly domElement: HTMLElement;
  shadowMap: { enabled: boolean };
  setSize(width: number, height: number, updateStyle?: boolean): void;
  setPixelRatio(ratio: number): void;
  setClearColor?(color: number): void;
  render(scene: Scene, camera: Camera): void;
  dispose(): void;
  forceContextLoss?(): void;
}

export interface ControlsLike {
  target: Vector3;
  enabled: boolean;
  update(): unknown;
  dispose(): void;
}

export interface TwinEngineOptions {
  config?: VisualConfig;
  createRenderer?: () => RendererLike;
  createControls?: (camera: PerspectiveCamera, domElement: HTMLElement) => ControlsLike;
  /** null disables labels entirely; default draws them on a canvas. */
  labelTextureFactory?: LabelTextureFactory | null;
  /** Built-in DOM tooltip on hover (default true). */
  tooltip?: boolean;
  /** FPS counter overlay (default false). */
  fps?: boolean;
  /** Frame clock in ms (default performance.now). */
  now?: () => number;
  /** Wall clock in ms for reading ages (default Date.now). */
  wallClock?: () => number;
  requestFrame?: (cb: (t: number) => void) => number;
  cancelFrame?: (id: number) => void;
  /**
   * Builds the reflection map for config.scene.environment (default: three's RoomEnvironment
   * through PMREMGenerator, only on a real WebGLRenderer; null = no reflections).
   */
  createEnvironment?: (renderer: RendererLike) => Texture | null;
  /** Start the frame loop immediately (default true). */
  autoStart?: boolean;
  devicePixelRatio?: number;
}

/** Anything snapshot-shaped: the WS snapshot or a /replay LineState. */
export interface SnapshotLike {
  machines?: Record<string, MachineView>;
  line?: LineViewModel | null;
  dataQuality?: Record<string, DataQualityReport>;
  alerts?: Alert[];
  predictions?: Record<string, Record<string, Prediction>>;
}

interface MachineData {
  cfg: LineMachine;
  state: MachineState | null;
  reason: string | null;
  reading: Reading | null;
  dataQuality: DataQualityReport | null;
  alerts: Map<string, Alert>;
  predictions: Map<string, Prediction>;
  rootCause: RootCauseView | null;
  unusualHeld: boolean;
}

const MAX_DT = 0.1;
const NO_ITEMS: readonly (MachineState | null)[] = [null, "STARVED", "STALE", "OFFLINE"];

export class TwinEngine {
  readonly scene = new Scene();
  readonly camera: PerspectiveCamera;
  readonly cfg: VisualConfig;

  private readonly container: HTMLElement;
  private readonly renderer: RendererLike;
  private readonly controls: ControlsLike;
  private readonly labelFactory: LabelTextureFactory | null;
  private readonly now: () => number;
  private readonly wallClock: () => number;
  private readonly requestFrame: ((cb: (t: number) => void) => number) | null;
  private readonly cancelFrame: ((id: number) => void) | null;

  private readonly shared = new ResourceTracker();
  private layoutTracker = new ResourceTracker();
  private readonly listeners = new ListenerRegistry();
  private readonly events: { [K in keyof EngineEvents]: Set<EngineEvents[K]> } = {
    select: new Set(),
    hover: new Set(),
    line: new Set(),
  };
  private readonly cache: GeometryCache;
  private readonly beltTexture;
  /** sun = the shadow-casting key light; extra = fill and rim of the optional rig (config.scene.lighting) */
  private readonly lights: { hemi: HemisphereLight; sun: DirectionalLight; extra: DirectionalLight[] };
  private readonly raycaster = new Raycaster();
  private readonly tooltipView: TooltipView | null;
  private readonly fpsMeter: FpsMeter | null;

  private line: LineResponse | null = null;
  private layout: LineLayout | null = null;
  private world = new Group();
  private readonly machines = new Map<string, MachineModel>();
  private readonly buffers = new Map<string, BufferModel>();
  private items: ItemFlow | null = null;
  private readonly data = new Map<string, MachineData>();
  private readonly dirty = new Set<string>();
  private pickables: Object3D[] = [];
  /** The factory hall of the current layout (config.scene.factory), or null. */
  private hall: FactoryHall | null = null;
  /** Factory props on or off (setDecor); starts from config.scene.factory.props. */
  private decorOn = true;
  private modeValue: EngineMode = "live";
  private labelModeValue: LabelMode = "auto";
  private theme: EngineTheme;
  /** Canvas edges covered by host UI; null = none (the original full-canvas framing). */
  private insets: ViewInsets | null = null;
  /** Camera distance of the last framing (frame()); scales the optional fog. */
  private framingDistance = 20;
  /** The production line the camera frames (null: the whole plant / the one line). */
  private focusLineId: string | null = null;
  /** A running camera flight (frameLine), advanced by tick(). */
  private flight: { from: Framing; to: Framing; t: number } | null = null;
  private connected = true;
  private selectedId: string | null = null;
  private hovered: PickTarget | null = null;
  private pointer: { x: number; y: number } | null = null;
  private frameId: number | null = null;
  private lastFrame: number | null = null;
  private disposed = false;

  constructor(container: HTMLElement, opts: TwinEngineOptions = {}) {
    this.container = container;
    this.cfg = opts.config ?? DEFAULT_CONFIG;
    this.decorOn = this.cfg.scene?.factory?.props ?? true;
    this.now = opts.now ?? (() => performance.now());
    this.wallClock = opts.wallClock ?? (() => Date.now());
    this.requestFrame =
      opts.requestFrame ?? (typeof requestAnimationFrame === "function" ? (cb) => requestAnimationFrame(cb) : null);
    this.cancelFrame =
      opts.cancelFrame ?? (typeof cancelAnimationFrame === "function" ? (id) => { cancelAnimationFrame(id); } : null);
    this.labelFactory = opts.labelTextureFactory === undefined ? canvasLabelFactory : opts.labelTextureFactory;

    this.renderer = (opts.createRenderer ?? defaultRenderer)();
    this.renderer.setPixelRatio(
      Math.min(opts.devicePixelRatio ?? (typeof devicePixelRatio === "number" ? devicePixelRatio : 1), this.cfg.render.maxPixelRatio),
    );
    container.appendChild(this.renderer.domElement);

    this.camera = new PerspectiveCamera(this.cfg.render.fov, 1, 0.1, 500);
    this.camera.position.set(-6, 8, 12);
    this.controls = (opts.createControls ?? defaultControls)(this.camera, this.renderer.domElement);

    const c = this.cfg.colors;
    this.theme = { background: c.background, replayBackground: c.replayBackground, floor: c.floor, grid: c.grid };
    this.scene.background = new Color(this.theme.background);
    const rig = this.cfg.scene?.lighting;
    const hemi = rig === undefined ? new HemisphereLight(0xffffff, 0x404850, 1.6) : new HemisphereLight(rig.hemi.sky, rig.hemi.ground, rig.hemi.intensity);
    const sun = rig === undefined ? new DirectionalLight(0xffffff, 2.2) : new DirectionalLight(rig.key.color, rig.key.intensity);
    sun.position.set(-8, 14, 10);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    const soft = this.cfg.scene?.softShadows;
    if (soft !== undefined) {
      // PCF with a blur radius (three removed PCFSoftShadowMap in r18x), lighter, without acne
      sun.shadow.mapSize.set(soft.mapSize, soft.mapSize);
      sun.shadow.radius = soft.radius;
      sun.shadow.intensity = soft.intensity;
      sun.shadow.bias = -0.0005;
      sun.shadow.normalBias = 0.02;
    }
    this.scene.add(hemi, sun, sun.target);
    this.shared.track(sun);
    const extra: DirectionalLight[] = [];
    for (const spec of rig === undefined ? [] : [rig.fill, rig.rim]) {
      const light = new DirectionalLight(spec.color, spec.intensity);
      this.scene.add(light, light.target);
      this.shared.track(light);
      extra.push(light);
    }
    this.lights = { hemi, sun, extra };
    const env = this.cfg.scene?.environment;
    if (env !== undefined) {
      const texture = (opts.createEnvironment ?? roomEnvironment)(this.renderer);
      if (texture !== null) {
        this.shared.track(texture);
        this.scene.environment = texture;
        this.scene.environmentIntensity = env.intensity;
      }
    }
    this.scene.add(this.world);

    this.cache = new GeometryCache(this.shared);
    this.beltTexture = makeBeltTexture(this.cfg, this.shared);

    this.tooltipView = opts.tooltip === false ? null : TooltipView.create(container);
    this.fpsMeter = opts.fps === true ? new FpsMeter(container) : null;

    this.listeners.add(this.renderer.domElement, "pointermove", (e: PointerEvent) => {
      this.onPointerMove(e);
    });
    this.listeners.add(this.renderer.domElement, "pointerleave", () => {
      this.pointer = null;
      this.setHover(null);
    });
    this.listeners.add(this.renderer.domElement, "pointerdown", (e: PointerEvent) => {
      this.downAt = { x: e.clientX, y: e.clientY };
      this.flight = null; // the user takes the camera: a flight stops where it is
    });
    this.listeners.add(this.renderer.domElement, "pointerup", (e: PointerEvent) => {
      this.onPointerUp(e);
    });
    if (typeof ResizeObserver === "function") {
      const ro = new ResizeObserver(() => {
        this.resize();
      });
      ro.observe(container);
      this.listeners.addCleanup(() => {
        ro.disconnect();
      });
    }
    this.resize();
    if (opts.autoStart !== false) this.start();
  }

  private downAt: { x: number; y: number } | null = null;

  // ------------------------------------------------------------------ public API
  get mode(): EngineMode {
    return this.modeValue;
  }

  /** Build the scene for a line (replaces the previous one; known machine data is kept). */
  loadLayout(line: LineResponse): void {
    this.assertAlive();
    this.clearScene();
    this.line = line;
    const layout = computeLayout(line, this.cfg.layout);
    this.layout = layout;
    const ctx = this.buildContext();

    const ids = new Set(line.machines.map((m) => m.id));
    for (const id of [...this.data.keys()]) if (!ids.has(id)) this.data.delete(id);
    for (const m of line.machines) {
      const existing = this.data.get(m.id);
      this.data.set(m.id, existing === undefined ? emptyData(m) : { ...existing, cfg: m });
      const placement = layout.machines.get(m.id);
      if (placement === undefined) continue;
      const built = buildMachine(ctx, m, footprintOf(m.kind, this.cfg.layout));
      const model = new MachineModel(built, placement, ctx, this.labelFactory);
      this.machines.set(m.id, model);
      this.world.add(model.root);
      this.dirty.add(m.id);
    }
    for (const b of layout.buffers) {
      const model = new BufferModel(b, ctx, this.labelFactory);
      this.buffers.set(b.id, model);
      this.world.add(model.root);
      if (b.turns) this.world.add(buildTransfer(ctx, b));
    }
    this.items = new ItemFlow(ctx, [...this.machines.values()]);
    if (this.items.mesh !== null) this.world.add(this.items.mesh);
    this.pickables = [
      ...[...this.machines.values()].flatMap((m) => m.pickables),
      ...[...this.buffers.values()].flatMap((b) => b.pickables),
    ];
    if (this.selectedId !== null && !this.machines.has(this.selectedId)) this.selectedId = null;
    this.machines.get(this.selectedId ?? "")?.setSelected(true);

    this.addFloor(ctx, layout);
    this.addLineTags(ctx, layout);
    if (!layout.lines.some((l) => l.lineId === this.focusLineId)) this.focusLineId = null;
    this.flight = null;
    this.renderer.shadowMap.enabled = line.machines.length <= this.cfg.render.shadowMaxMachines;
    this.lights.sun.castShadow = this.renderer.shadowMap.enabled;
    this.frame(layout);
    this.refreshBuffers();
  }

  /** Apply a full state (WS snapshot or /replay result). */
  applySnapshot(snapshot: SnapshotLike): void {
    for (const [id, d] of this.data) {
      const view = snapshot.machines?.[id];
      if (view !== undefined) {
        d.state = view.state ?? null;
        d.reading = view.lastReading ?? null;
        d.reason = view.lastStateChange?.reason ?? null;
      }
      // A snapshot with a dataQuality map is complete: a machine missing from it has no report
      // (a replay passes {}: data quality is not replayable).
      if (snapshot.dataQuality !== undefined) d.dataQuality = snapshot.dataQuality[id] ?? null;
      const rc = snapshot.line?.rootCauses[id];
      if (snapshot.line) d.rootCause = rc ?? null;
      const preds = snapshot.predictions?.[id];
      if (preds !== undefined) d.predictions = new Map(Object.entries(preds));
      if (snapshot.alerts !== undefined) d.alerts.clear();
      this.dirty.add(id);
    }
    for (const a of snapshot.alerts ?? []) this.applyAlert(a);
  }

  applyReading(reading: Reading): void {
    const d = this.data.get(reading.machineId);
    if (d === undefined) return;
    if (d.reading !== null && Date.parse(reading.ts) < Date.parse(d.reading.ts)) return;
    d.reading = reading;
    if (reading.quality !== "LATE" && reading.state !== d.state) {
      // The same fold as the backend's live state: a reading carries the machine's state.
      d.state = reading.state;
      d.reason = null;
    }
    this.dirty.add(reading.machineId);
  }

  applyStateChange(change: StateChange): void {
    const d = this.data.get(change.machineId);
    if (d === undefined) return;
    d.state = change.state;
    d.reason = change.reason ?? null;
    this.dirty.add(change.machineId);
  }

  applyDataQuality(report: DataQualityReport): void {
    const d = this.data.get(report.machineId);
    if (d === undefined) return;
    d.dataQuality = report;
    this.dirty.add(report.machineId);
  }

  /** One alert lifecycle event; resolved alerts (cleared and acknowledged) disappear. */
  applyAlert(alert: Alert): void {
    const d = this.data.get(alert.machineId);
    if (d === undefined) return;
    const current = d.alerts.get(alert.alertId);
    if (current !== undefined && current.rev > alert.rev) return;
    if (!alert.active && alert.acknowledged) d.alerts.delete(alert.alertId);
    else d.alerts.set(alert.alertId, alert);
    this.dirty.add(alert.machineId);
  }

  applyLine(view: LineViewModel): void {
    for (const [id, d] of this.data) {
      d.rootCause = view.rootCauses[id] ?? null;
      this.dirty.add(id);
    }
  }

  setPrediction(prediction: Prediction): void {
    const d = this.data.get(prediction.machineId);
    if (d === undefined) return;
    d.predictions.set(String(prediction.horizonS), prediction);
    this.dirty.add(prediction.machineId);
  }

  /** Keep the unusual-behaviour outline on after its alert cleared (display hold, set by the dashboard). */
  holdUnusual(machineId: string, held: boolean): void {
    const d = this.data.get(machineId);
    if (d === undefined || d.unusualHeld === held) return;
    d.unusualHeld = held;
    this.dirty.add(machineId);
  }

  /** Emphasise parts (intensity 0..1, 0 or an empty list clears). Returns unknown part names. */
  highlightParts(machineId: string, parts: readonly { part: string; intensity: number }[]): string[] {
    const model = this.machines.get(machineId);
    if (model === undefined) return parts.map((p) => p.part);
    const map = new Map<string, number>();
    const unknown: string[] = [];
    for (const { part, intensity } of parts) {
      if (!model.parts.has(part)) {
        unknown.push(part);
        continue;
      }
      const v = Math.min(1, Math.max(0, Number.isFinite(intensity) ? intensity : 0));
      if (v > 0) map.set(part, v);
    }
    model.setHighlights(map);
    return unknown;
  }

  setMode(mode: EngineMode): void {
    this.modeValue = mode;
    this.applyBackground();
    this.container.dataset.twinMode = mode;
  }

  /** "auto": labels only for non-normal states (plus hover / selection); "all": every label. */
  setLabelMode(mode: LabelMode): void {
    this.labelModeValue = mode;
  }

  /**
   * Show or hide the factory props (pallets, crates, rack, cabinets, forklift, bollards); the hall
   * itself stays. Kept across layout and theme changes. No effect without config.scene.factory.
   */
  setDecor(on: boolean): void {
    this.decorOn = on;
    if (this.hall !== null) this.hall.props.visible = on;
  }

  get decor(): boolean {
    return this.decorOn;
  }

  get labelMode(): LabelMode {
    return this.labelModeValue;
  }

  /** Scene colours for the host's theme; the floor and grid follow on the next loadLayout. */
  setTheme(theme: Partial<EngineTheme>): void {
    this.theme = { ...this.theme, ...theme };
    this.applyBackground();
    if (this.line !== null) this.loadLayout(this.line);
  }

  private applyBackground(): void {
    const bg = this.modeValue === "replay" ? this.theme.replayBackground : this.theme.background;
    (this.scene.background as Color).set(bg);
    this.applyFog(bg);
  }

  /** config.scene.fog: fog in the background colour, so the floor fades out instead of ending. */
  private applyFog(color: number): void {
    const fog = this.cfg.scene?.fog;
    if (fog === undefined) return;
    const near = this.framingDistance * fog.near;
    const far = this.framingDistance * fog.far;
    if (this.scene.fog instanceof Fog) {
      this.scene.fog.color.set(color);
      this.scene.fog.near = near;
      this.scene.fog.far = far;
    } else {
      this.scene.fog = new Fog(color, near, far);
    }
  }

  /** The stream is up (true) or down (false: every machine shows "link lost"). */
  setConnected(connected: boolean): void {
    if (connected === this.connected) return;
    this.connected = connected;
    for (const id of this.data.keys()) this.dirty.add(id);
  }

  select(machineId: string | null): void {
    const id = machineId !== null && this.machines.has(machineId) ? machineId : null;
    if (id === this.selectedId) return;
    this.machines.get(this.selectedId ?? "")?.setSelected(false);
    this.selectedId = id;
    this.machines.get(id ?? "")?.setSelected(true);
    for (const cb of this.events.select) cb({ machineId: id });
  }

  get selected(): string | null {
    return this.selectedId;
  }

  /** A line plaque was clicked (a plant of several lines); same as on("line", cb). */
  onLine(cb: (e: LineEvent) => void): () => void {
    return this.on("line", cb);
  }

  on<K extends keyof EngineEvents>(event: K, cb: EngineEvents[K]): () => void {
    const set = this.events[event] as Set<EngineEvents[K]>;
    set.add(cb);
    return () => set.delete(cb);
  }

  resize(width?: number, height?: number): void {
    if (this.disposed) return;
    const w = Math.max(1, Math.floor(width ?? this.container.clientWidth));
    const h = Math.max(1, Math.floor(height ?? this.container.clientHeight));
    this.renderer.setSize(w, h, true);
    this.camera.aspect = w / h;
    this.applyViewOffset(w, h);
    this.camera.updateProjectionMatrix();
  }

  /**
   * Keep the line clear of host UI drawn over the canvas: the framing fits the line into the
   * rectangle the insets leave free and centres it there (a view offset, so picking and labels
   * stay exact). All zeros restores the full-canvas framing.
   */
  setViewInsets(insets: ViewInsets): void {
    const clean = { top: Math.max(0, insets.top), right: Math.max(0, insets.right), bottom: Math.max(0, insets.bottom), left: Math.max(0, insets.left) };
    const none = clean.top === 0 && clean.right === 0 && clean.bottom === 0 && clean.left === 0;
    this.insets = none ? null : clean;
    this.resize();
    if (this.layout !== null) this.frame(this.layout);
  }

  private containerSize(): { w: number; h: number } {
    return { w: Math.max(1, Math.floor(this.container.clientWidth)), h: Math.max(1, Math.floor(this.container.clientHeight)) };
  }

  private applyViewOffset(w: number, h: number): void {
    const i = this.insets;
    if (i === null) {
      if (this.camera.view?.enabled === true) this.camera.clearViewOffset();
      return;
    }
    // shift the full-size view so the frustum centre lands on the centre of the free rectangle
    this.camera.setViewOffset(w, h, (i.right - i.left) / 2, (i.bottom - i.top) / 2, w, h);
  }

  start(): void {
    if (this.disposed || this.frameId !== null || this.requestFrame === null) return;
    const loop = (): void => {
      this.frameId = this.requestFrame?.(loop) ?? null;
      this.tick(this.now());
    };
    this.frameId = this.requestFrame(loop);
  }

  stop(): void {
    if (this.frameId !== null) this.cancelFrame?.(this.frameId);
    this.frameId = null;
  }

  /** Advance and render one frame at `nowMs` (the loop calls it; tests may call it directly). */
  tick(nowMs: number): void {
    if (this.disposed) return;
    const dt = this.lastFrame === null ? 0 : Math.min(MAX_DT, Math.max(0, (nowMs - this.lastFrame) / 1000));
    this.lastFrame = nowMs;
    if (this.dirty.size > 0) {
      for (const id of this.dirty) this.refreshMachine(id);
      this.dirty.clear();
      this.refreshBuffers();
    }
    for (const m of this.machines.values()) m.update(dt);
    for (const b of this.buffers.values()) b.update(dt, this.machines.get(b.placement.from)?.rate ?? 0);
    const { itemSpacing, itemSize } = this.cfg.conveyor;
    this.items?.update(dt, itemSpacing, itemSize, this.cfg.beltSpeed, (m) => this.itemsVisible(m.id));
    if (this.pointer !== null) this.updateHover();
    this.advanceFlight(dt);
    this.controls.update();
    // a cutaway: roof beams and lamps go while the camera looks down from above them
    if (this.hall !== null) this.hall.ceiling.visible = this.camera.position.y < this.hall.ceilingY;
    this.updateLabels();
    this.renderer.render(this.scene, this.camera);
    this.fpsMeter?.frame(nowMs);
  }

  /** Free everything: frame loop, listeners, controls, GPU resources, DOM. Safe to call twice. */
  dispose(): void {
    if (this.disposed) return;
    this.stop();
    this.disposed = true;
    this.listeners.removeAll();
    this.controls.dispose();
    this.clearScene();
    this.shared.disposeAll();
    this.scene.environment = null;
    this.renderer.dispose();
    this.renderer.forceContextLoss?.();
    this.renderer.domElement.remove();
    this.tooltipView?.dispose();
    this.fpsMeter?.dispose();
    this.events.select.clear();
    this.events.hover.clear();
    this.data.clear();
  }

  // ------------------------------------------------------------------ diagnostics (tests, dev page)
  /** Live counts of what the engine still holds. */
  resourceCounts(): { geometries: number; materials: number; textures: number; other: number; listeners: number; handlers: number; frames: number } {
    const a = this.shared.counts();
    const b = this.layoutTracker.counts();
    return {
      geometries: a.geometry + b.geometry,
      materials: a.material + b.material,
      textures: a.texture + b.texture,
      other: a.other + b.other,
      listeners: this.listeners.count,
      handlers: this.events.select.size + this.events.hover.size,
      frames: this.frameId === null ? 0 : 1,
    };
  }

  machineModel(id: string): MachineModel | undefined {
    return this.machines.get(id);
  }

  bufferModel(id: string): BufferModel | undefined {
    return this.buffers.get(id);
  }

  get itemFlow(): ItemFlow | null {
    return this.items;
  }

  get currentLayout(): LineLayout | null {
    return this.layout;
  }

  /** Transfer tracks in the scene (one per turning link). */
  get transferCount(): number {
    return this.world.children.filter((o) => o.name.startsWith("transfer:")).length;
  }

  /** Screen position (px, container-relative) of a machine's label anchor, or null. */
  screenPosition(machineId: string): { x: number; y: number } | null {
    const m = this.machines.get(machineId);
    if (m === undefined) return null;
    this.scene.updateMatrixWorld();
    this.camera.updateMatrixWorld();
    const p = new Vector3(0, m.height * 0.6, 0);
    m.root.localToWorld(p);
    p.project(this.camera);
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    return { x: ((p.x + 1) / 2) * w, y: ((1 - p.y) / 2) * h };
  }

  /** Point the camera at one machine (dev page framings). */
  focus(machineId: string, distance = 8): void {
    const m = this.machines.get(machineId);
    if (m === undefined) return;
    const target = m.root.position.clone().add(new Vector3(0, m.height * 0.6, 0));
    this.controls.target.copy(target);
    this.camera.position.copy(target).add(new Vector3(-0.55 * distance, 0.5 * distance, 0.8 * distance));
    this.camera.lookAt(target);
    this.controls.update();
  }

  /** The machine or buffer under a container-relative point, if any. */
  pickAt(x: number, y: number): PickTarget | null {
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    const ndc = new Vector2((x / w) * 2 - 1, -(y / h) * 2 + 1);
    this.scene.updateMatrixWorld();
    this.camera.updateMatrixWorld();
    this.raycaster.setFromCamera(ndc, this.camera);
    return pickTarget(this.raycaster, this.pickables);
  }

  // ------------------------------------------------------------------ internals
  private updateLabels(): void {
    const camPos = this.camera.position;
    const fov = this.camera.fov;
    const h = Math.max(1, this.container.clientHeight);
    const hovered = this.hovered;
    const normal = this.cfg.labels.normalStates;
    // every line of a plant in view, key labels: a machine only waiting on a neighbour (STARVED /
    // BLOCKED) keeps quiet, the machine causing it keeps its label; hover or select shows the rest
    const crowded = this.labelModeValue === "auto" && this.focusLineId === null && (this.layout?.lines.length ?? 0) > 1;
    for (const [id, m] of this.machines) {
      const flags = {
        mode: this.labelModeValue,
        hovered: hovered?.kind === "machine" && hovered.id === id,
        selected: this.selectedId === id,
      };
      const state = this.data.get(id)?.state ?? null;
      const show =
        machineLabelVisible(state, this.connected, normal, flags) && (this.inFocus(id) || flags.hovered) && !(crowded && WAITING_STATES.includes(state) && !flags.hovered && !flags.selected);
      m.updateLabel(camPos, fov, h, show, flags.hovered || flags.selected);
    }
    for (const [id, b] of this.buffers) {
      const flags = { mode: this.labelModeValue, hovered: hovered?.kind === "buffer" && hovered.id === id, selected: false };
      const show = bufferLabelVisible(b.status, this.cfg.labels.bufferStatuses, flags) && (this.inFocus(b.placement.from) || flags.hovered) && (!crowded || flags.hovered);
      b.updateLabel(camPos, fov, h, show, flags.hovered);
    }
  }

  private visualInput(d: MachineData): VisualInput {
    const latest = [...d.predictions.values()].sort((a, b) => Date.parse(b.ts) - Date.parse(a.ts))[0];
    return {
      state: d.state,
      rootCause: d.rootCause,
      reason: d.reason,
      dataQuality: d.dataQuality?.status ?? null,
      alerts: [...d.alerts.values()],
      attributions: latest?.attributions ?? null,
      parts: d.cfg.parts,
      connected: this.connected,
      unusualHeld: d.unusualHeld,
    };
  }

  private refreshMachine(id: string): void {
    const d = this.data.get(id);
    const model = this.machines.get(id);
    if (d === undefined || model === undefined) return;
    const spec = machineVisual(this.visualInput(d), this.cfg);
    // a plant with one line picked: the other lines stay visible, faded (their labels are hidden)
    model.applyVisual(this.inFocus(id) ? spec : { ...spec, opacity: spec.opacity * this.cfg.lineTags.otherOpacity });
    const rate = animationRate(d.reading?.speed, d.cfg.kind, this.cfg);
    if (rate !== null) model.targetRate = rate;
  }

  private refreshBuffers(): void {
    for (const b of this.buffers.values()) {
      const from = this.connected ? (this.data.get(b.placement.from)?.state ?? null) : null;
      const to = this.connected ? (this.data.get(b.placement.to)?.state ?? null) : null;
      const s = bufferStatus(b.placement.from, from, b.placement.to, to);
      b.setStatus(s.status, s.why);
    }
  }

  private itemsVisible(id: string): boolean {
    const state = this.data.get(id)?.state ?? null;
    return this.connected && !NO_ITEMS.includes(state);
  }

  private buildContext(): BuildContext {
    const pickMaterial = this.layoutTracker.track(new MeshBasicMaterial({ visible: false }));
    return { cfg: this.cfg, cache: this.cache, tracker: this.layoutTracker, beltTexture: this.beltTexture, pickMaterial };
  }

  /** How far a plant line's sign stands out left of the row's first machine (m). */
  private signReach(layout: LineLayout): number {
    if (layout.lines.length < 2) return 0;
    return (this.cfg.scene?.factory?.markingInset ?? 1) + 0.3 + this.cfg.lineTags.width;
  }

  /**
   * A plant of several lines: a standing sign with the line's name at the start of each row,
   * facing the default camera (click: fly to that line).
   */
  private addLineTags(ctx: BuildContext, layout: LineLayout): void {
    if (layout.lines.length < 2 || this.labelFactory === null) return;
    const c = this.cfg.colors;
    const { width, boardY, fontPx, background, text } = this.cfg.lineTags;
    const reach = this.signReach(layout);
    const postMat = ctx.tracker.track(new MeshStandardMaterial({ color: c.label.background, roughness: 0.6 }));
    for (const area of layout.lines) {
      const made = this.labelFactory(area.name, { text, background, accent: text, fontPx });
      if (made === null) continue;
      const h = width / made.aspect;
      const x = area.bounds.minX - reach + width / 2;
      const z = (area.bounds.minZ + area.bounds.maxZ) / 2;
      const sign = new Group();
      sign.name = `line-tag-${area.lineId}`;
      sign.userData.lineId = area.lineId;
      const boardMat = ctx.tracker.track(new MeshBasicMaterial({ map: ctx.tracker.track(made.texture) }));
      const board = new Mesh(this.cache.plane, boardMat);
      board.scale.set(width, h, 1);
      board.position.set(x, boardY + h / 2, z);
      const post = new Mesh(this.cache.box, postMat);
      post.scale.set(0.08, boardY, 0.08);
      post.position.set(x, boardY / 2, z - 0.05);
      sign.add(board, post);
      this.world.add(sign);
      this.pickables.push(board, post);
    }
  }

  private addFloor(ctx: BuildContext, layout: LineLayout): void {
    const factory = this.cfg.scene?.factory;
    if (factory !== undefined) {
      // config.scene.factory: a hall (concrete floor, markings, walls, steel, lamps, props) instead of floor + grid
      // decorative lines get full copies of the real machine models (greyed out by the hall)
      const machines = new Map((this.line?.machines ?? []).map((m) => [m.id, m]));
      const ghost = (p: Placement): GhostModel | null => {
        const m = machines.get(p.id);
        if (m === undefined) return null;
        const built = buildMachine(ctx, m, footprintOf(m.kind, this.cfg.layout));
        return { root: built.root, materials: built.materials.map((x) => x.material), belt: built.belt };
      };
      // a plant (ADR 0033): the real lines stand where the decorative ones would, so there are none
      const hallCfg = layout.lines.length > 1 ? { ...factory, extraLines: { ...factory.extraLines, count: 0 } } : factory;
      this.hall = buildFactoryHall({ cache: this.cache, tracker: ctx.tracker, ghost }, { ...layout, bounds: this.focusBoundsAll(layout) }, hallCfg, this.theme);
      this.hall.props.visible = this.decorOn;
      this.world.add(this.hall.root);
      return;
    }
    const { minX, maxX, minZ, maxZ } = layout.bounds;
    const margin = 4;
    const sx = maxX - minX + margin * 2;
    const sz = maxZ - minZ + margin * 2;
    const floorMat = ctx.tracker.track(new MeshStandardMaterial({ color: this.theme.floor, roughness: 0.95 }));
    const floor = new Mesh(this.cache.plane, floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.scale.set(sx, sz, 1);
    floor.position.set((minX + maxX) / 2, 0, (minZ + maxZ) / 2);
    floor.receiveShadow = true;
    floor.userData.noPick = true;
    const size = Math.ceil(Math.max(sx, sz));
    const grid = new GridHelper(size, size, this.theme.grid, this.theme.grid);
    ctx.tracker.track(grid.geometry);
    const gridMats = Array.isArray(grid.material) ? grid.material : [grid.material];
    for (const m of gridMats) ctx.tracker.track(m);
    grid.position.set(floor.position.x, 0.005, floor.position.z);
    grid.userData.noPick = true;
    this.world.add(floor, grid);
  }

  /**
   * Frame one production line of a plant, or the whole plant (null). The camera flies there
   * in `cameraFlyS` (a drag stops the flight); `animate` false (or no frame loop) jumps.
   */
  frameLine(lineId: string | null, animate = true): void {
    const layout = this.layout;
    if (layout === null) return;
    const id = lineId !== null && layout.lines.some((l) => l.lineId === lineId) ? lineId : null;
    if (id === this.focusLineId && this.flight !== null) return; // already flying there
    if (id !== this.focusLineId) for (const m of this.machines.keys()) this.dirty.add(m); // fade the others
    this.focusLineId = id;
    const goal = this.focusFraming(layout);
    if (!animate || this.cfg.cameraFlyS <= 0 || this.requestFrame === null) {
      this.flight = null;
      this.applyFraming(goal);
      return;
    }
    this.flight = { from: { position: this.camera.position.clone(), target: this.controls.target.clone() }, to: goal, t: 0 };
  }

  /** The production line the camera frames (null: the whole plant). */
  get framedLine(): string | null {
    return this.focusLineId;
  }

  /** Is the machine on the picked line (or is no line picked)? Others are faded and unlabelled. */
  inFocus(machineId: string): boolean {
    if (this.focusLineId === null || this.layout === null) return true;
    return this.layout.lines.find((l) => l.lineId === this.focusLineId)?.machineIds.includes(machineId) ?? true;
  }

  /** What the camera frames: the picked line or the whole plant, the row signs included. */
  private focusBounds(layout: LineLayout): Bounds {
    const b = layout.lines.find((l) => l.lineId === this.focusLineId)?.bounds ?? layout.bounds;
    return { ...b, minX: b.minX - this.signReach(layout) };
  }

  /** The framing for the current focus: one picked line is seen from higher up (lineTags.focusElevationDeg). */
  private focusFraming(layout: LineLayout): Framing {
    const steep = this.focusLineId !== null ? this.cfg.lineTags.focusElevationDeg : undefined;
    return this.framing(this.focusBounds(layout), steep);
  }

  /** The whole plant with the row signs: the hall's floor and walls must hold them too. */
  private focusBoundsAll(layout: LineLayout): Bounds {
    return { ...layout.bounds, minX: layout.bounds.minX - this.signReach(layout) };
  }

  /** Back to the default view of what is shown (the picked line, or every line), after orbiting or zooming. */
  resetView(animate = true): void {
    if (this.layout === null) return;
    this.flight = null;
    this.frameLine(this.focusLineId, animate);
  }

  /** Camera target and position that fit `bounds` into the free part of the view. */
  private framing(bounds: Bounds, elevationDeg?: number): Framing & { distance: number } {
    const { minX, maxX, minZ, maxZ } = bounds;
    const cx = (minX + maxX) / 2;
    const cz = (minZ + maxZ) / 2;
    let tanV = Math.tan((this.camera.fov * Math.PI) / 360);
    let tanH = tanV * Math.max(this.camera.aspect, 0.1);
    if (this.insets !== null) {
      const { w, h } = this.containerSize();
      tanV *= Math.max(0.1, (h - this.insets.top - this.insets.bottom) / h);
      tanH *= Math.max(0.1, (w - this.insets.left - this.insets.right) / w);
    }
    const fit = Math.max((maxX - minX) / 2 / tanH, (maxZ - minZ) / 2 / tanV, 4);
    const d = fit * 1.15 + 2;
    const distance = Math.hypot(d * 0.05, d * 0.5, d * 0.9);
    // default: about 29 degrees down; a given elevation keeps the distance and tilts the view
    const e = elevationDeg === undefined ? null : (elevationDeg * Math.PI) / 180;
    const up = e === null ? d * 0.5 : distance * Math.sin(e);
    const back = e === null ? d * 0.9 : distance * Math.cos(e);
    return { target: new Vector3(cx, 0.8, cz), position: new Vector3(cx - d * 0.05, up, cz + back), distance };
  }

  private applyFraming(f: Framing): void {
    this.controls.target.copy(f.target);
    this.camera.position.copy(f.position);
    this.camera.lookAt(this.controls.target);
    this.controls.update();
  }

  private advanceFlight(dt: number): void {
    const fl = this.flight;
    if (fl === null) return;
    fl.t = Math.min(1, fl.t + dt / this.cfg.cameraFlyS);
    const k = fl.t < 0.5 ? 4 * fl.t ** 3 : 1 - (-2 * fl.t + 2) ** 3 / 2; // ease in-out (cubic)
    this.controls.target.lerpVectors(fl.from.target, fl.to.target, k);
    this.camera.position.lerpVectors(fl.from.position, fl.to.position, k);
    this.camera.lookAt(this.controls.target);
    if (fl.t >= 1) this.flight = null;
  }

  private frame(layout: LineLayout): void {
    const { minX, maxX, minZ, maxZ } = layout.bounds;
    const cx = (minX + maxX) / 2;
    const cz = (minZ + maxZ) / 2;
    const extent = Math.max(maxX - minX, maxZ - minZ, 4);
    // the whole plant sets the far plane, fog and lights; the camera frames the focused line
    const whole = this.framing(layout.bounds);
    const d = whole.distance;
    this.framingDistance = d;
    this.flight = null;
    const goal = this.focusFraming(layout);
    this.controls.target.copy(goal.target);
    this.camera.position.copy(goal.position);
    this.camera.far = Math.max(500, d * 10);
    this.camera.updateProjectionMatrix();
    this.camera.lookAt(this.controls.target);
    const sun = this.lights.sun;
    const rig = this.cfg.scene?.lighting;
    if (rig === undefined) {
      sun.position.set(cx - extent * 0.4, extent * 0.9 + 8, cz + extent * 0.6);
      sun.target.position.set(cx, 0, cz);
    } else {
      // every rig light sits on its direction from the line centre, as far away as the original sun
      const reach = Math.hypot(extent * 0.4, extent * 0.9 + 8, extent * 0.6);
      const place = (light: DirectionalLight, dir: readonly [number, number, number]): void => {
        const n = new Vector3(...dir).normalize().multiplyScalar(reach);
        light.position.set(cx + n.x, n.y, cz + n.z);
        light.target.position.set(cx, 0, cz);
      };
      place(sun, rig.key.direction);
      const [fill, rim] = this.lights.extra;
      if (fill !== undefined) place(fill, rig.fill.direction);
      if (rim !== undefined) place(rim, rig.rim.direction);
    }
    const cam = sun.shadow.camera;
    if (this.cfg.scene?.softShadows === undefined) {
      const half = extent / 2 + 3;
      cam.left = -half;
      cam.right = half;
      cam.top = half;
      cam.bottom = -half;
      cam.far = extent * 3 + 40;
    } else {
      this.fitShadowCamera(layout);
    }
    cam.updateProjectionMatrix();
    this.applyBackground();
    this.controls.update();
  }

  /**
   * Fit the key light's shadow camera to the line's box as the light sees it (plus 1 m), so the
   * shadow map's resolution is spent on the machines rather than on empty floor.
   */
  private fitShadowCamera(layout: LineLayout): void {
    const { minX, maxX, minZ, maxZ } = layout.bounds;
    const sun = this.lights.sun;
    const cam = sun.shadow.camera;
    cam.position.copy(sun.position);
    cam.lookAt(sun.target.position);
    cam.updateMatrixWorld(true);
    const inv = cam.matrixWorldInverse;
    const margin = 1;
    const top = 3; // tallest machine part (m), with headroom
    let [l, r, b, t, n, f] = [Infinity, -Infinity, Infinity, -Infinity, Infinity, -Infinity];
    for (const x of [minX - margin, maxX + margin])
      for (const y of [0, top])
        for (const z of [minZ - margin, maxZ + margin]) {
          const p = new Vector3(x, y, z).applyMatrix4(inv);
          l = Math.min(l, p.x);
          r = Math.max(r, p.x);
          b = Math.min(b, p.y);
          t = Math.max(t, p.y);
          n = Math.min(n, -p.z);
          f = Math.max(f, -p.z);
        }
    cam.left = l;
    cam.right = r;
    cam.bottom = b;
    cam.top = t;
    cam.near = Math.max(0.1, n - 1);
    cam.far = f + 1;
  }

  private clearScene(): void {
    this.scene.remove(this.world);
    this.world = new Group();
    this.scene.add(this.world);
    this.machines.clear();
    this.buffers.clear();
    this.items = null;
    this.hall = null;
    this.pickables = [];
    this.hovered = null;
    this.layoutTracker.disposeAll();
    this.layoutTracker = new ResourceTracker();
  }

  // ------------------------------------------------------------------ pointer
  private onPointerMove(e: PointerEvent): void {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer = { x: e.clientX - rect.left, y: e.clientY - rect.top };
  }

  private onPointerUp(e: PointerEvent): void {
    const down = this.downAt;
    this.downAt = null;
    // A drag (orbiting) is not a click.
    if (down !== null && Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4) return;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const target = this.pickAt(e.clientX - rect.left, e.clientY - rect.top);
    if (target?.kind === "line") {
      // a line plaque: fly to that line; the selection stays
      for (const cb of this.events.line) cb({ lineId: target.id });
      this.frameLine(target.id);
      return;
    }
    this.select(target?.kind === "machine" ? target.id : null);
  }

  private updateHover(): void {
    const p = this.pointer;
    if (p === null) return;
    this.setHover(this.pickAt(p.x, p.y));
  }

  /** Tooltip for a machine or buffer (also used by the dev page). */
  tooltipFor(target: PickTarget): TooltipModel | null {
    if (target.kind === "machine") {
      const d = this.data.get(target.id);
      const line = this.line;
      if (d === undefined || line === null) return null;
      return machineTooltip(
        {
          machine: d.cfg,
          stateLabel: stateLabel(this.visualInput(d)),
          reading: d.reading,
          sensors: line.sensors,
          dataQuality: d.dataQuality,
          alerts: [...d.alerts.values()],
          nowMs: this.wallClock(),
        },
        this.cfg,
      );
    }
    if (target.kind === "line") return null;
    const b = this.buffers.get(target.id);
    if (b === undefined) return null;
    return bufferTooltip(b.placement, { status: b.status, why: b.why });
  }

  private setHover(target: PickTarget | null): void {
    const same =
      (target === null && this.hovered === null) ||
      (target !== null && this.hovered !== null && target.kind === this.hovered.kind && target.id === this.hovered.id);
    this.hovered = target;
    const tooltip = target === null ? null : this.tooltipFor(target);
    const p = this.pointer ?? { x: 0, y: 0 };
    this.tooltipView?.show(tooltip, p.x, p.y);
    if (!same) for (const cb of this.events.hover) cb({ target, tooltip, x: p.x, y: p.y });
  }

  private assertAlive(): void {
    if (this.disposed) throw new Error("TwinEngine is disposed");
  }
}

function emptyData(cfg: LineMachine): MachineData {
  return {
    cfg,
    state: null,
    reason: null,
    reading: null,
    dataQuality: null,
    alerts: new Map(),
    predictions: new Map(),
    rootCause: null,
    unusualHeld: false,
  };
}

/** Reflections for metal and glass: three's neutral studio room, prefiltered once (no file, no dependency). */
function roomEnvironment(renderer: RendererLike): Texture | null {
  if (!(renderer instanceof WebGLRenderer)) return null;
  const pmrem = new PMREMGenerator(renderer);
  const room = new RoomEnvironment();
  const texture = pmrem.fromScene(room, 0.04).texture;
  room.dispose();
  pmrem.dispose();
  return texture;
}

function defaultRenderer(): RendererLike {
  const r = new WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
  r.shadowMap.type = PCFShadowMap;
  r.toneMapping = ACESFilmicToneMapping;
  r.domElement.style.display = "block";
  r.domElement.style.width = "100%";
  r.domElement.style.height = "100%";
  return r;
}

function defaultControls(camera: PerspectiveCamera, domElement: HTMLElement): ControlsLike {
  const c = new OrbitControls(camera, domElement);
  c.enableDamping = true;
  c.dampingFactor = 0.08;
  c.maxPolarAngle = Math.PI * 0.49;
  c.minDistance = 2;
  c.maxDistance = 200;
  return c;
}
