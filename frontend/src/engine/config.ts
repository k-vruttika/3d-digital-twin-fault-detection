/**
 * Every visual tuning value of the 3D twin, in one place (SPEC.md: no magic constants).
 *
 * These are presentation settings (sizes, colours, animation rates), not domain thresholds:
 * machine states, data quality and alerts always come from the backend. Units: metres, seconds,
 * RPM. Colours are 0xRRGGBB.
 */
import type { MachineKind, MachineState } from "../api/types.ts";
import type { LabelSizing } from "./labelPolicy.ts";
import type { BufferStatus } from "./visuals.ts";

export interface Footprint {
  /** along the material flow */
  length: number;
  /** across the flow */
  width: number;
}

export interface LayoutConfig {
  /** Machines per row before the line turns (serpentine). */
  rowLength: number;
  /** Distance between row centre lines. */
  rowSpacing: number;
  /** Gap between neighbouring machines along a row (buffers sit in it). */
  gap: number;
  /** Free floor between two production lines of a plant (ADR 0033): Line 1 in front, the next behind. */
  lineSpacing: number;
  footprints: Record<MachineKind, Footprint>;
  defaultFootprint: Footprint;
}

export interface VisualConfig {
  layout: LayoutConfig;
  /** The animation runs at speed / reference RPM (1 = nominal), clamped to maxRate. */
  referenceRpm: Record<MachineKind, number>;
  defaultReferenceRpm: number;
  maxRate: number;
  /** How fast the shown rate follows the reported speed (1/s, exponential smoothing). */
  rateResponse: number;
  /** Belt surface speed at rate 1 (m/s). */
  beltSpeed: number;
  /** Visual turns per second at rate 1 (not the real RPM, which would only blur). */
  spindleTurnsPerS: number;
  indexerTurnsPerS: number;
  /** Camera-head sweeps per second at rate 1. */
  cameraSweepHz: number;
  /** Camera flight to one production line or to the whole plant, in seconds (0 = jump). */
  cameraFlyS: number;
  /**
   * A plant of several lines (ADR 0033): a standing name sign at the start of each row (width and
   * height of its board's bottom edge, m; font size), and the camera elevation (degrees) when one
   * line is picked: steep enough that the lines in front and the lamps stay out of the view.
   * `otherOpacity`: the other lines' machines while one line is picked (their labels are hidden).
   */
  lineTags: { width: number; boardY: number; fontPx: number; focusElevationDeg: number; otherOpacity: number; background: number; text: number };
  conveyor: {
    beltWidth: number;
    height: number;
    rollerPitch: number;
    itemSpacing: number;
    itemSize: number;
  };
  buffer: { maxStack: number; boxSize: number; perLayer: number };
  /** Transfer track where a row turns into the next (metres). */
  transfer: { width: number; height: number; railWidth: number; chevronSpacing: number };
  colors: {
    background: number;
    replayBackground: number;
    floor: number;
    grid: number;
    frame: number;
    body: number;
    accent: number;
    belt: number;
    beltStripe: number;
    glass: number;
    item: number;
    neutral: number;
    running: number;
    warning: number;
    fault: number;
    waiting: number;
    maintenance: number;
    offline: number;
    dataQuality: number;
    highlight: number;
    /** Whole-machine outline of an "unusual behaviour, cause unknown" alarm (no part named). */
    unusual: number;
    selection: number;
    alert: { INFO: number; WARNING: number; CRITICAL: number };
    label: { text: number; background: number };
  };
  /** Opacity of a STALE (or link-lost) machine. */
  staleOpacity: number;
  /** How far an OFFLINE machine is desaturated (0..1). */
  offlineGrey: number;
  /** How strongly a MAINTENANCE machine is tinted blue (0..1). */
  maintenanceTint: number;
  /** FAULT part flash frequency (Hz). */
  flashHz: number;
  /** Outline thickness (m) of the at-risk part. */
  outlineThickness: number;
  labels: LabelSizing & {
    enabled: boolean;
    /** Texture font size (px); the on-screen size comes from pixelHeight. */
    fontPx: number;
    /** Machine states whose label is hidden unless hovered, selected or mode "all". */
    normalStates: MachineState[];
    /** Buffer statuses whose label is shown by default. */
    bufferStatuses: BufferStatus[];
  };
  /** Decimals shown per sensor in tooltips. */
  sensorDecimals: Record<string, number>;
  render: {
    maxPixelRatio: number;
    /** Shadows only for lines up to this many machines. */
    shadowMaxMachines: number;
    fov: number;
  };
  /**
   * Optional scene realism (DESIGN.md §10). Every part is opt-in: without `scene` (the default)
   * the engine builds exactly the original scene (one hemisphere light and one sun).
   */
  scene?: SceneConfig;
}

/** A directional light; `direction` points from the line centre to the light (any length). */
export interface LightSpec {
  color: number;
  intensity: number;
  direction: [number, number, number];
}

export interface SceneConfig {
  /** Warm key (casts the shadows), cool fill and rim instead of the hemisphere + white sun. */
  lighting?: {
    hemi: { sky: number; ground: number; intensity: number };
    key: LightSpec;
    fill: LightSpec;
    rim: LightSpec;
  };
  /** Softer, tighter shadows: PCF blur radius, shadow map size, shadow darkness (0..1). */
  softShadows?: { radius: number; mapSize: number; intensity: number };
  /** Image-based reflections from three's RoomEnvironment (needs a real WebGL renderer). */
  environment?: { intensity: number };
  /** Distance fog in the background colour; near / far are multiples of the framing distance. */
  fog?: { near: number; far: number };
  /** A factory hall around the line instead of the plain floor and grid (engine/factory.ts). */
  factory?: FactoryConfig;
}

/**
 * The factory hall (decoration only: no labels, no data, never pickable, no shadows). Lengths in
 * metres. The walls take the theme's floor colour mixed towards its background (`wallTone`).
 */
export interface FactoryConfig {
  /** Hall floor beyond the line's footprint: to the sides, behind it (back wall) and in front. */
  margin: { side: number; back: number; front: number };
  wallHeight: number;
  /** Lower wall band, a little darker. */
  dadoHeight: number;
  /** 0 = walls in the floor colour, 1 = in the background colour. */
  wallTone: number;
  /** Concrete slab size (the expansion joints repeat at this distance). */
  slab: number;
  /** Column spacing along the walls (one window per bay). */
  bayWidth: number;
  columnSize: number;
  windows: { bottom: number; height: number; glow: number };
  lamps: { spacing: number; drop: number; glow: number };
  /** Yellow line around the line's footprint, this far out; and the walkway in front of it. */
  markingInset: number;
  lineWidth: number;
  walkway: { offset: number; width: number };
  /**
   * Decorative production lines behind the real one: grey, static copies of its machines (no data,
   * no labels, no motion, never pickable), `gap` apart between footprints. count 0 = none. `fade`
   * mixes their greys towards the theme's floor in sRGB (0 = as configured, 1 = floor colour), so they stay
   * in the background in both themes.
   */
  extraLines: { count: number; gap: number; fade: number };
  /**
   * Details on the real line: a cable tray above the back of each row with a drop to a control
   * pedestal behind every machine (blank panel, no screen text), and a low guard fence behind the row.
   */
  details: { trayHeight: number; pedestalGap: number; fenceGap: number; fenceHeight: number; postSpacing: number };
  /** Props, extra lines and line details shown at start (engine.setDecor switches them together). */
  props: boolean;
  /** Seed of the prop placement and the concrete texture (same seed, same hall). */
  seed: number;
  colors: {
    safety: number;
    walkway: number;
    steel: number;
    window: number;
    lamp: number;
    wood: number;
    crate: number;
    rack: number;
    rackShelf: number;
    cabinet: number;
    forklift: number;
    /** The decorative lines: body and darker base (neutral grey, never a state colour). */
    ghost: number;
    ghostDark: number;
    pedestal: number;
    /** The pedestals' blank front panel. */
    panel: number;
  };
}

export const DEFAULT_CONFIG: VisualConfig = {
  layout: {
    rowLength: 6,
    rowSpacing: 7,
    gap: 1.8,
    lineSpacing: 8,
    footprints: {
      CONVEYOR: { length: 4, width: 1.3 },
      CNC: { length: 2.6, width: 2.4 },
      INSPECTION: { length: 2.4, width: 2.2 },
    },
    defaultFootprint: { length: 2, width: 2 },
  },
  // Nominal set speeds of the simulated machines (config/simulator.yaml speed_set_rpm).
  referenceRpm: { CONVEYOR: 1450, CNC: 8000, INSPECTION: 600 },
  defaultReferenceRpm: 1000,
  maxRate: 2,
  rateResponse: 4,
  beltSpeed: 0.6,
  spindleTurnsPerS: 6,
  indexerTurnsPerS: 0.4,
  cameraSweepHz: 0.25,
  cameraFlyS: 0.9,
  // the sign boards use the dashboard's blush accent and its ink (tokens.css --accent, --accent-ink)
  lineTags: { width: 2.4, boardY: 1.1, fontPx: 72, focusElevationDeg: 46, otherOpacity: 0.25, background: 0xffb3c7, text: 0x1e1e1c },
  conveyor: { beltWidth: 0.8, height: 0.85, rollerPitch: 0.25, itemSpacing: 0.9, itemSize: 0.28 },
  buffer: { maxStack: 12, boxSize: 0.24, perLayer: 6 },
  transfer: { width: 0.7, height: 0.04, railWidth: 0.05, chevronSpacing: 0.9 },
  colors: {
    background: 0x1d2229,
    replayBackground: 0x2a2620,
    floor: 0x2b3038,
    grid: 0x3a414c,
    frame: 0x6b7480,
    body: 0xb8c0c8,
    accent: 0x4d5866,
    belt: 0x3d444c,
    beltStripe: 0x5f6873,
    glass: 0x9ec9e6,
    item: 0xc9a46a,
    neutral: 0x9aa4ae,
    running: 0x43a047,
    warning: 0xff8c1a,
    fault: 0xe53935,
    waiting: 0xf5c518,
    maintenance: 0x2f7de1,
    offline: 0x6e7378,
    dataQuality: 0xb39ddb,
    highlight: 0x40c4ff,
    unusual: 0xab47bc,
    selection: 0xffffff,
    alert: { INFO: 0x4fc3f7, WARNING: 0xffb300, CRITICAL: 0xff3d00 },
    label: { text: 0xffffff, background: 0x14181d },
  },
  staleOpacity: 0.35,
  offlineGrey: 0.9,
  maintenanceTint: 0.45,
  flashHz: 2,
  outlineThickness: 0.035,
  labels: {
    enabled: true,
    fontPx: 44,
    pixelHeight: 22,
    minPixelHeight: 14,
    referenceViewportPx: 720,
    fadeStart: 45,
    hideDistance: 80,
    normalStates: ["RUNNING", "IDLE"],
    bufferStatuses: ["FULL", "EMPTY", "UNKNOWN"],
  },
  sensorDecimals: { speed: 0, temp: 1, vib: 2, load: 1, current: 1 },
  render: { maxPixelRatio: 2, shadowMaxMachines: 8, fov: 45 },
};
