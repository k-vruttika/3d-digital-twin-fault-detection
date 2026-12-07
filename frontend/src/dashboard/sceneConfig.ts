/**
 * The 3D scene's look for the dashboard (DESIGN.md §10), applied through the engine's public
 * `config` option, never by editing the engine. Status colours mirror the dark fills in
 * tokens.css (the scene is lit, so it uses the saturated values in both themes):
 * purple only for "unusual behaviour, cause unknown"; data quality uses the degraded colour;
 * STARVED / BLOCKED / OFFLINE use the inactive grey; the selection uses the bone accent.
 */
import type { SceneConfig, VisualConfig } from "../engine/config.ts";

export const SCENE_COLORS = {
  frame: 0x59616a,
  body: 0x9ea6ae,
  accent: 0x3a4149,
  belt: 0x2b3036,
  beltStripe: 0x4a525a,
  glass: 0x8fb4c9,
  item: 0xb89a6a,
  neutral: 0x8e97a1,
  running: 0x6fc28e,
  warning: 0xf4a42c,
  fault: 0xff5b4f,
  waiting: 0xa0a8b1,
  maintenance: 0x6e9bff,
  offline: 0xa0a8b1,
  dataQuality: 0xe6dc5a,
  highlight: 0x3fe0e8,
  unusual: 0xc58aff,
  selection: 0xe8dfc8,
  alert: { INFO: 0x6e9bff, WARNING: 0xf4a42c, CRITICAL: 0xff5b4f },
  label: { text: 0xeceef0, background: 0x0d0f12 },
} as const satisfies Partial<VisualConfig["colors"]>;

/**
 * Scene realism (engine config.scene, all opt-in): warm key / cool fill / rim light, soft and
 * tight shadows, neutral studio reflections for metal and glass, fog that fades the floor out.
 */
export const SCENE_REALISM: SceneConfig = {
  lighting: {
    hemi: { sky: 0xdde4ee, ground: 0x15181c, intensity: 0.7 },
    key: { color: 0xffe2c4, intensity: 2.4, direction: [-0.5, 1, 0.6] },
    fill: { color: 0xbcd2ff, intensity: 0.6, direction: [0.9, 0.5, 0.3] },
    rim: { color: 0xffffff, intensity: 1.0, direction: [0.2, 0.7, -1] },
  },
  softShadows: { radius: 4, mapSize: 2048, intensity: 0.7 },
  environment: { intensity: 0.35 },
  // farther than without the hall, so the back wall reads as a wall and only fades a little
  fog: { near: 1.6, far: 4.4 },
  factory: {
    margin: { side: 6, back: 9, front: 6 },
    wallHeight: 7,
    dadoHeight: 1.4,
    wallTone: 0.55,
    slab: 6,
    bayWidth: 6,
    columnSize: 0.35,
    windows: { bottom: 4.2, height: 1.6, glow: 0.55 },
    lamps: { spacing: 4, drop: 1.6, glow: 1.4 },
    markingInset: 1.1,
    lineWidth: 0.1,
    walkway: { offset: 1.6, width: 1.6 },
    // two grey, static decorative lines behind the real one (no data, no labels, never picked)
    extraLines: { count: 2, gap: 6.5, fade: 0.5 },
    details: { trayHeight: 3.2, pedestalGap: 0.6, fenceGap: 0.7, fenceHeight: 1.0, postSpacing: 1.6 },
    props: true,
    seed: 7,
    // muted on purpose: no prop may read as a machine state (warning amber, fault red, running
    // green, maintenance blue, unusual purple), and crates differ from the line's moving items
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
      // the decorative lines: neutral grey, lighter than any machine body, never a state colour
      ghost: 0xa4a8ae,
      ghostDark: 0x868b93,
      pedestal: 0x8f99a3,
      panel: 0x3b4048,
    },
  },
};

/** The engine defaults with the dashboard's palette, a calmer fault blink, a flatter lens and the realism above. */
export function sceneConfig(base: VisualConfig): VisualConfig {
  return {
    ...base,
    colors: { ...base.colors, ...SCENE_COLORS, alert: { ...SCENE_COLORS.alert }, label: { ...SCENE_COLORS.label } },
    flashHz: 1.25,
    render: { ...base.render, fov: 38 },
    scene: SCENE_REALISM,
  };
}
