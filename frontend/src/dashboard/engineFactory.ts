/** The 3D engine as the dashboard sees it, and the default factory (engine in its own chunk). */
import type { LineEvent, SelectEvent, ViewInsets } from "../engine/TwinEngine.ts";
import type { LabelMode } from "../engine/labelPolicy.ts";
import type { EngineLike } from "./state/model.ts";

/** What the dashboard needs from the engine on top of the model's sink interface. */
export interface EngineHandle extends EngineLike {
  on(event: "select", cb: (e: SelectEvent) => void): () => void;
  /** Back to the default view after orbiting or zooming (optional: test engines may not implement it). */
  resetView?(animate?: boolean): void;
  /** A line plaque was clicked in a plant (optional: test engines may not implement it). */
  onLine?(cb: (e: LineEvent) => void): () => void;
  setTheme(theme: { background: number; replayBackground: number; floor: number; grid: number }): void;
  resize(): void;
  /** Keep the line clear of the HUD (optional: test engines may not implement it). */
  setViewInsets?(insets: ViewInsets): void;
  /** Factory props on or off (optional: test engines may not implement it). */
  setDecor?(on: boolean): void;
  dispose(): void;
  readonly labelMode: LabelMode;
}

export type EngineFactory = (container: HTMLElement) => Promise<EngineHandle>;

export const twinEngineFactory: EngineFactory = async (container) => {
  const [{ TwinEngine }, { DEFAULT_CONFIG }, { sceneConfig }] = await Promise.all([
    import("../engine/TwinEngine.ts"),
    import("../engine/config.ts"),
    import("./sceneConfig.ts"),
  ]);
  return new TwinEngine(container, { config: sceneConfig(DEFAULT_CONFIG) });
};
