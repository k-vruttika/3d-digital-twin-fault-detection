/**
 * The line the pages show: the whole line, or in a plant of several lines (ADR 0033) the line
 * picked in the line selector (null filter = all lines). Same object while nothing changes.
 */
import type { LineResponse } from "../api/types.ts";
import { useModel } from "./context.ts";
import { shownLine } from "./state/lines.ts";
import { useStore } from "./state/store.ts";

export function useShownLine(): LineResponse | null {
  const model = useModel();
  const line = useStore(model.line);
  const filter = useStore(model.lineFilter);
  return line === null ? null : shownLine(line, filter);
}
