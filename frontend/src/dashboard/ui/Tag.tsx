/**
 * A status tag: a dark chip with a coloured dot and mono text ("CNV-01 · BLOCKED"). The dot is
 * decoration; the words always carry the meaning. `accent` is the focus-machine tag (blush pink).
 */
import type { ReactNode } from "react";

export type StatusTone = "ok" | "warn" | "fault" | "unusual" | "idle";

export function Tag({ tone, accent = false, pulse = false, children, testId }: { tone: StatusTone; accent?: boolean; pulse?: boolean; children: ReactNode; testId?: string }) {
  return (
    <span className={`tag${accent ? " tag-accent" : ""}`} data-tone={tone} data-testid={testId}>
      <i className={pulse ? "tag-dot pulse" : "tag-dot"} aria-hidden="true" />
      {children}
    </span>
  );
}
