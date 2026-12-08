/**
 * The round button left of the title: connection state as a dot, and a panel with the connection,
 * the API key field and role, the 3D label mode and the graphics mode (Lite graphics, graphics.ts). It opens by itself while the backend needs a
 * key (or refused it), so the key field is never out of reach.
 */
import { Box } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useRef, useState } from "react";

import { ApiKeyField } from "../components/ApiKeyField.tsx";
import { ConnectionPill } from "../components/ConnectionBanner.tsx";
import { useModel } from "../context.ts";
import { setGraphics, useGraphics } from "../graphics.ts";
import { useStore } from "../state/store.ts";
import { EASE_OUT } from "../ui/motion.ts";

export function StatusButton() {
  const model = useModel();
  const conn = useStore(model.connection);
  const auth = useStore(model.auth);
  const labelMode = useStore(model.labelMode);
  const graphics = useGraphics();
  const needsKey = auth.status === "needsKey" || auth.status === "rejected";
  const [wanted, setOpen] = useState(false);
  // while the backend needs a key (or refused it) the panel stays open: the key field is never out of reach
  const open = wanted || needsKey;
  const root = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: PointerEvent): void => {
      if (!needsKey && root.current !== null && !root.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent): void => {
      if (e.key === "Escape" && !needsKey) setOpen(false);
    };
    document.addEventListener("pointerdown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("pointerdown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open, needsKey]);

  return (
    <div className="status" ref={root}>
      <button
        type="button"
        className="round-button status-button"
        aria-expanded={open}
        aria-controls="status-panel"
        aria-label={`Connection and API key (${conn.status})`}
        title="Connection and API key"
        onClick={() => {
          setOpen((o) => !o);
        }}
        data-testid="status-button"
      >
        <Box size={18} aria-hidden="true" />
        <i className={`status-dot conn-${conn.status}`} aria-hidden="true" />
      </button>
      <AnimatePresence>
        {open && (
          <motion.div
            id="status-panel"
            className="status-panel"
            role="dialog"
            aria-label="Connection and API key"
            initial={{ opacity: 0, y: -6 }}
            animate={{ opacity: 1, y: 0, transition: { duration: 0.2, ease: EASE_OUT } }}
            exit={{ opacity: 0, transition: { duration: 0.12 } }}
            data-testid="status-panel"
          >
            <div className="status-row">
              <span className="mono">Connection</span>
              <ConnectionPill />
            </div>
            <ApiKeyField />
            <div className="status-row">
              <span className="mono">3D labels</span>
              <button
                type="button"
                className="chip-button"
                aria-pressed={labelMode === "all"}
                onClick={() => {
                  model.setLabelMode(labelMode === "all" ? "auto" : "all");
                }}
                title="Show every 3D label (default: only machines and buffers that need attention)"
              >
                {labelMode === "all" ? "All labels" : "Key labels"}
              </button>
            </div>
            <div className="status-row">
              <span className="mono">Graphics</span>
              <button
                type="button"
                className="chip-button"
                aria-pressed={graphics === "lite"}
                onClick={() => {
                  setGraphics(graphics === "lite" ? "full" : "lite");
                }}
                title="Lite graphics: same colours and layout, solid backgrounds instead of glass blur and no endless animations (for slow or GPU-less machines; on by default with reduced motion)"
                data-testid="graphics-toggle"
              >
                {graphics === "lite" ? "Lite graphics" : "Full graphics"}
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
