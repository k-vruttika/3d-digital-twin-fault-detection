/**
 * Top navigation (DESIGN.md): the title tab, pill tabs with icons whose active highlight slides
 * and resizes to the new tab (shared layoutId), "More" with System and About, and the theme toggle.
 */
import { ChevronDown } from "lucide-react";
import { AnimatePresence, LayoutGroup, motion } from "motion/react";
import { useEffect, useRef, useState } from "react";
import { NavLink, useLocation } from "react-router-dom";

import type { LineResponse } from "../../api/types.ts";
import { useModel } from "../context.ts";
import { lineDisplayName, plantLines, simulationSpeed } from "../state/lines.ts";
import { useStore } from "../state/store.ts";
import { EASE_OUT, SLIDE } from "../ui/motion.ts";
import { MORE, NAV, navKeyOf } from "./nav.ts";
import { StatusButton } from "./StatusButton.tsx";
import { ThemeToggle } from "./ThemeToggle.tsx";

/** "LINE 1"; a plant of several lines: the shown line, or "3 LINES" for all of them (ADR 0033). */
function lineLabel(line: LineResponse | null, filter: string | null): string | null {
  if (line === null) return null;
  const groups = plantLines(line);
  if (groups.length > 0) return filter === null ? `${String(groups.length)} LINES` : lineDisplayName(line, filter).toUpperCase();
  return lineDisplayName(line, line.lineId).toUpperCase();
}

/** 5 -> "5", 2.5 -> "2.5". */
function speedText(speed: number): string {
  return String(Number(speed.toFixed(2)));
}

function MoreMenu({ active }: { active: boolean }) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLLIElement | null>(null);
  useEffect(() => {
    if (!open) return;
    const onDown = (e: PointerEvent): void => {
      if (root.current !== null && !root.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent): void => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("pointerdown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("pointerdown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  return (
    <li className="more" ref={root}>
      <button
        type="button"
        className={active ? "pill active" : "pill"}
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={() => {
          setOpen((o) => !o);
        }}
        data-testid="nav-more"
      >
        {active && <motion.span layoutId="nav-active" className="pill-highlight" transition={SLIDE} />}
        <span className="pill-label">More</span>
        <ChevronDown size={14} aria-hidden="true" />
      </button>
      <AnimatePresence>
        {open && (
          <motion.ul
            className="menu"
            role="menu"
            initial={{ opacity: 0, y: -6 }}
            animate={{ opacity: 1, y: 0, transition: { duration: 0.18, ease: EASE_OUT } }}
            exit={{ opacity: 0, transition: { duration: 0.12 } }}
          >
            {MORE.map((m) => (
              <li key={m.to} role="none">
                <NavLink
                  role="menuitem"
                  to={m.to}
                  className="menu-item"
                  onClick={() => {
                    setOpen(false);
                  }}
                  data-testid={m.testId}
                >
                  {m.label}
                </NavLink>
              </li>
            ))}
          </motion.ul>
        )}
      </AnimatePresence>
    </li>
  );
}

export function TopNav() {
  const model = useModel();
  const line = useStore(model.line);
  const filter = useStore(model.lineFilter);
  const label = lineLabel(line, filter);
  const speed = simulationSpeed(line);
  const location = useLocation();
  const key = navKeyOf(location.pathname);
  return (
    <header className="top">
      <div className="titletab">
        <StatusButton />
        <div className="brand">
          <h1>LineTwin</h1>
          <small className="mono">
            3D digital twin{label === null ? "" : ` · ${label}`}
            {speed !== null && (
              <span
                className="sim-speed"
                title={`Simulated time runs at ${speedText(speed)}× real time: one second on screen is ${speedText(speed)} seconds of machine time. Timestamps, durations and predictions are in machine time.`}
                data-testid="sim-speed"
              >
                Simulation {speedText(speed)}×
              </span>
            )}
          </small>
        </div>
      </div>
      <nav className="nav" aria-label="Pages">
        <LayoutGroup id="nav">
          <ul className="pills">
            {NAV.map(({ to, label, icon: Icon, testId }) => {
              const active = key === to;
              return (
                <li key={to}>
                  <NavLink to={to} end={to === "/"} className={active ? "pill active" : "pill"} aria-current={active ? "page" : undefined} data-testid={testId}>
                    {active && <motion.span layoutId="nav-active" className="pill-highlight" transition={SLIDE} />}
                    <Icon size={16} aria-hidden="true" />
                    <span className="pill-label">{label}</span>
                  </NavLink>
                </li>
              );
            })}
            <MoreMenu active={key === "more"} />
          </ul>
        </LayoutGroup>
        <ThemeToggle />
      </nav>
    </header>
  );
}
