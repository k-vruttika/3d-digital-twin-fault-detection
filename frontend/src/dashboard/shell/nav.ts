/** The top navigation: one entry per page (DESIGN.md). Paths are the real routes. */
import type { LucideIcon } from "lucide-react";
import { Activity, BriefcaseBusiness, ChartColumn, FlaskConical, Hexagon, History, LayoutGrid } from "lucide-react";

import type { MachineState } from "../../api/types.ts";
import type { StatusTone } from "../ui/Tag.tsx";

export interface NavItem {
  to: string;
  label: string;
  icon: LucideIcon;
  testId: string;
}

export const NAV: NavItem[] = [
  { to: "/", label: "Overview", icon: LayoutGrid, testId: "nav-overview" },
  { to: "/twin", label: "Live Twin", icon: Hexagon, testId: "nav-twin" },
  { to: "/machines", label: "Machines", icon: BriefcaseBusiness, testId: "nav-machines" },
  { to: "/predictions", label: "AI Predictions", icon: Activity, testId: "nav-predictions" },
  { to: "/lab", label: "Simulation Lab", icon: FlaskConical, testId: "nav-lab" },
  { to: "/replay", label: "Replay", icon: History, testId: "nav-replay" },
  { to: "/research", label: "Research", icon: ChartColumn, testId: "nav-research" },
];

/** Under "More". */
export const MORE: { to: string; label: string; testId: string }[] = [
  { to: "/system", label: "System", testId: "nav-system" },
  { to: "/about", label: "About", testId: "nav-about" },
];

/** The nav entry a path belongs to ("/machines/CNC-01" -> "/machines"); "more" for System / About. */
export function navKeyOf(pathname: string): string {
  if (pathname === "/" || pathname === "") return "/";
  const first = `/${pathname.split("/")[1] ?? ""}`;
  if (MORE.some((m) => m.to === first)) return "more";
  return NAV.some((n) => n.to === first) ? first : "/";
}

/** Status colour of a machine state (the mockup: STARVED / BLOCKED amber, never the accent). */
export function toneOfState(state: MachineState | null): StatusTone {
  switch (state) {
    case "RUNNING":
      return "ok";
    case "WARNING":
    case "STARVED":
    case "BLOCKED":
      return "warn";
    case "FAULT":
      return "fault";
    default:
      return "idle";
  }
}
