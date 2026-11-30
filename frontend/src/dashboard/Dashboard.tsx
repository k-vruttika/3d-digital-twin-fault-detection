/**
 * The dashboard with its services in context (tests render it with fakes, inside a router).
 * MotionConfig reducedMotion="user": with prefers-reduced-motion, motion skips transform animations.
 */
import { MotionConfig } from "motion/react";

import { App } from "./App.tsx";
import { DashboardContext, type DashboardServices } from "./context.ts";

export function Dashboard({ services }: { services: DashboardServices }) {
  return (
    <DashboardContext.Provider value={services}>
      <MotionConfig reducedMotion="user">
        <App />
      </MotionConfig>
    </DashboardContext.Provider>
  );
}
