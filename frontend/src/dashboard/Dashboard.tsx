/**
 * The dashboard with its services in context (tests render it with fakes, inside a router).
 * MotionConfig: with prefers-reduced-motion ("user"), or always in lite graphics mode (graphics.ts),
 * motion skips transform animations.
 */
import { MotionConfig } from "motion/react";

import { App } from "./App.tsx";
import { DashboardContext, type DashboardServices } from "./context.ts";
import { useGraphics } from "./graphics.ts";

export function Dashboard({ services }: { services: DashboardServices }) {
  const graphics = useGraphics();
  return (
    <DashboardContext.Provider value={services}>
      <MotionConfig reducedMotion={graphics === "lite" ? "always" : "user"}>
        <App />
      </MotionConfig>
    </DashboardContext.Provider>
  );
}
