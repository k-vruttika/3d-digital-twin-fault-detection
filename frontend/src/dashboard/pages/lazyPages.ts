/**
 * Pages loaded on first visit (their own chunks; Overview is in the main bundle). Once a page's
 * module has loaded it renders synchronously from then on, so a revisit never shows the loading
 * line; `preloadPages()` loads them all up front (the test harness uses it).
 */
import { createElement, lazy, type ComponentType } from "react";

interface LazyPage<P extends object> {
  (props: P): ReturnType<typeof createElement>;
  preload: () => Promise<void>;
}

function lazyPage<M, P extends object>(load: () => Promise<M>, pick: (m: M) => ComponentType<P>): LazyPage<P> {
  let loaded: ComponentType<P> | null = null;
  const Lazy = lazy(() =>
    load().then((m) => {
      loaded = pick(m);
      return { default: loaded };
    }),
  );
  const page = ((props: P) => createElement(loaded ?? (Lazy as unknown as ComponentType<P>), props)) as unknown as LazyPage<P>;
  page.preload = () =>
    load().then((m) => {
      loaded = pick(m);
    });
  return page;
}

export const LiveTwinPage = lazyPage(() => import("./LiveTwinPage.tsx"), (m) => m.LiveTwinPage);
export const MachinesPage = lazyPage(() => import("./MachinesPage.tsx"), (m) => m.MachinesPage);
export const MachineDetailPage = lazyPage(() => import("./MachinesPage.tsx"), (m) => m.MachineDetailPage);
export const PredictionsPage = lazyPage(() => import("./PredictionsPage.tsx"), (m) => m.PredictionsPage);
export const LabPage = lazyPage(() => import("./LabPage.tsx"), (m) => m.LabPage);
export const ReplayPage = lazyPage(() => import("./ReplayPage.tsx"), (m) => m.ReplayPage);
export const ResearchPage = lazyPage(() => import("./ResearchPage.tsx"), (m) => m.ResearchPage);
export const SystemPage = lazyPage(() => import("./SystemPage.tsx"), (m) => m.SystemPage);
export const AboutPage = lazyPage(() => import("./AboutPage.tsx"), (m) => m.AboutPage);

const ALL = [LiveTwinPage, MachinesPage, MachineDetailPage, PredictionsPage, LabPage, ReplayPage, ResearchPage, SystemPage, AboutPage];

export async function preloadPages(): Promise<void> {
  await Promise.all(ALL.map((p) => p.preload()));
}
