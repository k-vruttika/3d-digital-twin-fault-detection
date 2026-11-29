/**
 * The dashboard (DESIGN.md): the background scene, one frosted-glass frame with the top navigation,
 * the system banners (connection, model drift, replay) and the page for the current route.
 */
import { AnimatePresence, motion } from "motion/react";
import { Suspense, useEffect } from "react";
import { Navigate, Route, Routes, useLocation, type Location } from "react-router-dom";

import { ConnectionBanner } from "./components/ConnectionBanner.tsx";
import { DriftBanner } from "./components/DriftBanner.tsx";
import { ReplayBar } from "./components/ReplayBar.tsx";
import { useServices } from "./context.ts";
import {
  AboutPage,
  LabPage,
  LiveTwinPage,
  MachineDetailPage,
  MachinesPage,
  PredictionsPage,
  ReplayPage,
  ResearchPage,
  SystemPage,
  preloadPages,
} from "./pages/lazyPages.ts";
import { OverviewPage } from "./pages/OverviewPage.tsx";
import { Background } from "./shell/Background.tsx";
import { TopNav } from "./shell/TopNav.tsx";
import { useTheme } from "./theme.ts";
import { EASE_OUT } from "./ui/motion.ts";
import { useAlertBackfill } from "./useAlertBackfill.ts";
import { usePredictPolling } from "./usePredictPolling.ts";
import { useSourcesPolling } from "./useSourcesPolling.ts";

/** Background preload of the lazy pages, once the first page is up: no "Loading…" on a first visit. */
const PRELOAD_AFTER_MS = 1500;

export function AppRoutes({ location }: { location: Location }) {
  return (
    <Suspense fallback={<p className="empty" data-testid="page-loading">Loading…</p>}>
      <Routes location={location}>
        <Route path="/" element={<OverviewPage />} />
        <Route path="/twin" element={<LiveTwinPage />} />
        <Route path="/machines" element={<MachinesPage />} />
        <Route path="/machines/:id" element={<MachineDetailPage view="live" />} />
        <Route path="/machines/:id/history" element={<MachineDetailPage view="history" />} />
        <Route path="/predictions" element={<PredictionsPage tab="predictions" />} />
        <Route path="/predictions/alerts" element={<PredictionsPage tab="alerts" />} />
        <Route path="/lab" element={<LabPage tab="whatif" />} />
        <Route path="/lab/fault-injection" element={<LabPage tab="faults" />} />
        <Route path="/replay" element={<ReplayPage />} />
        <Route path="/research" element={<ResearchPage />} />
        <Route path="/research/:name" element={<ResearchPage />} />
        <Route path="/system" element={<SystemPage tab="data" />} />
        <Route path="/system/drift" element={<SystemPage tab="drift" />} />
        <Route path="/system/audit" element={<SystemPage tab="audit" />} />
        <Route path="/about" element={<AboutPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Suspense>
  );
}

/**
 * Page changes cross-fade: the leaving page and the arriving page share one grid cell (styles:
 * .routes), the old one fading out while the new one fades in, so nothing waits for the other.
 * The leaving copy keeps rendering its own route (it holds its location).
 */
function PageTransition() {
  const location = useLocation();
  // one cross-fade per page; switching a sub-pill (a sub-page of the same page) does not fade the page
  const section = `/${location.pathname.split("/")[1] ?? ""}`;
  useEffect(() => {
    const main = document.getElementById("main");
    if (main !== null) main.scrollTop = 0;
  }, [location.pathname]);
  return (
    <div className="routes">
      <AnimatePresence initial={false}>
        <motion.div
          key={section}
          className="route"
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0, transition: { duration: 0.32, ease: EASE_OUT } }}
          exit={{ opacity: 0, y: -6, pointerEvents: "none", transition: { duration: 0.2, ease: EASE_OUT } }}
        >
          <AppRoutes location={location} />
        </motion.div>
      </AnimatePresence>
    </div>
  );
}

export function App() {
  const { replay } = useServices();
  const theme = useTheme();
  useSourcesPolling();
  usePredictPolling();
  useAlertBackfill();
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  useEffect(() => {
    const id = setTimeout(() => {
      void preloadPages();
    }, PRELOAD_AFTER_MS);
    return () => {
      clearTimeout(id);
    };
  }, []);
  useEffect(
    () => () => {
      replay.dispose();
    },
    [replay],
  );
  return (
    <div className="app">
      <Background />
      <a className="skip" href="#main">
        Skip to the page content
      </a>
      <div className="frame">
        <TopNav />
        <main id="main" className="body" tabIndex={-1}>
          <ConnectionBanner />
          <DriftBanner />
          <ReplayBar replay={replay} />
          <PageTransition />
        </main>
      </div>
    </div>
  );
}
