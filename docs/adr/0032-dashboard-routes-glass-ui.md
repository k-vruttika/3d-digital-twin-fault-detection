# ADR 0032: Dashboard routes and the glass UI (v2)

- **Status:** Accepted
- **Date:** 2026-11-29
- **Scope:** frontend only (`frontend/`); no backend, API, ML or data change

## Context

The first redesign (`ui-redesign`, the "Night Shift" HMI) kept the original single page: header, 3D stage with a HUD layer, a tabbed console, an inspector. The brief for v2 (`design-ref/UI_REDESIGN_PROMPT.md`, with mockups in `design-ref/`) asks for a glass UI:
- a factory illustration behind one frosted frame;
- pill navigation between real pages;
- an Overview page that matches the mockup;
- a blush-pink accent;
- motion.

Every existing feature has to keep working, including the honest prediction wording, the purple unusual-behaviour alarm, DEGRADED and drift, "simulation only", gaps for missing values, the live data wiring and the API key.

## Decision

1. **Real routes** with `react-router-dom`: Overview, Live Twin, Machines (and a machine page), AI Predictions, Simulation Lab, Replay, Research, System, About. Sub-pages are URLs too. The existing panels move into these pages unchanged in behaviour. Pages other than Overview load on first visit (`pages/lazyPages.ts`). Once loaded, a page renders synchronously, so revisits never flash; tests preload all pages.
2. **Glass shell.** The background SVG comes from the mockups (both themes cross-fade). The frame, cards and pills use the mockup's radii and glass values (`tokens.css`).
3. **Accent and status colours.** One accent (`#FFB3C7`, never a status) and four status colours with the same meaning in both themes, plus a neutral for idle and offline states. A contrast script (`frontend/scripts/check-contrast.mjs`, run by `npm test`) composites the glass over the worst-case backdrop and enforces WCAG AA. Three values from the brief were darkened slightly to pass; they are listed in DESIGN.md.
4. **The Overview twin preview is an SVG** in the mockup's isometric style, driven by live states and predictions. The Three.js engine stays on Live Twin, so there is one engine and one WebGL context at a time.
5. **The Overview vibration card shows measurements only.** The backend makes no vibration forecast, so nothing is drawn "ahead". Gaps stay gaps and are hatched.
6. **The connection, API key and label mode** move into a status panel behind the round button left of the title. It stays open while the backend needs a key.
7. **Dependencies,** pre-approved in the brief: `react-router-dom`, `motion`, `lucide-react`, `@fontsource/jetbrains-mono`. General Sans is self-hosted from local files (not on Fontsource). `motion` and the router have their own chunks.
8. **The Research page** reads `experiments/results/*.md` and `*.png` at build time (Vite glob import). A small in-house renderer handles exactly the Markdown the reports use. No report is copied or edited.

## Consequences

- **Links:** every page and sub-page can be linked to and reloaded.
- **Tests:** the dashboard tests render inside a router at the page under test; new tests cover routing, the nav and the theme toggle.
- **e2e:** the specs move between pages by clicking the navigation (`e2e/helpers.ts`), because the key lives in memory and a reload would drop it.
- **The engine's test hook** (`window.__linetwin`) exists only while Live Twin is mounted.
- **Screenshots:** the panels a screenshot spec captures together in v1 (3D plus prediction panel) are now on different pages, so those screenshots change when `poe screenshots` is run again.
- **Removed v1 layout pieces:** the annunciator, the inspector drawer, the collapsible console, the header and the HUD inset measuring. Their features live on in the Overview alerts card and timeline, the machine page, the sub-pills and the status panel. The engine's `setViewInsets` stays (engine API, tested), but nothing in the dashboard uses it now.
- **Minimal mode** is unchanged: file replay into SQLite, no Docker, no ML. The pages say when live inference or scenario injection is unavailable.
