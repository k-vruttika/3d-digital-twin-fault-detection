# LineTwin dashboard: design rules (v2, "Blush glass")

These rules apply to every change in `frontend/src/dashboard/`. If a change needs to break one, raise it first. Do not quietly deviate.

**References** are in [`design-ref/`](design-ref/):
- the two Overview mockups (light and dark, the WhatsApp images);
- `acc_blush_light.html` and `acc_blush_dark.html`, which hold the exact colours, radii, spacing and glass CSS;
- `UI_REDESIGN_PROMPT.md`, the brief.

The HTML files are references only; the real thing is built in React.

## 1. Look

The background is a soft gradient with a few large blurred glows (blush pink #FFB3C7 and a soft blue). One frosted-glass frame fills the whole screen in front of it, and the cards inside are frosted glass too; the glows keep the glass visibly frosted.
- **Light theme:** off-white glass with a cool lavender tint over a warm greige page.
- **Dark theme:** indigo-tinted charcoal glass over a near-black page with amber flow lines.
- **Glass hue:** soft indigo, violet and sky glows drift slowly behind the frame (`.app-bg::after`), and every glass surface carries a faint blue-violet tint gradient with a bright top edge, so the frosted glass picks up cool colour in both themes.
- **Accent:** one, blush pink, never used for status.
- **Status colours:** four, which carry the same meaning in both themes.

## 2. Colour (`frontend/src/dashboard/tokens.css`)

All colours are CSS variables. Light is `:root`, dark is `:root[data-theme="dark"]`. The theme is set on `<html>` and remembered in localStorage (`linetwin.theme`). Colour values appear only in `tokens.css`, the two background SVGs (`shell/bg-*.svg`, taken from the mockups) and the 3D scene config (`sceneConfig.ts`, `theme.ts`).

| Role | Light | Dark |
|---|---|---|
| Page (gradient) | `#EFECE6` → `#C4BEB4` | `#2A2F38` → `#0E1014` (page `#141413`) |
| Frame glass `--g-frame` | `rgba(255,255,255,.08)` | `rgba(18,20,36,.32)` |
| Surface `--g-surface` | `rgba(238,238,250,.18)` | `rgba(16,18,34,.24)` |
| Card `--g-card` | `rgba(250,250,255,.36)` | `rgba(36,40,64,.44)` |
| Card-2 `--g-card2` (rows, inputs) | `rgba(255,255,255,.55)` | `rgba(54,58,88,.5)` |
| Edge `--g-edge` | `rgba(255,255,255,.55)` | `rgba(170,180,255,.14)` |
| Glass tint `--g-tint` / top-edge sheen `--g-sheen` | `rgba(150,160,255,.14)` / `rgba(255,255,255,.7)` | `rgba(120,130,255,.12)` / `rgba(190,200,255,.14)` |
| Glows `--glow-1/2/3` (indigo, violet, sky) | `rgba(128,150,255,.34)`, `rgba(186,150,255,.28)`, `rgba(120,196,255,.24)` | `rgba(84,104,255,.30)`, `rgba(150,90,255,.24)`, `rgba(60,160,255,.18)` |
| Ink / muted / line | `#1E1E1C` / `#4E4D4A` / `#BDBAB2` | `#F1F0EA` / `#A3A29C` / `#45443F` |
| Inactive top pills | `rgba(70,68,64,.70)`, text `#F2F1EC` | `rgba(56,60,92,.58)`, text `#F1F0EA` |
| Active pill and active toggle | `#FFFFFF`, dark text | `#FFB3C7`, dark text |
| Popovers `--g-popover` (status panel, menus) | `#FAF9F6` | `#21243A` |
| Dark chips (tags, REPLAY bar, calendar) | `#2A2A28` / `#F2F1EC` | `#3A3A36` / `#F1F0EA` |
| **Accent** | `#FFB3C7`, text on it `#1E1E1C` | same |

**The accent** marks the active tab and toggle (dark theme), the focus-machine tag in the twin, the chart fill, the dotted flow lines, timeline badges and the replay progress bar. It is never a status.

**Status colours** keep the same meaning in both themes and are never decoration:

| Token | Fill | Means |
|---|---|---|
| `--ok` | `#4FA36B` | running, OK |
| `--warn` | `#E39B1B` | WARNING, STARVED / BLOCKED (as in the mockup), DEGRADED, predicted WARNING, model drift |
| `--fault` | `#E0605A` | FAULT, CRITICAL, predicted FAULT; STOP button |
| `--unusual` | `#8B6FE0` | **"Unusual behaviour · cause unknown" only.** Purple is used for nothing else. |
| `--idle` | `#8A8983` | idle, maintenance, offline, stale, no data (neutral; added, since the brief names no colour for these) |

Each status also has an `--*-ink` variant (its colour as text) and a `--*-dot` variant (its dot on a dark chip). In the dark theme these equal the fill or are slightly lighter. In the light theme the inks are darker, because the fills as text would fail AA on light glass.

### Departures from the brief (contrast)

`frontend/scripts/check-contrast.mjs` runs first in `npm --prefix frontend test`. It rebuilds the glass layer by layer over the worst-case backdrop (`--backdrop`: the darkest page colour under the strongest glow, light `#ADAFC8`, dark `#364070`) and fails the build below WCAG AA. Three values from the brief failed, so they were changed as little as possible:

| Token | Brief | Now | Why |
|---|---|---|---|
| `--muted` (light) | `#6B6A66` | `#4E4D4A` | 3.34:1 on the frame surface (lower still over the blue glow); now ≥ 4.5 |
| `--g-pill` (light) | `rgba(70,68,64,.55)` | `rgba(70,68,64,.70)` | the white pill text was 3.45:1; now ≥ 4.5 |
| `--unusual-dot` (dark) | `#8B6FE0` | `#A891F0` | the purple dot on a dark chip was 2.96:1 (needs 3:1) |

The script asserts:
- `--ink` and `--muted` on the surface, card and row layers;
- every status ink on cards and rows;
- the pill, chip and accent text pairs;
- the status dots on chips;
- a minimum distance between the status colours and the accent (OKLab).

The cooler, darker backdrop under the glows also pushed the light status inks darker (warn `#7A4C00`, fault `#96322D`, ok `#285E3B`, unusual `#553EA6`, idle `#4E4D4A`); the fills are unchanged.

Current result: 56 checks pass.

## 3. Type

| Use | Font | Notes |
|---|---|---|
| UI text | **General Sans** 400 / 500 | local files in `frontend/src/dashboard/fonts/` (Fontshare, ITF Free Font License); see the README there |
| Big KPI numbers, state words | **General Sans** 300 | light and large, as in the mockup (vitals 34 px, the class word on the prediction card 34 px); weight 300 only at these sizes |
| Technical labels: units, IDs, timestamps, "FOCUS MACHINE" | **JetBrains Mono** 400 / 500 | `@fontsource/jetbrains-mono` |
| Icons | **lucide-react** | no emoji, no icon fonts |

Fallbacks only apply until a file loads (`font-display: swap`).

## 4. Shape and spacing (from the mockup)

| Element | Radius |
|---|---|
| Frame | 44 px |
| Title tab and body | 32 px |
| Cards | 28 px |
| Stage (twin preview) | 22 px |
| Rows | 16 px |
| Pills, chips, inputs, badges | fully rounded |

- **Pills:** top pills are 46 px high; sub-pills 40 px.
- **Glass blur:** `blur(18px) saturate(140%)` on the frame, `blur(20px)` on cards.
- **Frame height:** the frame fills the viewport with equal space above and below. The card grid stretches; the timeline sits at the bottom.
- **Popovers are opaque.** A blur nested inside another glass layer cannot reach the page behind it, so the status panel and menus use `--g-popover` instead of glass.
- **No boxes inside boxes:** a panel inside a card has no frame of its own. Sections are separated by a line and a small mono label.

## 5. Layout and pages (`react-router-dom`, real URLs)

- **Top row:** a title tab ("LineTwin" and "3D DIGITAL TWIN · LINE 1"), then pill tabs with a text label on every pill.
  - **Pills:** Overview, Live Twin, Machines, AI Predictions, Simulation Lab, Replay, Research, and More (System, About).
  - **Active pill:** highlighted, slightly wider, and the highlight slides to the new tab (motion `layoutId`).
  - **Theme:** a Light/Dark toggle with the same sliding highlight.
  - **Narrow windows:** the nav stays on one row. It reacts to the width the top row actually has (a container query on `.top`, not the window): below 1840 px the pills get tighter; below 1680 px the pills drop their icons and the theme toggle shows icons only, but every pill keeps its text label; below 1240 px the title tab drops its small second line.
  - **Status button:** the round cube button left of the title opens connection, API key and role, and the 3D label mode. It stays open while the backend needs a key.
- **Second row:** sub-pills per page. Sub-pages are URLs.
- **System banners** (connection, model drift, replay) appear inside the frame, above the page.

| URL | Page |
|---|---|
| `/` | Overview: focus machine, line status and vitals, sub-pills (All machines, one per machine), live twin preview, AI prediction (with a visible "About these predictions" line), alerts, timeline |
| `/twin` | Live Twin: the Three.js twin full size in glass, labels, Replay, machine strip |
| `/machines`, `/machines/:id`, `/machines/:id/history` | Machine cards; machine page with details, commands, live charts or history |
| `/predictions`, `/predictions/alerts` | AI Predictions: Predictions, Alerts |
| `/lab`, `/lab/fault-injection` | Simulation Lab: What-if, Fault injection (says why when the source cannot inject) |
| `/replay` | Replay: stored history, replay controls, timeline |
| `/research`, `/research/:name` | The generated reports in `experiments/results/` (text, tables and plots exactly as written; no new numbers) |
| `/system`, `/system/drift`, `/system/audit` | System: Data & Integration (with Buffers), Drift, Command audit |
| `/about` | About |

Overview is in the main bundle. Every other page loads on first visit (`pages/lazyPages.ts`).

## 6. Components (reuse, don't hand-roll)

- **Shell:** `shell/` holds `TopNav`, `ThemeToggle`, `StatusButton`, `SubPills`, `Timeline` and `Background`.
- **UI pieces:** `ui/` holds `GlassCard`, `Tag`, `AnimatedNumber` and `motion.ts`.
- **Existing panels,** reused inside cards: `components/`, `charts/`, and `state/` for the helpers (`confidenceText`, `ttfText`, `gateView`, `alertKindView`, `groupAlerts`, `inferenceOffText`).
- **Data access:** data comes only from the model and services (`useModel`, `useServices`, `useStore`).
- **Test IDs:** keep every `data-testid` and ARIA role that a test or e2e spec relies on.

## 7. Motion (`motion`; 150–350 ms, ease-out)

- **Pills:** the active top pill and sub-pill slide and resize to the new tab. Hovering lifts and brightens slightly.
- **Pages:** a cross-fade on a page change. The leaving and the arriving page share one grid cell (`.routes`), so the old page fades out (200 ms) while the new one fades and slides up (320 ms); there is no blank frame and nothing jumps. Switching a sub-pill within a page does not fade the page. Cards follow with a short stagger. The lazy pages are preloaded 1.5 s after start, so a first visit shows no "Loading…". Nothing waits for an exit animation, so data is never held back.
- **Theme switch:** background, colour and border cross-fade, the background gradient and glows included.
- **Live values:** KPI numbers glide to new values. Their accessible label and `data-value` carry the new value at once, and a missing value shows "–" immediately.
- **Cards:** a soft hover lift with a stronger edge.
- **Flow lines:** the dotted lines in the background and the twin preview drift slowly.
- **Alerts:** new alerts slide in. The dot of an active, unacknowledged warning or fault pulses, as does the ring on the focus machine in the twin preview.
- **Replay bar:** its progress animates.
- **Reduced motion:** `prefers-reduced-motion` turns off non-essential animation, via `MotionConfig reducedMotion="user"` and the CSS media queries.

## 8. Charts

- **Missing values are gaps, never zeros.** `spanGaps: false`; NO DATA bands appear on sensor charts.
- **No threshold lines,** because the backend provides no alarm limits (`docs/frontend.md`).
- **Sensor charts:** read their colours from the tokens at runtime (`charts/chartTheme.ts`), with alert markers and NO DATA bands (`charts/annotations.ts`).

## 9. 3D

- **Live Twin page:** the Three.js engine with the dashboard palette and the opt-in realism (`sceneConfig.ts`: light rig, soft shadows, reflections, fog, factory hall). The stage colours (`theme.ts` `ENGINE_THEME`): light `#DCDDE9` background, `#CDCAC4` concrete floor; dark `#151A2C` / `#2A2D35`.
- **Factory hall** (`engine/factory.ts`, `config.scene.factory`): concrete slabs with expansion joints, a yellow safety line and hatched keep-clear zones around the line, a walkway in front, back and side walls (mixed from the floor and background colours, so they follow the theme) with high windows, steel columns and roof beams, hanging lamps. **Props** (pallets with crates, a storage rack, cabinets, a forklift, bollards) can be switched off with "Props on/off" on Live Twin (kept in localStorage); that is also the fix if the 3D view runs slowly. The hall is decoration only: no labels, no data, never pickable, nothing casts a shadow, and prop colours are muted so none reads as a machine state. Repeated parts are instanced and textures are generated, so nothing is downloaded. Measured on this development machine's GPU with the frame cap off: about 820 fps with props, 970 without (Live Twin, 1600×900).
- **Overview preview:** an SVG in the mockup's isometric style, driven by live data (`pages/overview/TwinPreview.tsx`). It is not a second engine.
  - **Models** (`pages/overview/isoModels.tsx`): conveyors with legs, side rails, a moving belt tread and boxes riding it; the CNC on its base inside a glass enclosure with corner posts, spindle head and control panel; the inspection station with a turntable, gantry, camera and scan beam. Each machine has a stack light whose lamp for its state is lit (pulsing for warning and fault) and a soft ground shadow. Belt, boxes, turntable and scan move only while the machine is RUNNING, and not at all under reduced motion.
  - **Layout** (`pages/overview/twinLayout.ts`): the line runs down and to the right along the isometric belt axis, so it uses the stage's height, and is scaled to fill the stage with room for the tags (up to 1.45×). A flat row is the fallback when it would come out larger.

## 10. Must stay visible (restyle, never remove or reword the meaning)

| Element | Where |
|---|---|
| "About these predictions" | Overview: a visible line under the AI prediction (short version and link); full notes on AI Predictions (open by default) and About |
| "Most likely WARNING · cannot rule out FAULT" | Overview AI prediction card; Predictions table; machine page |
| Purple "Unusual behaviour · cause unknown" | Overview alerts and prediction card; alert badges and row marker; timeline; chart markers; 3D whole-machine outline |
| Reliability / DEGRADED badges | Overview prediction card; Predictions table; machine page; System → Drift |
| Drift banner | Inside the frame, above every page |
| "Simulation only" labels | Simulation Lab: What-if copy ("a simulation, not a promise"); Fault injection plate (SIMULATION ONLY) |
| Gaps, not zeros | Every chart; "–" for missing readings and vitals |

## 11. Forbidden

- Purple outside "unusual behaviour, cause unknown". The accent used for status.
- Decorative gradients, emoji, placeholder copy. Use the app's real content (machine IDs, units, alert text).
- Hard-coded facts the data should give: the source, the model, a forecast that doesn't exist.
- Removing a must-keep element, a test ID that tests rely on, or a working feature.
