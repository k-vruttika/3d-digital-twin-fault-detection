# ADR 0033: A plant of several production lines (Line 1 plus Lines 2 and 3)

- **Status:** Accepted (2026-12-08, with the changes noted in decisions 4, 5 and the consequences); implemented 2026-12-09, see "As built" for where it differs
- **Date:** 2026-12-08
- **Scope:** config, simulator, backend (adapters, ingest, engine, inference, API), frontend; no ML training or dataset change

## Context

The twin runs one line (`config/line.yaml`, `line_id: line1`, four machines). The UI v3 work added grey decorative copies of the line behind it, but those carry no data. The goal now is three real lines with live data: Line 1 unchanged, and Lines 2 and 3 using the same machine kinds.

Constraints:
- Line 1 stays the default and stays byte-for-byte the same input to every ML dataset, trained model, experiment and existing test.
- Minimal mode (file / mock server, SQLite, no Docker) must work with three lines too.
- No retraining: the existing models may be applied to Lines 2 and 3 only where that is valid, and the UI must say so.
- Three lines carry three times the readings, so the dashboard must not re-render whole pages per reading, and Lite graphics mode must keep working.

What already fits:
- Readings, state changes, commands, acks, alerts, scenario requests, the event store and the safety rules are all keyed by **machine ID**.
- Line propagation (`engine/topology.py`) follows buffers `from -> to`, so disjoint chains already propagate separately.
- The models are per machine: five sensors, `vib_norm` and a machine-kind one-hot (ADR 0028). Any machine of a trained kind with the same sensors gives a valid input.

## Decision

1. **A plant file lists lines.** A new `PlantConfig` (`twin_common.config.plant`) holds a list of `LineConfig`s plus per-line display names and simulator settings. `config/plant.yaml` lists `line.yaml`, `line2.yaml` and `line3.yaml`. A plain line file still loads as a plant of one line, so `line.yaml` and `line_single.yaml` work as before. The plant file is chosen with the existing `--line` flag / `LINETWIN_LINE_FILE`. The default stays `line.yaml`, so nothing changes unless the plant file is chosen.
2. **Machine IDs are unique across the plant.** Line 2 uses `L2-CNV-01`, `L2-CNC-01`, `L2-INSP-01`, `L2-CNV-02`; Line 3 uses `L3-…`. The loader rejects duplicate machine or buffer IDs across lines. Because every event is keyed by machine ID, the event store, commands, alerts and replay need no schema change. A machine's line is looked up in the plant config.
3. **The backend core sees the plant as one merged line.** `PlantConfig.merged()` returns a `LineConfig` with all machines and buffers (`line_id: plant`). Ingest, validator, twin engine, commands and inference take it unchanged. Topology keeps each line's chain separate, so a STOP on `L2-CNC-01` blocks and starves only Line 2.
4. **Topics carry the line.** MQTT topics become `plant/{lineId}/{machineId}/telemetry|state|cmd|cmd/ack` and the line-level `plant/{lineId}/scenario[/ack]`. The per-line prefix is the configured prefix's parent plus the line ID (`plant/line1` -> `plant/line2`), so Line 1 keeps `plant/line1` and a one-line plant publishes exactly the old topics. The MQTT adapter subscribes per line. **OPC UA serves Line 1 only** (approved scope cut): the server builds the first line's address space and logs that Lines 2 and 3 are not served; the backend says so for those lines. The SPEC.md contract section is updated to `plant/{lineId}/…`.
5. **The simulator runs one `LineSimulator` per line** in one runner, on the same tick. Commands and scenario requests are routed by machine ID. Snapshot, restore and fast-forward cover all lines, so what-if forks the whole plant and projects the chosen machine. Lines 2 and 3 differ only through settings that keep them inside the trained operating range:
   - their own seeds (derived from the run seed and the line index, so they are reproducible);
   - other buffer capacities;
   - another load band from within the existing ranges (`plant.yaml` `sim.load_ranges`).

   (A per-line CNC speed setpoint was considered and dropped: seeds, buffers and load bands already make the data differ.)

   The per-kind physics (`simulator.yaml`) is shared, so the models remain applicable. A scenario written for Line 1 runs on every line with its machine references mapped by position (`CNC-01` -> `L2-CNC-01`). Line 1 inside the plant produces exactly the readings it produces alone (tested).
6. **The API exposes the grouping without breaking `/line`.** `GET /line` keeps its shape and gains optional fields: `lines: [{lineId, name, machineIds}]` and `lineId` per machine. A one-line config returns one entry. Stream, history, commands, scenario and replay stay machine-based. The dashboard filters by the machines of the selected line. OpenAPI and `schema.gen.ts` are regenerated (ADR 0017).
7. **AI on Lines 2 and 3, honestly labelled.** For each machine, the inference service checks the deployed bundle's schema: the machine kind must be in `schema.kinds` and the sensors must match.
   - **If they match,** the machine gets predictions as on Line 1, and the Prediction carries a new optional field `trainedOnLine`. The dashboard shows "model trained on Line 1 data" for any machine outside that line.
   - **If they don't match,** the machine gets no Prediction and the UI shows "no model for this line".

   The training line comes from `config/inference.yaml` (`trained_on_line: line1`), not from the bundles, so no bundle is rebuilt. Drift detection runs per machine as today: if a line runs outside the training distribution, the drift banner says so.
8. **Dashboard: one plant, a line filter.**
   - Sub-pills Line 1 / Line 2 / Line 3 / All lines on the pages that list machines (Overview, Live Twin, Machines, AI Predictions, Replay), shown only when the plant has more than one line.
   - The choice lives in a small store and in the URL query (`?line=line2`).
   - The 3D hall lays the lines out side by side, each in its own row and labelled, all with live states. The grey decorative extra lines are not built when the plant already has several real lines.
   - Fault injection, STOP and acknowledge act on the machine shown, so they work per line. Replay filters by line.
9. **Performance.**
   - Readings are applied to the stores at most once per animation frame (batched), not one store update per reading.
   - Components read only their own slices through `useStoreSelector`, as the command panel already does.
   - Live charts keep the `liveRefreshMs` throttle.
   - Lite graphics mode keeps working unchanged. In Lite mode the 3D view skips the hall props on the extra lines.

## Consequences

- One-line runs, ML builds, experiments, existing tests and the CI matrix are unaffected. The three-line plant is opt-in: `uv run poe dev --line plant.yaml …`, plus new poe tasks `dev-plant` and `minimal-plant`.
- Minimal mode with three lines replays a JSONL file of all twelve machines (one Reading per line, a format the file adapter already reads), written by `python -m twin_sim plant-replay`. `generate` (per-line ML data) refuses a plant file. `minimal-plant` writes the file on first use.
- A `demo-plant` poe task runs the demo with `plant.yaml`, to show all three lines.
- Predictions on Lines 2 and 3 are a model applied outside the line it was trained on. Its calibration and conformal coverage were measured on Line 1 data only, and the UI says so on every such machine.
- Topic names change for Lines 2 and 3 only. A one-line plant publishes exactly the old topics.
- Not covered: different machine kinds per line, lines that share a machine or buffer, and per-line model training. Each would need its own decision.

## As built (2026-12-09)

Where the implementation differs from the decisions above, or adds to them:

- **Decision 8, the line choice is not in the URL.** It lives in a small store (`lineFilter`, `model.selectLine()`) and is lost on a full reload. A `?line=` query was not needed for the demo and was left out.
- **Decision 8, the 3D layout.** The lines are rows one behind the other, not side by side: each line is `layout.lineSpacing` (8 m) behind the previous one, with an outlined floor area per line and a walkway between the rows. A standing blush sign at the start of each row names the line; clicking it, or picking the line in the selector, flies the camera to a steeper view of that row (`frameLine`, `cameraFlyS` 0.9 s). The other lines fade to `lineTags.otherOpacity` (0.25) and only the picked line's machines carry labels. **Reset view** returns to the picked line's view (or to all lines). With "All lines", labels of STARVED/BLOCKED machines and buffers show on hover only, so twelve tags do not bury the models. The roof is cut away while the camera looks down from above.
- **Decision 9, no per-frame batching of readings.** The store still takes one update per reading. Smoothness came from narrower subscriptions instead: the Overview twin preview computes its layout once per line and memoises each machine model, so a reading redraws only a machine whose state changed (Overview went from 8–26 fps to about 50 fps with twelve machines). Measured on one laptop GPU (Chromium, D3D11): Overview 51 fps (Lite 59), Live Twin about 57 fps (Lite 57–60), no long tasks on Live Twin. Batching remains an option if a larger plant needs it.
- **Decision 9, Lite mode** needs no plant-specific rule: in a plant the decorative extra lines are not built at all.
- **The demo has its own database.** `uv run poe demo` and `demo-plant` store events in `storage.yaml` `demo.database` (`linetwin_demo`) instead of `LINETWIN_PG_DB`, dropped and created again at every start, so each demo starts from an empty store. `--keep-data` keeps it. The launcher refuses to reset the main database; nothing else (dev data, `mlruns/`, `data/`) is touched. Before this, a demo restarted the simulated clock at 00:00 on top of the previous run's events, and old alerts and commands mixed with new ones.
- **Demo speed, shown in the UI.** `--speed N` runs the simulator N times faster than real time (`uv run poe demo-plant --speed 5`). The launcher passes the speed to the backend, `GET /line` reports it as `simulationSpeed`, and the dashboard shows "Simulation 5×" in the title on every page, with a tooltip saying that timestamps, durations and predictions are in machine time. Predictions run on event time, so they are unchanged by the speed; at 5× all twelve machines kept getting predictions, and a bearing fault on L3-CNC-01 reached WARNING 126 s (real time) after it was injected, with the model's alarm about 15 s of machine time before the simulator's WARNING (one run).
