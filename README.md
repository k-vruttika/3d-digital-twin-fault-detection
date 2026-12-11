# Smart 3D Digital Twin Dashboard for Early Fault Detection

LineTwin is a desktop 3D digital twin of a small factory: three production lines with four machines each (conveyor → CNC → inspection → output conveyor). It shows every machine's state live: running, idle (starved or blocked), warning and fault. The data can come from a JSON/CSV file replay, a mock REST/WebSocket server, MQTT, or OPC UA (Line 1 only). Trained models predict faults early and show which part is likely causing them. Operators can send commands such as STOP back to the machines and try what-if changes first.

It was built for the Axtroid "Machine Digital Twin Dashboard" problem statement: a 3D conveyor or CNC station that shows running, idle and fault states, driven by a JSON/CSV file or a mock data server.

**The models are trained on simulator data.** On the real MetroPT-3 dataset, no method warned better than chance (only 4 failures). See [Limitations](#limitations).

![Overview of all three lines with live predictions (dark theme)](docs/images/overview_dark.png)

| Live Twin with all three lines | Prediction with its explanation | Light theme |
|---|---|---|
| ![3D hall with Line 1, Line 2 and Line 3 running](docs/images/twin_dark.png) | ![Predicted WARNING on L2-CNC-01, explained by vibration on the spindle bearing](docs/images/prediction_dark.png) | ![Overview in the light theme, with a fault on CNC-01](docs/images/overview_light.png) |

Screenshots are from `uv run poe demo-plant --speed 5` with live predictions on.

## Tech stack

- **Backend:** Python 3.11 (uv), FastAPI, Pydantic v2, asyncio
- **Data sources:** file replay, mock REST/WebSocket server, MQTT (Mosquitto + aiomqtt), OPC UA (asyncua)
- **Storage:** TimescaleDB (PostgreSQL 16), or SQLite when running without Docker
- **ML:** PyTorch (CPU), scikit-learn, XGBoost, SHAP, Captum, river, MLflow
- **Frontend:** TypeScript, React, Three.js, Chart.js, Vite
- **Tools:** ruff, mypy, pytest, Vitest, ESLint, Playwright, Docker Compose. Every task runs as `uv run poe <task>`; `uv run poe` lists them.

## Quick start (Windows)

Run every command in PowerShell from the repository root.

### Install (once)

```powershell
winget install --id astral-sh.uv -e
winget install --id OpenJS.NodeJS.LTS -e
winget install --id Git.Git -e
winget install --id Docker.DockerDesktop -e    # only for the full demo
```

Open a new PowerShell window, then:

```powershell
git clone https://github.com/k-vruttika/3d-digital-twin-fault-detection.git linetwin
cd linetwin
uv sync --all-packages
uv run poe install
```

uv downloads Python 3.11 itself.

### Minimal mode (no Docker)

Replays a simulated file of all three lines into SQLite. No database server, broker or ML is needed.

```powershell
uv run poe minimal-plant    # terminal 1: backend on http://127.0.0.1:8000
uv run poe frontend         # terminal 2: dashboard on http://127.0.0.1:5173
```

For a single line instead, run `uv run poe sim-quick` once, then `uv run poe minimal`. Minimal mode is read-only, and predictions are off.

### Full demo (Docker, live predictions)

1. **Start Docker Desktop** and wait until the engine is running.

2. **Set an operator API key** (needed for commands and fault injection):

   ```powershell
   Copy-Item .env.example .env
   uv run python -c "import secrets; print(secrets.token_urlsafe(32))"
   notepad .env
   ```

   In `.env`, set `LINETWIN_API_KEYS_OPERATOR=demo:<the generated key>` and save.

3. **Get the trained models** (once). They are not in git. Download `linetwin-bundles-v1.zip` from the repository's **Releases** page and import it:

   ```powershell
   uv run poe import-bundles $HOME\Downloads\linetwin-bundles-v1.zip
   ```

   This checks the files and registers the models in a local `mlruns/` folder. It takes about 15 s.

4. **Start the demo:**

   ```powershell
   uv run poe demo-plant --speed 5
   ```

   This starts the services, the simulator for all three lines, the backend with live predictions, and the dashboard. `--speed 5` runs the simulation five times faster. Each start clears the demo database; add `--keep-data` to keep it. For one line only, use `uv run poe demo`.

5. **Open http://127.0.0.1:5173** and paste the operator key into the status panel. Pick a line at the top, or All lines. To see a warning, go to **Simulation Lab**, inject `bearing_wear` on a CNC machine and watch the AI Predictions page. [docs/demo_script.md](docs/demo_script.md) has a full walkthrough.

Stop with Ctrl+C, then `uv run poe down`.

### Rebuilding the models without the release zip

`mlruns/` and `data/` are not committed. Everything is seeded, so these commands give the same models again:

```powershell
uv run poe dataset                    # simulated runs + ML dataset
uv run poe sim-sensor-faults          # sensor-fault test sets
uv run poe sim-e5                     # runs with a fault type the models never saw
uv run poe train --model gru --seeds 0,1,2
uv run poe train --model xgb --seeds 0,1,2
uv run poe robustness --study e1models --models gru,xgb --skip-existing
uv run poe e5 --study e5_anomaly --models autoencoder --skip-existing
uv run poe up
uv run poe deploy-models
```

This takes a few hours on a laptop CPU and has not been re-run on a clean clone. If a step reports a missing run, use the full versions: `uv run poe train-all`, `uv run poe robustness --study e1models --skip-existing` and `uv run poe e5 --study e5_anomaly --skip-existing`. Details are in [docs/experiments.md](docs/experiments.md).

To make a new release zip from your `mlruns/`, run `uv run poe export-bundles` (writes `dist\linetwin-bundles-v1.zip`).

## Results

The research question: how reliable are the fault warnings when the data is noisy or has gaps, when the machine runs differently from training, or when a fault type was never seen, and does the shown confidence still hold?

The reports are in [`experiments/results/`](experiments/results/): [clean data](experiments/results/E1_clean.md), [robustness](experiments/results/robustness.md), [explanations and unseen faults](experiments/results/e5_explain.md), [real data](experiments/results/real_data.md), [drift](experiments/results/drift.md) and [live inference](experiments/results/live_inference.md). A short summary is at the end of [docs/PROGRESS.md](docs/PROGRESS.md#final-summary-hand-in).

## Limitations

- **Simulator-trained models.** All models, calibration and thresholds come from simulated data. On the real MetroPT-3 dataset, no method warned better than chance (only 4 failures), so early warning on real machines is not shown.
- **Short lead time in the three-line demo.** At `--speed 5`, the model's alarm came only about 15 s of machine time before the simulator's own WARNING in the one run measured.
- **Lines 2 and 3 reuse Line 1's models.** Their predictions are labelled "Model trained on Line 1 data", and calibration was only checked on Line 1.
- **OPC UA serves Line 1 only.**

## Documentation

- [SPEC.md](SPEC.md): project spec and rules
- [docs/setup.md](docs/setup.md): tools, Docker services, configuration
- [docs/architecture.md](docs/architecture.md), [docs/api.md](docs/api.md), [docs/frontend.md](docs/frontend.md), [docs/simulator.md](docs/simulator.md), [docs/experiments.md](docs/experiments.md)
- [docs/demo_script.md](docs/demo_script.md): demo walkthrough
- [docs/adr/](docs/adr/): design decisions
- [docs/PROGRESS.md](docs/PROGRESS.md): development log

## Contributors

- K Vruttika
- Devika Menon

## Development

```powershell
uv sync --all-packages
npm --prefix frontend install
git switch -c my-change
```

Before each commit:

```powershell
uv run poe lint     # ruff, mypy, ESLint, tsc
uv run poe test     # pytest + Vitest
```

- Tests that need Docker skip unless `uv run poe up` is running.
- Browser tests need Chromium: `uv run poe browsers` once.
- The real-time demo tests are opt-in: `uv run poe demo-tests` (about 40 min).
- `uv run poe fmt` fixes formatting.
- CI runs only when started by hand (Actions tab → CI → Run workflow).
- Project rules are in [SPEC.md](SPEC.md): config instead of magic numbers, seeded randomness, no hand-typed results, and minimal mode must work without Docker.
