"""A plant of three lines through the backend (ADR 0033), no services needed.

1. Mock server: a simulated plant at 20x speed; STOP on a Line 2 machine and a fault injected
   on Line 3 act on that line only, and GET /line groups the machines by line.
2. Minimal mode: the plant replay file (JSONL, python -m twin_sim plant-replay) on SQLite
   brings every machine of every line live.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from twin_backend.__main__ import build_for_mode
from twin_backend.api.app import create_app
from twin_backend.api.server import ServerHandle
from twin_backend.runtime import Runtime, build_runtime
from twin_backend.testing import REPO_ROOT, settings_for, storage_config
from twin_common.config import load_plant_config
from twin_common.config.sources import SourcesConfig
from twin_common.enums import AdapterKind
from twin_sim.__main__ import main as sim_main
from twin_sim.config import load_scenario, load_sim_config
from twin_sim.plant import PlantSimulator
from twin_sim.publishers.http import ServerHandle as SimServerHandle
from twin_sim.publishers.mock_server import create_app as create_mock_app
from twin_sim.publishers.session import SimSession

CONFIG = REPO_ROOT / "config"
SPEED = 20.0
WAIT_S = 60.0
OP_KEY = "plant-operator-key-0123456789"
KEYS: dict[str, Any] = {"api_keys_operator": SecretStr(f"olga:{OP_KEY}")}
LINES = {
    "line1": ["CNV-01", "CNC-01", "INSP-01", "CNV-02"],
    "line2": ["L2-CNV-01", "L2-CNC-01", "L2-INSP-01", "L2-CNV-02"],
    "line3": ["L3-CNV-01", "L3-CNC-01", "L3-INSP-01", "L3-CNV-02"],
}
ALL = [m for ids in LINES.values() for m in ids]


async def poll(fn: Callable[[], Awaitable[Any]], what: str, timeout: float = WAIT_S) -> Any:
    deadline = time.monotonic() + timeout
    last: Any = None
    while time.monotonic() < deadline:
        last = await fn()
        if last:
            return last
        await asyncio.sleep(0.1)
    pytest.fail(f"timed out waiting for {what} (last: {last!r})")


async def states(c: httpx.AsyncClient) -> dict[str, str]:
    body = (await c.get("/machines")).json()
    return {m["machineId"]: m["state"] for m in body["machines"]}


@asynccontextmanager
async def plant_stack(sources: SourcesConfig, tmp: Path) -> AsyncIterator[tuple[Runtime, Any]]:
    plant = load_plant_config(CONFIG / "plant.yaml")
    scenario = load_scenario(CONFIG / "scenarios" / "e2e_quiet.yaml")
    sim = PlantSimulator.build(plant, load_sim_config(CONFIG / "simulator.yaml"), scenario, 7)
    session = SimSession(sim, SPEED, 20_000)
    session.scenario_dir = CONFIG / "scenarios"
    sim_server = SimServerHandle(create_mock_app(session))
    await sim_server.start()
    assert sources.mock is not None
    srcs = sources.model_copy(
        update={
            "active": AdapterKind.MOCK,
            "mock": sources.mock.model_copy(update={"base_url": sim_server.base_url}),
            "reconnect": sources.reconnect.model_copy(
                update={"initial_s": 0.1, "max_s": 0.5, "jitter": 0.0}
            ),
        }
    )
    session.start()
    base = storage_config()
    st = base.model_copy(
        update={"sqlite": base.sqlite.model_copy(update={"path": str(tmp / "plant.sqlite")})}
    )
    rt = build_runtime(
        settings_for(line_file="plant.yaml", **KEYS), root=REPO_ROOT, sources=srcs, storage_cfg=st
    )
    api = ServerHandle(create_app(rt))
    await api.start()
    op = httpx.AsyncClient(base_url=api.base_url, headers={"X-API-Key": OP_KEY}, timeout=30)
    try:
        yield rt, op
    finally:
        await op.aclose()
        await api.stop()
        await sim_server.stop()
        await session.stop()


async def test_plant_commands_and_faults_stay_on_their_line(
    sources_cfg: SourcesConfig, tmp_path: Path
) -> None:
    async with plant_stack(sources_cfg, tmp_path) as (rt, op):
        assert rt.plant_cfg.multi
        line = (await op.get("/line")).json()
        assert [(g["lineId"], g["machineIds"]) for g in line["lines"]] == list(LINES.items())
        assert [g["name"] for g in line["lines"]] == ["Line 1", "Line 2", "Line 3"]
        assert {m["id"]: m["lineId"] for m in line["machines"]} == {
            m: lid for lid, ids in LINES.items() for m in ids
        }

        async def all_running() -> bool:
            s = await states(op)
            return all(s.get(m) == "RUNNING" for m in ALL)

        await poll(all_running, "all 12 machines RUNNING")

        # STOP on Line 2's CNC: Line 2 blocks and starves, Lines 1 and 3 keep running
        r = await op.post(
            "/commands",
            json={
                "machineId": "L2-CNC-01",
                "type": "STOP",
                "params": {},
                "idempotencyKey": uuid.uuid4().hex,
            },
        )
        assert r.status_code == 200, r.text
        assert r.json()["status"] == "EXECUTED", r.json()
        want = {"L2-CNC-01": "IDLE", "L2-CNV-01": "BLOCKED", "L2-INSP-01": "STARVED"}

        async def line2_stopped() -> dict[str, str] | None:
            s = await states(op)
            return s if all(s[m] == v for m, v in want.items()) else None

        s = await poll(line2_stopped, "Line 2 stopped and propagated")
        assert all(s[m] == "RUNNING" for m in LINES["line1"] + LINES["line3"]), s

        # a fault injected on Line 3's infeed conveyor faults only that machine
        r = await op.post(
            "/scenario",
            json={"action": "INJECT_FAULT", "machineId": "L3-CNV-01", "faultType": "belt_jam"},
        )
        assert r.status_code == 200, r.text
        assert r.json()["acks"][0]["status"] == "EXECUTED", r.json()

        async def l3_fault() -> dict[str, str] | None:
            s = await states(op)
            return s if s["L3-CNV-01"] == "FAULT" else None

        s = await poll(l3_fault, "L3-CNV-01 FAULT")
        assert all(s[m] == "RUNNING" for m in LINES["line1"]), s
        assert s["L2-CNC-01"] == "IDLE"


def test_minimal_mode_serves_the_plant_replay(tmp_path: Path) -> None:
    replay = tmp_path / "plant.jsonl"
    assert (
        sim_main(
            [
                "plant-replay",
                "--line",
                str(CONFIG / "plant.yaml"),
                "--scenario",
                str(CONFIG / "scenarios" / "e2e_quiet.yaml"),
                "--duration",
                "60",
                "--out",
                str(replay),
            ]
        )
        == 0
    )
    rows = [json.loads(x) for x in replay.read_text(encoding="utf-8").splitlines()]
    assert {r["machineId"] for r in rows} == set(ALL)
    assert len(rows) == 60 * len(ALL)

    async def run() -> dict[str, str]:
        rt = build_for_mode(
            "minimal",
            settings=settings_for(line_file="plant.yaml"),
            root=REPO_ROOT,
            file_path=str(replay),
            replay_speed=50.0,
            loop=False,
            sqlite_path=str(tmp_path / "m.sqlite"),
        )
        api = ServerHandle(create_app(rt))
        await api.start()
        try:
            async with httpx.AsyncClient(base_url=api.base_url, timeout=30) as c:

                async def live() -> dict[str, str] | None:
                    s = await states(c)
                    return s if all(s.get(m) == "RUNNING" for m in ALL) else None

                result: dict[str, str] = await poll(live, "all 12 machines live from the replay")
                return result
        finally:
            await api.stop()

    assert set(asyncio.run(run())) == set(ALL)
