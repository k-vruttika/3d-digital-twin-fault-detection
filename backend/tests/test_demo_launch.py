"""The demo launch (``uv run poe demo`` / ``demo-plant``): its own database, reset at start unless
``--keep-data``, and the simulator speed reported on GET /line ("Simulation 5x")."""

from __future__ import annotations

import argparse
import asyncio
import secrets
from collections.abc import Coroutine
from typing import Any

import asyncpg
import pytest
from fastapi.testclient import TestClient

from twin_backend import devstack
from twin_backend.api.app import create_app
from twin_backend.runtime import build_runtime
from twin_backend.storage.timescale import drop_database
from twin_backend.testing import REPO_ROOT, TEST_DB_PREFIX, PgService, settings_for
from twin_common.config import TwinSettings, load_storage_config


class FakeProc:
    def poll(self) -> int | None:
        return None

    def terminate(self) -> None: ...

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None: ...


def _launch(argv: list[str]) -> tuple[argparse.Namespace, list[tuple[str, bool]]]:
    """Run the launcher with fakes; returns what the backend got and the database calls."""
    served: list[argparse.Namespace] = []
    prepared: list[tuple[str, bool]] = []

    def prepare(settings: TwinSettings, name: str, *, keep: bool) -> str:
        prepared.append((name, keep))
        return "ok"

    def serve(ns: argparse.Namespace) -> int:
        served.append(ns)
        return 0

    rc = devstack.main(
        argv,
        popen=lambda cmd: FakeProc(),  # type: ignore[arg-type,return-value]
        serve=serve,
        probe=lambda _h, _p: True,
        prepare_db=prepare,
    )
    assert rc == 0
    return served[0], prepared


def test_demo_uses_its_own_database_reset_at_start_and_reports_the_speed() -> None:
    demo_db = load_storage_config(REPO_ROOT / "config" / "storage.yaml").demo
    assert demo_db is not None
    assert demo_db.database != TwinSettings().pg_db  # never the dev database
    ns, prepared = _launch(["--source", "mock", "--demo", "--speed", "5"])
    assert prepared == [(demo_db.database, False)]  # reset
    assert (ns.pg_db, ns.simulation_speed) == (demo_db.database, 5.0)
    _, prepared = _launch(["--source", "mock", "--demo", "--keep-data"])
    assert prepared == [(demo_db.database, True)]
    # plain `dev`: the configured database, untouched
    ns, prepared = _launch(["--source", "mock"])
    assert (prepared, ns.pg_db, ns.simulation_speed) == ([], None, 1.0)
    # no publisher of our own: the speed is unknown
    ns, _ = _launch(["--source", "mock", "--no-sim", "--speed", "5"])
    assert ns.simulation_speed is None


def test_bad_speed_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    assert devstack.main(["--speed", "0"], serve=lambda ns: 0, probe=lambda _h, _p: True) == 2
    assert "--speed" in capsys.readouterr().err


def test_prepare_refuses_the_main_database_and_only_drops_on_reset() -> None:
    settings = TwinSettings()
    with pytest.raises(ValueError, match="main database"):
        devstack.prepare_demo_database(settings, settings.pg_db, keep=False)
    calls: list[str] = []

    def runner(exists: bool) -> Any:
        def run(coro: Coroutine[Any, Any, Any]) -> Any:
            calls.append(getattr(coro, "cr_code").co_name)  # noqa: B009 (not on Coroutine)
            coro.close()
            return exists

        return run

    msg = devstack.prepare_demo_database(settings, "demo_x", keep=False, runner=runner(True))
    assert calls == ["drop_database", "create_database"]
    assert "reset" in msg
    calls.clear()
    devstack.prepare_demo_database(settings, "demo_x", keep=True, runner=runner(True))
    assert calls == ["database_exists"]  # kept: nothing dropped
    calls.clear()
    devstack.prepare_demo_database(settings, "demo_x", keep=True, runner=runner(False))
    assert calls == ["database_exists", "create_database"]


def test_line_reports_the_simulation_speed() -> None:
    rt = build_runtime(settings_for(), root=REPO_ROOT, with_storage=False)
    client = TestClient(create_app(rt, host="127.0.0.1", manage_runtime=False))
    assert client.get("/line").json()["simulationSpeed"] is None
    rt.simulation_speed = 5.0
    assert client.get("/line").json()["simulationSpeed"] == 5.0


@pytest.mark.services
def test_reset_empties_the_demo_database(timescale_db: PgService) -> None:
    settings = TwinSettings(_env_file=REPO_ROOT / ".env")
    name = f"{TEST_DB_PREFIX}demo_{secrets.token_hex(4)}"

    async def write_and_count(dsn: str, write: bool) -> int:
        conn = await asyncpg.connect(dsn)
        try:
            await conn.execute("CREATE TABLE IF NOT EXISTS t (x int)")
            if write:
                await conn.execute("INSERT INTO t VALUES (1)")
            return int(await conn.fetchval("SELECT count(*) FROM t"))
        finally:
            await conn.close()

    dsn = settings.model_copy(update={"pg_db": name}).pg_dsn
    try:
        devstack.prepare_demo_database(settings, name, keep=False)
        assert asyncio.run(write_and_count(dsn, True)) == 1
        devstack.prepare_demo_database(settings, name, keep=True)
        assert asyncio.run(write_and_count(dsn, False)) == 1  # kept
        devstack.prepare_demo_database(settings, name, keep=False)
        assert asyncio.run(write_and_count(dsn, False)) == 0  # reset
    finally:
        asyncio.run(drop_database(settings.pg_dsn, name))
