"""PlantSimulator (ADR 0033): lines on one clock, routing by machine ID, line 1 unchanged."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path

import pytest

from twin_common.config import load_line_config, load_plant_config
from twin_common.config.sources import ReconnectConfig
from twin_common.contracts import Command, Reading
from twin_common.enums import AckStatus, CommandType, MachineState
from twin_common.whatif import WhatIfSimRequest
from twin_sim.config import FaultType, SimConfig, load_scenario
from twin_sim.line import LineSimulator
from twin_sim.plant import PlantSimulator, line_scenario, translate_scenario
from twin_sim.publishers.mqtt import MqttPublisher, MqttPublisherOptions
from twin_sim.publishers.session import SessionOptions, SimSession
from twin_sim.scenario import make_run_plan
from twin_sim.whatif import run_fork, take_fork

SEED = 11


def _plant_sim(
    config_dir: Path, sim_cfg: SimConfig, scenario: str = "quick.yaml"
) -> PlantSimulator:
    plant = load_plant_config(config_dir / "plant.yaml")
    sc = load_scenario(config_dir / "scenarios" / scenario)
    return PlantSimulator.build(plant, sim_cfg, sc, SEED)


def _readings(sim: PlantSimulator | LineSimulator, seconds: int) -> list[Reading]:
    out: list[Reading] = []
    for _ in range(seconds):
        out.extend(sim.readings(sim.step(1.0)))
    return out


def _cmd(machine_id: str, ctype: CommandType, ts: datetime, key: str) -> Command:
    return Command(
        command_id=key,
        idempotency_key=key,
        machine_id=machine_id,
        type=ctype,
        params={},
        issued_by="test",
        ts=ts,
    )


def test_all_lines_tick_together_with_their_own_data(config_dir: Path, sim_cfg: SimConfig) -> None:
    sim = _plant_sim(config_dir, sim_cfg)
    rows = _readings(sim, 60)
    machines = {r.machine_id for r in rows}
    assert len(machines) == 12
    # one clock: every machine reports at the same timestamps
    ts_by_machine = {
        m: [r.ts for r in rows if r.machine_id == m] for m in ("CNC-01", "L2-CNC-01", "L3-CNC-01")
    }
    assert ts_by_machine["CNC-01"] == ts_by_machine["L2-CNC-01"] == ts_by_machine["L3-CNC-01"]
    # their own seeds and load bands: the data differs
    temps = {
        m: [r.temp for r in rows if r.machine_id == m] for m in ("CNC-01", "L2-CNC-01", "L3-CNC-01")
    }
    assert temps["CNC-01"] != temps["L2-CNC-01"] != temps["L3-CNC-01"]


def test_same_seed_same_plant_run(config_dir: Path, sim_cfg: SimConfig) -> None:
    a = _readings(_plant_sim(config_dir, sim_cfg), 120)
    b = _readings(_plant_sim(config_dir, sim_cfg), 120)
    assert a == b


def test_line_1_in_the_plant_runs_exactly_as_alone(config_dir: Path, sim_cfg: SimConfig) -> None:
    line = load_line_config(config_dir / "line.yaml")
    sc = load_scenario(config_dir / "scenarios" / "quick.yaml")
    alone = LineSimulator(line, sim_cfg, make_run_plan(sc, sim_cfg, line, SEED, 0))
    ids = {m.id for m in line.machines}
    in_plant = [r for r in _readings(_plant_sim(config_dir, sim_cfg), 300) if r.machine_id in ids]
    assert in_plant == _readings(alone, 300)


def test_scenarios_map_to_each_line_by_position(config_dir: Path) -> None:
    plant = load_plant_config(config_dir / "plant.yaml")
    sc = load_scenario(config_dir / "scenarios" / "default.yaml")
    assert any(s.machine == "CNC-01" for s in sc.speed_changes)
    l2 = line_scenario(sc, plant, plant.lines[1])
    assert {s.machine for s in l2.speed_changes} == {"L2-CNC-01"}
    assert l2.load_ranges == ["medium", "high"]
    assert line_scenario(sc, plant, plant.lines[0]) is sc  # line 1 runs the scenario as written
    assert translate_scenario(sc, {}) == sc


def test_stop_on_line_2_stops_only_line_2(config_dir: Path, sim_cfg: SimConfig) -> None:
    sim = _plant_sim(config_dir, sim_cfg, "e2e_quiet.yaml")
    _readings(sim, 30)
    ack = sim.apply_command(_cmd("L2-CNC-01", CommandType.STOP, sim.timestamp(sim.t), "stop-l2"))
    assert ack.status is AckStatus.EXECUTED
    last: dict[str, MachineState] = {}
    for r in _readings(sim, 900):
        last[r.machine_id] = r.state
    assert last["L2-CNC-01"] is not MachineState.RUNNING
    assert last["L2-CNV-01"] is MachineState.BLOCKED
    assert last["L2-INSP-01"] is MachineState.STARVED
    for m in ("CNV-01", "CNC-01", "INSP-01", "L3-CNV-01", "L3-CNC-01", "L3-INSP-01"):
        assert last[m] is MachineState.RUNNING, m


def test_injected_faults_and_unknown_machines_are_routed(
    config_dir: Path, sim_cfg: SimConfig
) -> None:
    sim = _plant_sim(config_dir, sim_cfg, "e2e_quiet.yaml")
    _readings(sim, 5)
    assert sim.inject_fault("L3-CNC-01", FaultType.BEARING_WEAR) == (AckStatus.EXECUTED, None)
    assert sim.machine("L3-CNC-01") is sim.sims[2].machine("L3-CNC-01")
    status, reason = sim.inject_fault("NOPE-01", FaultType.BEARING_WEAR)
    assert status is AckStatus.REJECTED
    assert "unknown machine" in (reason or "")
    ack = sim.apply_command(_cmd("NOPE-01", CommandType.STOP, sim.timestamp(sim.t), "nope"))
    assert ack.status is AckStatus.REJECTED


def test_schedule_plan_gives_each_line_its_own_events(config_dir: Path, sim_cfg: SimConfig) -> None:
    sim = _plant_sim(config_dir, sim_cfg, "e2e_quiet.yaml")
    sc = load_scenario(config_dir / "scenarios" / "cnc_stop.yaml")
    plan = make_run_plan(sc, sim_cfg, sim.line, SEED, 0)
    before = [len(s.events) for s in sim.sims]
    n = sim.schedule_plan(plan)
    after = [len(s.events) for s in sim.sims]
    assert n == sum(a - b for a, b in zip(after, before, strict=True)) > 0
    assert after[1:] == before[1:]  # cnc_stop names line 1's machines only


def test_snapshot_clone_continues_identically(config_dir: Path, sim_cfg: SimConfig) -> None:
    sim = _plant_sim(config_dir, sim_cfg)
    _readings(sim, 50)
    copy = sim.clone_from(sim.snapshot())
    assert _readings(copy, 60) == _readings(sim, 60)
    with pytest.raises(TypeError):
        sim.clone_from(sim.sims[0].snapshot())


def test_whatif_forks_the_whole_plant(config_dir: Path, sim_cfg: SimConfig) -> None:
    sim = _plant_sim(config_dir, sim_cfg, "e2e_quiet.yaml")
    _readings(sim, 20)
    fork = take_fork(sim)
    req = WhatIfSimRequest(
        machine_id="L2-CNC-01", type=CommandType.STOP, params={}, horizon_s=60, history_s=10
    )
    res = run_fork(sim, fork, req, [])
    assert res.action_status is AckStatus.EXECUTED
    base = {r.machine_id for r in res.baseline}
    assert "L3-CNC-01" in base
    assert "CNC-01" in base
    changed = [r for r in res.scenario if r.machine_id == "L2-CNC-01"]
    assert changed[-1].state is not MachineState.RUNNING


def _session(config_dir: Path, line: str) -> SimSession:
    return SimSession.from_options(
        SessionOptions(
            line_path=config_dir / line,
            scenario_path=config_dir / "scenarios" / "e2e_quiet.yaml",
            sim_config_path=config_dir / "simulator.yaml",
            seed=SEED,
        )
    )


def test_session_builds_a_plant_from_a_plant_file(config_dir: Path) -> None:
    plant = _session(config_dir, "plant.yaml")
    assert isinstance(plant.sim, PlantSimulator)
    assert plant.plant.multi
    assert len(plant.machine_ids) == 12
    one = _session(config_dir, "line.yaml")
    assert isinstance(one.sim, LineSimulator)
    assert not one.plant.multi


def _mqtt_opts(prefix: str) -> MqttPublisherOptions:
    return MqttPublisherOptions(
        host="127.0.0.1",
        port=1883,
        topic_prefix=prefix,
        qos=1,
        keepalive_s=30,
        client_id="t",
        reconnect=ReconnectConfig(initial_s=0.1, max_s=1.0, multiplier=2.0, jitter=0.0, seed=1),
        command_timeout_s=1.0,
        buffer_size=10,
    )


def test_mqtt_topics_per_line(config_dir: Path) -> None:
    async def make(line: str) -> MqttPublisher:  # the publisher builds asyncio objects
        return MqttPublisher(_session(config_dir, line), _mqtt_opts("plant/line1"))

    plant = asyncio.run(make("plant.yaml"))
    assert plant.prefixes == {
        "line1": "plant/line1",
        "line2": "plant/line2",
        "line3": "plant/line3",
    }
    assert plant.prefix_of("CNC-01") == "plant/line1"
    assert plant.prefix_of("L2-CNC-01") == "plant/line2"
    assert plant.prefix_of("UNKNOWN") == "plant/line1"
    one = asyncio.run(make("line.yaml"))
    assert one.prefixes == {"line1": "plant/line1"}  # one line: the old topics exactly


def test_plant_replay_cli_writes_every_machine(config_dir: Path, tmp_path: Path) -> None:
    from twin_sim.__main__ import main

    out = tmp_path / "plant.jsonl"
    assert (
        main(
            [
                "plant-replay",
                "--line",
                str(config_dir / "plant.yaml"),
                "--duration",
                "5",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    rows = [Reading.model_validate_json(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert len({r.machine_id for r in rows}) == 12
    assert all(r.ts.tzinfo is UTC or r.ts.utcoffset() is not None for r in rows)
    # generate builds per-line ML data and refuses a plant
    assert (
        main(["generate", "--line", str(config_dir / "plant.yaml"), "--out", str(tmp_path / "g")])
        == 2
    )
