"""Several production lines simulated side by side on one clock (ADR 0033).

A :class:`~twin_sim.line.LineSimulator` models one chain with one material source and one sink,
so a plant runs one of them per line and routes commands, injected faults and scheduled events
by machine ID. Every line steps on the same tick and shares the start time, so their Readings
carry the same timestamps.

Each line runs the session's scenario with its machine references mapped by position from the
first line (``CNC-01`` -> ``L2-CNC-01``; the plant config guarantees the same kinds in the same
order), its own seed (run seed + ``seed_offset``) and, optionally, its own load bands.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict

from twin_common.config.line import LineConfig
from twin_common.config.plant import PlantConfig, PlantLine
from twin_common.contracts import Command, CommandAck, Reading
from twin_common.enums import AckStatus
from twin_sim.config import FaultType, ScenarioConfig, SimConfig, check_scenario_compat
from twin_sim.line import LineSimulator, MachineDyn, SimSnapshot, StepFrame
from twin_sim.scenario import RunPlan, make_run_plan

PLANT_SNAPSHOT_VERSION = 1


class PlantSnapshot(BaseModel):
    """Every line's complete state (what-if forks the whole plant)."""

    model_config = ConfigDict(extra="forbid")

    version: int = PLANT_SNAPSHOT_VERSION
    lines: list[SimSnapshot]


def translate_scenario(scenario: ScenarioConfig, mapping: dict[str, str]) -> ScenarioConfig:
    """The scenario with its machine references renamed (unknown ones are kept)."""

    def ren(items: list[Any]) -> list[Any]:
        return [i.model_copy(update={"machine": mapping.get(i.machine, i.machine)}) for i in items]

    return scenario.model_copy(
        update={
            "faults": scenario.faults.model_copy(
                update={"scheduled": ren(scenario.faults.scheduled)}
            ),
            "sensor_faults": scenario.sensor_faults.model_copy(
                update={"scheduled": ren(scenario.sensor_faults.scheduled)}
            ),
            "commands": ren(scenario.commands),
            "speed_changes": ren(scenario.speed_changes),
        }
    )


def line_scenario(scenario: ScenarioConfig, plant: PlantConfig, pl: PlantLine) -> ScenarioConfig:
    """The scenario as it runs on one line of the plant."""
    sc = (
        scenario
        if pl is plant.lines[0]
        else translate_scenario(scenario, plant.counterparts(pl.line_id))
    )
    if pl.sim.load_ranges is not None:
        sc = sc.model_copy(update={"load_ranges": list(pl.sim.load_ranges)})
    return sc


def _filtered(plan: RunPlan, ids: set[str]) -> RunPlan:
    return plan.model_copy(
        update={
            "fault_events": [e for e in plan.fault_events if e.machine in ids],
            "sensor_fault_events": [e for e in plan.sensor_fault_events if e.machine in ids],
            "commands": [c for c in plan.commands if c.machine in ids],
        }
    )


class PlantSimulator:
    def __init__(self, plant: PlantConfig, sim: SimConfig, sims: list[LineSimulator]) -> None:
        if len(sims) != len(plant.lines):
            raise ValueError("one LineSimulator per plant line is needed")
        self.plant = plant
        self._cfg = sim
        self.sims = sims
        self._by_machine = {m: s for s in sims for m in s.ids}

    @classmethod
    def build(
        cls,
        plant: PlantConfig,
        sim: SimConfig,
        scenario: ScenarioConfig,
        seed: int,
        run_index: int = 0,
    ) -> PlantSimulator:
        """One simulator per line; raises ConfigError if the scenario does not fit a line."""
        sims: list[LineSimulator] = []
        start = None
        for pl in plant.lines:
            sc = line_scenario(scenario, plant, pl)
            check_scenario_compat(sc, sim, pl.line)
            plan = make_run_plan(sc, sim, pl.line, seed + pl.sim.seed_offset, run_index)
            # one clock for the whole plant
            if start is None:
                start = plan.start_ts
            else:
                plan = plan.model_copy(update={"start_ts": start})
            sims.append(LineSimulator(pl.line, sim, plan))
        return cls(plant, sim, sims)

    # ------------------------------------------------------------------ the Simulator protocol

    @property
    def line(self) -> LineConfig:
        return self.plant.merged

    @property
    def cfg(self) -> SimConfig:
        return self._cfg

    @property
    def plan(self) -> RunPlan:
        return self.sims[0].plan

    @property
    def t(self) -> float:
        return self.sims[0].t

    def _sim(self, machine_id: str) -> LineSimulator:
        # an unknown machine goes to the first line, which rejects it with a clear reason
        return self._by_machine.get(machine_id, self.sims[0])

    def step(self, dt: float = 1.0) -> StepFrame:
        frames = [s.step(dt) for s in self.sims]
        return StepFrame(t_s=frames[0].t_s, samples=[x for f in frames for x in f.samples])

    def fast_forward(self, seconds: float, record: bool = False) -> list[StepFrame]:
        frames: list[StepFrame] = []
        for _ in range(round(seconds)):
            frame = self.step(1.0)
            if record:
                frames.append(frame)
        return frames

    def timestamp(self, t_s: float) -> datetime:
        return self.sims[0].timestamp(t_s)

    def readings(self, frame: StepFrame) -> list[Reading]:
        # LineSimulator.readings only uses the frame and the shared clock
        return self.sims[0].readings(frame)

    def apply_command(self, cmd: Command) -> CommandAck:
        return self._sim(cmd.machine_id).apply_command(cmd)

    def inject_fault(
        self, machine_id: str, fault: FaultType, progression_s: float | None = None
    ) -> tuple[AckStatus, str | None]:
        return self._sim(machine_id).inject_fault(machine_id, fault, progression_s)

    def schedule_plan(self, plan: RunPlan) -> int:
        """A plan made for the merged line: each line takes the events of its own machines."""
        return sum(s.schedule_plan(_filtered(plan, set(s.ids))) for s in self.sims)

    def snapshot(self) -> PlantSnapshot:
        return PlantSnapshot(lines=[s.snapshot() for s in self.sims])

    def restore(self, snap: PlantSnapshot) -> None:
        if snap.version != PLANT_SNAPSHOT_VERSION:
            raise ValueError(f"unsupported plant snapshot version {snap.version}")
        if len(snap.lines) != len(self.sims):
            raise ValueError("snapshot belongs to a plant with another number of lines")
        for s, ls in zip(self.sims, snap.lines, strict=True):
            s.restore(ls)

    def clone_from(self, snap: Any) -> PlantSimulator:
        if not isinstance(snap, PlantSnapshot):
            raise TypeError("a plant simulator needs a PlantSnapshot")
        sims = [
            LineSimulator.from_snapshot(pl.line, self._cfg, ls)
            for pl, ls in zip(self.plant.lines, snap.lines, strict=True)
        ]
        return PlantSimulator(self.plant, self._cfg, sims)

    def machine(self, machine_id: str) -> MachineDyn:
        return self._by_machine[machine_id].machine(machine_id)
