"""What the runner, the publishers and what-if need from a simulator.

Both :class:`~twin_sim.line.LineSimulator` (one line) and
:class:`~twin_sim.plant.PlantSimulator` (several lines, ADR 0033) provide it.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Protocol

from twin_common.config.line import LineConfig
from twin_common.contracts import Command, CommandAck, Reading
from twin_common.enums import AckStatus
from twin_sim.config import FaultType, SimConfig
from twin_sim.line import MachineDyn, StepFrame
from twin_sim.scenario import RunPlan


class Simulator(Protocol):
    @property
    def line(self) -> LineConfig:
        """All machines (a plant's merged line)."""
        ...

    @property
    def cfg(self) -> SimConfig: ...

    @property
    def plan(self) -> RunPlan:
        """The run plan (a plant: its first line's; duration and start are shared)."""
        ...

    @property
    def t(self) -> float: ...

    def step(self, dt: float = 1.0) -> StepFrame: ...

    def fast_forward(self, seconds: float, record: bool = False) -> list[StepFrame]: ...

    def timestamp(self, t_s: float) -> datetime: ...

    def readings(self, frame: StepFrame) -> list[Reading]: ...

    def apply_command(self, cmd: Command) -> CommandAck: ...

    def inject_fault(
        self, machine_id: str, fault: FaultType, progression_s: float | None = None
    ) -> tuple[AckStatus, str | None]: ...

    def schedule_plan(self, plan: RunPlan) -> int: ...

    def machine(self, machine_id: str) -> MachineDyn: ...

    def snapshot(self) -> Any: ...

    def clone_from(self, snap: Any) -> Simulator:
        """A new simulator in the state of ``snap`` (what-if copies)."""
        ...
