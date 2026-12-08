"""A plant: one or more production lines run side by side (ADR 0033).

A plant file (``config/plant.yaml``) lists line files plus a display name and simulator
settings per line. A plain line file is a plant of one line, so every existing line file keeps
working. :class:`LineConfig` itself is unchanged (its dump is hashed into simulator manifests).

Rules the plant enforces, so the rest of the system can stay keyed by machine ID:

- machine and buffer IDs are unique across the whole plant;
- every line has the same sensor catalog and load ranges;
- every line has the same machine kinds in the same material-flow order, so a scenario written
  for the first line maps onto the others by position, and the models trained on the first
  line's kinds see the same inputs on every line.
"""

from __future__ import annotations

from collections import Counter
from functools import cached_property
from typing import Literal

from pydantic import Field, model_validator

from twin_common.config.line import ConfigModel, LineConfig

LoadRangeName = Literal["low", "medium", "high"]


class LineSimSettings(ConfigModel):
    """What makes a line's simulated data differ from the others (inside the trained ranges)."""

    seed_offset: int = Field(default=0, ge=0, description="Added to the run seed for this line")
    load_ranges: list[LoadRangeName] | None = Field(
        default=None,
        min_length=1,
        description="Load bands this line samples from; None = the scenario's own",
    )


class PlantLineEntry(ConfigModel):
    """One line of a plant file."""

    file: str = Field(min_length=1, description="Line file, relative to the plant file")
    name: str = Field(min_length=1)
    sim: LineSimSettings = LineSimSettings()


class PlantFile(ConfigModel):
    """The YAML layout of a plant file."""

    plant_id: str = Field(min_length=1)
    lines: list[PlantLineEntry] = Field(min_length=1)


class PlantLine(ConfigModel):
    line: LineConfig
    name: str = Field(min_length=1)
    sim: LineSimSettings = LineSimSettings()

    @property
    def line_id(self) -> str:
        return self.line.line_id


class PlantConfig(ConfigModel):
    plant_id: str = Field(min_length=1)
    lines: list[PlantLine] = Field(min_length=1)

    @classmethod
    def single(cls, line: LineConfig, name: str | None = None) -> PlantConfig:
        """A plant of one line (what a plain line file loads as)."""
        return cls(plant_id=line.line_id, lines=[PlantLine(line=line, name=name or line.line_id)])

    @model_validator(mode="after")
    def _consistent(self) -> PlantConfig:
        errors: list[str] = []
        line_ids = [pl.line_id for pl in self.lines]
        machine_ids = [m.id for pl in self.lines for m in pl.line.machines]
        buffer_ids = [b.id for pl in self.lines for b in pl.line.buffers]
        for label, ids in (("line", line_ids), ("machine", machine_ids), ("buffer", buffer_ids)):
            dups = sorted(k for k, n in Counter(ids).items() if n > 1)
            if dups:
                errors.append(f"duplicate {label} id(s) across the plant: {dups}")
        first = self.lines[0].line
        kinds = [m.kind for m in first.machines]
        for pl in self.lines[1:]:
            ln = pl.line
            if ln.sensors != first.sensors:
                errors.append(f"line '{ln.line_id}': sensor catalog differs from '{first.line_id}'")
            if ln.load_ranges != first.load_ranges:
                errors.append(f"line '{ln.line_id}': load ranges differ from '{first.line_id}'")
            other = [m.kind for m in ln.machines]
            if other != kinds:
                errors.append(
                    f"line '{ln.line_id}': machine kinds {[k.value for k in other]} differ from "
                    f"'{first.line_id}' {[k.value for k in kinds]} (same kinds, same order)"
                )
        if errors:
            raise ValueError("\n".join(errors))
        return self

    @property
    def multi(self) -> bool:
        return len(self.lines) > 1

    @cached_property
    def merged(self) -> LineConfig:
        """All machines and buffers as one line config (the backend core works on this).

        A one-line plant returns its line unchanged. Topology keeps each line's chain apart,
        because buffers only link machines of the same line.
        """
        if not self.multi:
            return self.lines[0].line
        first = self.lines[0].line
        return LineConfig(
            line_id=self.plant_id,
            sensors=first.sensors,
            machines=[m for pl in self.lines for m in pl.line.machines],
            buffers=[b for pl in self.lines for b in pl.line.buffers],
            load_ranges=first.load_ranges,
        )

    @cached_property
    def _line_by_machine(self) -> dict[str, str]:
        return {m.id: pl.line_id for pl in self.lines for m in pl.line.machines}

    def line_of(self, machine_id: str) -> str:
        """The line a machine belongs to; KeyError for an unknown machine."""
        return self._line_by_machine[machine_id]

    def get(self, line_id: str) -> PlantLine:
        for pl in self.lines:
            if pl.line_id == line_id:
                return pl
        raise KeyError(line_id)

    def counterparts(self, line_id: str) -> dict[str, str]:
        """First line's machine ID -> the machine at the same position on ``line_id``."""
        target = self.get(line_id).line
        return {
            a.id: b.id for a, b in zip(self.lines[0].line.machines, target.machines, strict=True)
        }
