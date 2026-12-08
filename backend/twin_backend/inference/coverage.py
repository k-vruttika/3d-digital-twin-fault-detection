"""Which machines of a plant the deployed models may be applied to (ADR 0033).

The models take one machine's window: its sensors plus the machine-kind one-hot (ADR 0028).
They were trained on one line's simulator data (``inference.yaml`` ``trained_on_line``). A
machine of another line gives the same kind of input when a machine of the training line has
the same kind and the same sensors, in the same order; then the model is applied, and its
predictions say which line it was trained on. Any other machine gets no model, never a
prediction made from inputs the model has not seen.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from twin_common.config.line import LineConfig
from twin_common.config.plant import PlantConfig


@dataclass(frozen=True)
class Coverage:
    covered: list[str]
    no_model: dict[str, str] = field(default_factory=dict)  # machine -> reason
    trained_on_line: str | None = None  # set in a plant of several lines


def model_coverage(plant: PlantConfig, trained_on_line: str) -> Coverage:
    if not plant.multi:  # a one-line run: every machine, as before ADR 0033
        return Coverage([m.id for m in plant.merged.machines])
    try:
        reference = plant.get(trained_on_line).line
    except KeyError:
        reference = plant.lines[0].line
        trained_on_line = reference.line_id
    seen = {(m.kind, tuple(m.sensors)) for m in reference.machines}
    kinds = {m.kind for m in reference.machines}
    covered: list[str] = []
    no_model: dict[str, str] = {}
    for m in plant.merged.machines:
        if (m.kind, tuple(m.sensors)) in seen:
            covered.append(m.id)
        elif m.kind not in kinds:
            no_model[m.id] = (
                f"no model for this line: {m.kind.value} machines are not in "
                f"{trained_on_line}'s training data"
            )
        else:
            no_model[m.id] = (
                f"no model for this line: its sensors differ from {trained_on_line}'s "
                f"{m.kind.value} machines"
            )
    return Coverage(covered, no_model, trained_on_line)


def covered_line(line: LineConfig, covered: list[str]) -> LineConfig:
    """``line`` with only the covered machines (and the buffers between them), for the workers."""
    keep = set(covered)
    if keep == {m.id for m in line.machines}:
        return line
    return LineConfig(
        line_id=line.line_id,
        sensors=line.sensors,
        machines=[m for m in line.machines if m.id in keep],
        buffers=[b for b in line.buffers if b.from_machine in keep and b.to_machine in keep],
        load_ranges=line.load_ranges,
    )
