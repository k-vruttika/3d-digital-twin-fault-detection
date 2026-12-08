"""MQTT topic helpers: ``{prefix}/{machineId}/telemetry|state|cmd|cmd/ack`` and the line-level
``{prefix}/scenario`` + ``{prefix}/scenario/ack`` (simulation only, ADR 0015).

A plant of several lines (ADR 0033) puts each line under its own prefix,
``{root}/{lineId}``, where ``root`` is the configured prefix without its last level
(``plant/line1`` -> ``plant``). A one-line plant keeps the configured prefix unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence

DEFAULT_TOPIC_PREFIX = "plant/line1"

_FORBIDDEN = ("/", "+", "#")


def _check_machine_id(machine_id: str) -> str:
    if not machine_id or any(ch in machine_id for ch in _FORBIDDEN):
        raise ValueError(f"invalid machine id for an MQTT topic: {machine_id!r}")
    return machine_id


def _base(prefix: str, machine_id: str) -> str:
    return f"{prefix.rstrip('/')}/{_check_machine_id(machine_id)}"


def telemetry_topic(machine_id: str, prefix: str = DEFAULT_TOPIC_PREFIX) -> str:
    return f"{_base(prefix, machine_id)}/telemetry"


def state_topic(machine_id: str, prefix: str = DEFAULT_TOPIC_PREFIX) -> str:
    return f"{_base(prefix, machine_id)}/state"


def cmd_topic(machine_id: str, prefix: str = DEFAULT_TOPIC_PREFIX) -> str:
    return f"{_base(prefix, machine_id)}/cmd"


def cmd_ack_topic(machine_id: str, prefix: str = DEFAULT_TOPIC_PREFIX) -> str:
    return f"{_base(prefix, machine_id)}/cmd/ack"


def scenario_topic(prefix: str = DEFAULT_TOPIC_PREFIX) -> str:
    return f"{prefix.rstrip('/')}/scenario"


def scenario_ack_topic(prefix: str = DEFAULT_TOPIC_PREFIX) -> str:
    return f"{prefix.rstrip('/')}/scenario/ack"


def line_topic_prefix(prefix: str, line_id: str) -> str:
    """The prefix of one line of a plant: ``plant/line1`` + ``line2`` -> ``plant/line2``."""
    if not line_id or any(ch in line_id for ch in _FORBIDDEN):
        raise ValueError(f"invalid line id for an MQTT topic: {line_id!r}")
    base = prefix.rstrip("/")
    root = base.rsplit("/", 1)[0] if "/" in base else base
    return f"{root}/{line_id}"


def plant_topic_prefixes(prefix: str, line_ids: Sequence[str]) -> dict[str, str]:
    """Line ID -> topic prefix: one line keeps ``prefix``; several get ``{root}/{lineId}``."""
    if len(line_ids) == 1:
        return {line_ids[0]: prefix}
    return {lid: line_topic_prefix(prefix, lid) for lid in line_ids}
