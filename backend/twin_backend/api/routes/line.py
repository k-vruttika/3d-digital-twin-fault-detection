"""GET /line: the loaded line config (machines, parts, buffers, topology) for the 3D twin."""

from __future__ import annotations

from fastapi import APIRouter

from twin_backend.api.deps import Ctx, Viewer
from twin_backend.api.models import (
    LineBufferModel,
    LineGroupModel,
    LineMachineModel,
    LineResponse,
    MachineLayoutModel,
    SensorSpecModel,
    TopologyModel,
)
from twin_backend.engine.topology import Topology
from twin_common.config.line import LineConfig
from twin_common.config.plant import PlantConfig
from twin_common.enums import AdapterKind

OPCUA_LINE1_ONLY = (
    "no data: the OPC UA source serves line 1 only; use the mock or MQTT source for this line"
)

router = APIRouter(tags=["line"])


def line_response(
    line: LineConfig, plant: PlantConfig | None = None, notes: dict[str, str] | None = None
) -> LineResponse:
    """The line config as the frontend needs it; topology as the twin engine derives it.

    ``plant`` groups the machines by production line (ADR 0033); ``notes`` explain lines
    without data (line id -> text).
    """
    topo = Topology.from_line(line)
    plant = plant if plant is not None else PlantConfig.single(line)
    notes = notes or {}
    return LineResponse(
        lines=[
            LineGroupModel(
                line_id=pl.line_id,
                name=pl.name,
                machine_ids=[m.id for m in pl.line.machines],
                note=notes.get(pl.line_id),
            )
            for pl in plant.lines
        ],
        line_id=line.line_id,
        sensors={
            name: SensorSpecModel(unit=s.unit, min=s.min, max=s.max)
            for name, s in line.sensors.items()
        },
        machines=[
            LineMachineModel(
                id=m.id,
                kind=m.kind,
                name=m.name,
                sensors=list(m.sensors),
                parts=list(m.parts),
                sensor_parts=dict(m.sensor_parts),
                layout=MachineLayoutModel(
                    position=m.layout.position, rotation_deg=m.layout.rotation_deg
                )
                if m.layout is not None
                else None,
                line_id=plant.line_of(m.id),
            )
            for m in line.machines
        ],
        buffers=[
            LineBufferModel(id=b.id, from_=b.from_machine, to=b.to_machine, capacity=b.capacity)
            for b in line.buffers
        ],
        topology=TopologyModel(
            order=list(topo.machine_ids),
            upstream=dict(topo.upstream),
            downstream=dict(topo.downstream),
        ),
    )


@router.get(
    "/line",
    response_model=LineResponse,
    summary="Line layout: machines, kinds, parts, buffers and topology from the line config",
)
async def get_line(ctx: Ctx, _: Viewer) -> LineResponse:
    rt = ctx.runtime
    # the OPC UA source serves the plant's first line only (ADR 0033)
    unserved = (
        [pl.line_id for pl in rt.plant_cfg.lines[1:]]
        if rt.manager.sources.active is AdapterKind.OPCUA
        else []
    )
    notes = dict.fromkeys(unserved, OPCUA_LINE1_ONLY)
    response = line_response(rt.line, rt.plant_cfg, notes)
    response.simulation_speed = rt.simulation_speed
    return response
