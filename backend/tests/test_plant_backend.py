"""The backend with a plant of several lines (ADR 0033): model coverage, GET /line grouping,
per-line MQTT topics, OPC UA serving Line 1 only, and the runtime's plant."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from twin_backend.adapters.mqtt import MqttAdapter
from twin_backend.adapters.opcua import UNSERVED_REASON, OpcUaAdapter
from twin_backend.adapters.registry import build_adapter
from twin_backend.api.app import create_app
from twin_backend.clock import SystemClock
from twin_backend.inference.coverage import covered_line, model_coverage
from twin_backend.runtime import build_runtime
from twin_backend.testing import REPO_ROOT, settings_for
from twin_common.config import PlantConfig, load_line_config, load_plant_config, load_sources_config
from twin_common.config.plant import PlantLine
from twin_common.contracts import ScenarioRequest
from twin_common.enums import AckStatus, AdapterKind, CommandType, ScenarioAction
from twin_common.testing import SAMPLE_TS, sample_command

CONFIG = REPO_ROOT / "config"
PLANT = load_plant_config(CONFIG / "plant.yaml")
SOURCES = load_sources_config(CONFIG / "sources.yaml")


def _plant_with_l3_cnc_sensors(sensors: list[str]) -> PlantConfig:
    lines = list(PLANT.lines)
    l3 = lines[2].line
    machines = [
        m.model_copy(
            update={
                "sensors": sensors,
                "sensor_parts": {k: v for k, v in m.sensor_parts.items() if k in sensors},
            }
        )
        if m.id == "L3-CNC-01"
        else m
        for m in l3.machines
    ]
    lines[2] = PlantLine(line=l3.model_copy(update={"machines": machines}), name="Line 3")
    return PlantConfig(plant_id="plant", lines=lines)


# ------------------------------------------------------------------ model coverage
def test_matching_lines_are_covered_and_labelled() -> None:
    cov = model_coverage(PLANT, "line1")
    assert cov.covered == [m.id for m in PLANT.merged.machines]
    assert cov.no_model == {}
    assert cov.trained_on_line == "line1"


def test_one_line_run_is_unlabelled() -> None:
    cov = model_coverage(PlantConfig.single(PLANT.lines[0].line), "line1")
    assert cov.trained_on_line is None  # a one-line run: predictions exactly as before
    assert cov.covered == ["CNV-01", "CNC-01", "INSP-01", "CNV-02"]


def test_machine_with_other_sensors_gets_no_model() -> None:
    cnc = PLANT.lines[0].line.machines[1]
    plant = _plant_with_l3_cnc_sensors([s for s in cnc.sensors if s != "current"])
    cov = model_coverage(plant, "line1")
    assert "L3-CNC-01" not in cov.covered
    assert cov.no_model["L3-CNC-01"].startswith("no model for this line")
    assert "sensors differ" in cov.no_model["L3-CNC-01"]
    # the workers see only the covered machines, and only buffers between them
    line = covered_line(plant.merged, cov.covered)
    assert "L3-CNC-01" not in {m.id for m in line.machines}
    assert all("L3-CNC-01" not in (b.from_machine, b.to_machine) for b in line.buffers)
    assert covered_line(PLANT.merged, model_coverage(PLANT, "line1").covered) is PLANT.merged


def test_unknown_training_line_falls_back_to_the_first() -> None:
    assert model_coverage(PLANT, "nope").trained_on_line == "line1"


# ------------------------------------------------------------------ GET /line, /predict
def _client(**settings: Any) -> TestClient:
    rt = build_runtime(
        settings_for(line_file="plant.yaml", **settings), root=REPO_ROOT, with_storage=False
    )
    assert rt.plant_cfg.multi
    return TestClient(create_app(rt, host="127.0.0.1", manage_runtime=False))


def test_line_groups_machines_by_line() -> None:
    body = _client().get("/line").json()
    assert body["lineId"] == "plant"
    assert [g["lineId"] for g in body["lines"]] == ["line1", "line2", "line3"]
    assert body["lines"][1]["machineIds"] == ["L2-CNV-01", "L2-CNC-01", "L2-INSP-01", "L2-CNV-02"]
    assert all(g["note"] is None for g in body["lines"])
    by_id = {m["id"]: m for m in body["machines"]}
    assert by_id["L3-CNC-01"]["lineId"] == "line3"
    assert by_id["L2-CNV-01"]["name"] == "Line 2 infeed conveyor"
    assert body["topology"]["downstream"]["CNV-02"] is None  # lines are not chained
    assert body["topology"]["upstream"]["L2-CNV-01"] is None


def test_one_line_run_has_one_group() -> None:
    rt = build_runtime(settings_for(), root=REPO_ROOT, with_storage=False)
    body = TestClient(create_app(rt, host="127.0.0.1", manage_runtime=False)).get("/line").json()
    assert body["lineId"] == "line1"
    assert [(g["lineId"], len(g["machineIds"])) for g in body["lines"]] == [("line1", 4)]


def test_predict_off_by_default_in_a_plant() -> None:
    body = _client().get("/predict").json()
    assert body["inference"]["enabled"] is False
    assert body["machines"] == {}


# ------------------------------------------------------------------ adapters
def test_mqtt_topics_per_line() -> None:
    a = build_adapter(
        AdapterKind.MQTT, SOURCES, PLANT.merged, root=REPO_ROOT, clock=SystemClock(), plant=PLANT
    )
    assert isinstance(a, MqttAdapter)
    assert a.prefixes == {"line1": "plant/line1", "line2": "plant/line2", "line3": "plant/line3"}
    assert a.telemetry_filters == [f"plant/line{i}/+/telemetry" for i in (1, 2, 3)]
    assert a.ack_filters == [f"plant/line{i}/+/cmd/ack" for i in (1, 2, 3)]
    assert a.scenario_acks == [f"plant/line{i}/scenario/ack" for i in (1, 2, 3)]
    assert a.prefix_of("L2-CNC-01") == "plant/line2"
    assert a.prefix_of("CNC-01") == "plant/line1"
    assert a.prefix_of(None) == "plant/line1"


def test_mqtt_one_line_keeps_the_configured_prefix() -> None:
    line = load_line_config(CONFIG / "line.yaml")
    a = build_adapter(AdapterKind.MQTT, SOURCES, line, root=REPO_ROOT, clock=SystemClock())
    assert isinstance(a, MqttAdapter)
    assert a.telemetry_filters == ["plant/line1/+/telemetry"]
    assert a.prefix_of("CNC-01") == "plant/line1"


async def test_opcua_serves_line1_and_rejects_the_others() -> None:
    a = build_adapter(
        AdapterKind.OPCUA, SOURCES, PLANT.merged, root=REPO_ROOT, clock=SystemClock(), plant=PLANT
    )
    assert isinstance(a, OpcUaAdapter)
    assert set(a.machine_ids) == {"CNV-01", "CNC-01", "INSP-01", "CNV-02"}
    assert a.unserved_lines == ["line2", "line3"]
    ack = await a.send_command(sample_command(type=CommandType.STOP, machine_id="L2-CNC-01"))
    assert ack.status is AckStatus.REJECTED
    assert ack.reason == UNSERVED_REASON
    req = ScenarioRequest(
        request_id="r1",
        action=ScenarioAction.INJECT_FAULT,
        machine_id="L3-CNV-01",
        fault_type="belt_jam",
        requested_by="olga",
        source="api",
        ts=SAMPLE_TS,
    )
    sack = await a.send_scenario(req)
    assert sack.status is AckStatus.REJECTED
    assert sack.reason == UNSERVED_REASON
    # a Line 1 machine is not refused for its line (here: no server connected)
    ack = await a.send_command(sample_command(type=CommandType.STOP, machine_id="CNC-01"))
    assert ack.reason != UNSERVED_REASON


def test_line_notes_opcua_lines_not_served() -> None:
    srcs = SOURCES.model_copy(update={"active": AdapterKind.OPCUA})
    rt = build_runtime(
        settings_for(line_file="plant.yaml"), root=REPO_ROOT, sources=srcs, with_storage=False
    )
    body = TestClient(create_app(rt, host="127.0.0.1", manage_runtime=False)).get("/line").json()
    notes = {g["lineId"]: g["note"] for g in body["lines"]}
    assert notes["line1"] is None
    assert notes["line2"] is not None
    assert "OPC UA" in notes["line2"]
    assert notes["line3"] == notes["line2"]


def test_predict_lists_machines_without_a_model() -> None:
    from twin_common.config.inference import load_inference_config

    cnc = PLANT.lines[0].line.machines[1]
    plant = _plant_with_l3_cnc_sensors([s for s in cnc.sensors if s != "current"])
    inf = load_inference_config(CONFIG / "inference.yaml").model_copy(update={"enabled": True})
    rt = build_runtime(
        settings_for(),
        root=REPO_ROOT,
        line=plant.merged,
        plant=plant,
        inference_cfg=inf,
        with_storage=False,
    )
    assert rt.inference is not None  # built, not started (no lifespan)
    body = TestClient(create_app(rt, host="127.0.0.1", manage_runtime=False)).get("/predict").json()
    info = body["inference"]
    assert info["trainedOnLine"] == "line1"
    assert list(info["noModel"]) == ["L3-CNC-01"]
    assert "no model for this line" in info["noModel"]["L3-CNC-01"]
    assert "L3-CNC-01" not in body["machines"]
    assert "L2-CNC-01" in body["machines"]
