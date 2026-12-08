"""Plant config (ADR 0033): config/plant.yaml, one-line plants, cross-line rules, topic prefixes."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from twin_common.config import ConfigError, PlantConfig, load_line_config, load_plant_config
from twin_common.config.plant import PlantLine
from twin_common.topics import line_topic_prefix, plant_topic_prefixes

CONFIG = Path(__file__).resolve().parents[2] / "config"


def test_plant_yaml_has_three_lines_with_unique_machines() -> None:
    plant = load_plant_config(CONFIG / "plant.yaml")
    assert plant.multi
    assert [pl.line_id for pl in plant.lines] == ["line1", "line2", "line3"]
    assert [pl.name for pl in plant.lines] == ["Line 1", "Line 2", "Line 3"]
    merged = plant.merged
    assert merged.line_id == "plant"
    assert len(merged.machines) == 12
    assert len(merged.buffers) == 9
    assert plant.line_of("CNC-01") == "line1"
    assert plant.line_of("L3-INSP-01") == "line3"
    assert plant.counterparts("line2")["CNC-01"] == "L2-CNC-01"
    with pytest.raises(KeyError):
        plant.line_of("NOPE")


def test_line_1_in_the_plant_is_line_yaml_unchanged() -> None:
    plant = load_plant_config(CONFIG / "plant.yaml")
    assert plant.lines[0].line == load_line_config(CONFIG / "line.yaml")
    # lines 2 and 3 differ only in IDs, names, buffer capacities and simulator settings
    l1, l2 = plant.lines[0].line, plant.lines[1].line
    assert [m.kind for m in l2.machines] == [m.kind for m in l1.machines]
    assert l2.sensors == l1.sensors
    assert l2.load_ranges == l1.load_ranges
    assert [b.capacity for b in l2.buffers] != [b.capacity for b in l1.buffers]
    assert plant.lines[1].sim.seed_offset != plant.lines[2].sim.seed_offset


def test_a_line_file_is_a_plant_of_one_line() -> None:
    line = load_line_config(CONFIG / "line.yaml")
    plant = load_plant_config(CONFIG / "line.yaml")
    assert not plant.multi
    assert plant.merged == line  # unchanged, so its dump (and every hash of it) is the same
    assert plant.line_of("CNV-02") == "line1"


def test_load_line_config_of_a_plant_file_is_the_merged_line() -> None:
    merged = load_line_config(CONFIG / "plant.yaml")
    assert merged == load_plant_config(CONFIG / "plant.yaml").merged


def test_duplicate_machine_ids_across_lines_are_rejected() -> None:
    line = load_line_config(CONFIG / "line.yaml")
    other = line.model_copy(update={"line_id": "line2"})  # same machine IDs on a second line
    with pytest.raises(ValueError, match="duplicate machine id"):
        PlantConfig(
            plant_id="p", lines=[PlantLine(line=line, name="A"), PlantLine(line=other, name="B")]
        )


def test_other_machine_kinds_on_a_line_are_rejected(tmp_path: Path) -> None:
    data = yaml.safe_load((CONFIG / "line2.yaml").read_text(encoding="utf-8"))
    data["machines"] = list(reversed(data["machines"]))  # kinds in another order
    data["buffers"] = []
    (tmp_path / "line2.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    (tmp_path / "line.yaml").write_text(
        (CONFIG / "line.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    plant = {
        "plant_id": "p",
        "lines": [{"file": "line.yaml", "name": "A"}, {"file": "line2.yaml", "name": "B"}],
    }
    path = tmp_path / "plant.yaml"
    path.write_text(yaml.safe_dump(plant), encoding="utf-8")
    with pytest.raises(ConfigError, match="machine kinds"):
        load_plant_config(path)


def test_a_missing_line_file_is_a_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "plant.yaml"
    path.write_text(
        yaml.safe_dump({"plant_id": "p", "lines": [{"file": "nope.yaml", "name": "A"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="not found"):
        load_plant_config(path)


def test_topic_prefixes_per_line() -> None:
    assert line_topic_prefix("plant/line1", "line2") == "plant/line2"
    assert line_topic_prefix("plant/line1/", "line3") == "plant/line3"
    assert line_topic_prefix("factory", "line2") == "factory/line2"
    # one line keeps the configured prefix exactly (old topics unchanged)
    assert plant_topic_prefixes("plant/line1", ["line1"]) == {"line1": "plant/line1"}
    assert plant_topic_prefixes("plant/line1", ["line1", "line2"]) == {
        "line1": "plant/line1",
        "line2": "plant/line2",
    }
    with pytest.raises(ValueError, match="invalid line id"):
        line_topic_prefix("plant/line1", "bad/id")
