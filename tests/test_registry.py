import json

import pytest

from fvg.registry import RunRegistry, hash_paths


def test_registry_records_lists_and_replaces_runs(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "model.yaml").write_text("clip: {}\n", encoding="utf-8")
    dataset = tmp_path / "manifest.json"
    dataset.write_text("{}", encoding="utf-8")
    registry = RunRegistry(tmp_path)
    record = registry.record(
        "run-1",
        "fvg infer",
        dataset_paths=[dataset],
        device="cpu",
        metrics={"localization": {"mean_box_iou": 0.5}},
        artifacts={"run_dir": "outputs/runs/run-1"},
    )
    assert record.config_fingerprint
    assert registry.get("run-1").device == "cpu"
    assert registry.summary_rows()[0]["mean_box_iou"] == 0.5
    registry.record(
        "run-1",
        "fvg evaluate",
        dataset_paths=[dataset],
        metrics={"localization": {"mean_box_iou": 0.7}},
        replace=True,
    )
    runs = registry.runs()
    assert len(runs) == 1
    assert runs[0].metrics["localization"]["mean_box_iou"] == 0.7
    assert json.loads(registry.path.read_text(encoding="utf-8").strip())["run_id"] == "run-1"


def test_registry_rejects_duplicates_and_invalid_ids(tmp_path):
    registry = RunRegistry(tmp_path)
    registry.record("run-1", "command")
    with pytest.raises(ValueError, match="already registered"):
        registry.record("run-1", "command")
    with pytest.raises(ValueError, match="Invalid run_id"):
        registry.record("../escape", "command")
    with pytest.raises(KeyError):
        registry.get("missing")


def test_hash_paths_changes_when_content_changes(tmp_path):
    path = tmp_path / "data.json"
    path.write_text("a", encoding="utf-8")
    first = hash_paths([path])
    path.write_text("b", encoding="utf-8")
    assert hash_paths([path]) != first
