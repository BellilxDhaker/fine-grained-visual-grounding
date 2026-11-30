import csv
import json

import pytest

from src.utils.io import save_markdown_table, save_metrics, save_records


def test_save_metrics_preserves_missing_values(tmp_path):
    json_path, csv_path = save_metrics(
        {"mean_iou": float("nan"), "num_samples": 3}, tmp_path, "sample"
    )
    assert json.loads(json_path.read_text(encoding="utf-8"))["mean_iou"] is None
    assert "mean_iou" in csv_path.read_text(encoding="utf-8")


def test_save_metrics_serializes_nested_metadata_as_json_in_csv(tmp_path):
    _, csv_path = save_metrics({"model_configuration": {"clip": "model-a"}}, tmp_path, "nested")
    with csv_path.open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert json.loads(row["model_configuration"]) == {"clip": "model-a"}


def test_save_records_and_markdown_table(tmp_path):
    records = [{"name": "a|b", "score": float("nan"), "nested": {"x": 1}}]
    json_path = tmp_path / "records.json"
    csv_path = tmp_path / "records.csv"
    save_records(records, json_path, csv_path)
    assert json.loads(json_path.read_text(encoding="utf-8"))[0]["score"] is None
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    table = save_markdown_table(records, tmp_path / "table.md")
    text = table.read_text(encoding="utf-8")
    assert "a\\|b" in text
    assert "n/a" in text


def test_save_markdown_table_rejects_empty_records(tmp_path):
    with pytest.raises(ValueError, match="no records"):
        save_markdown_table([], tmp_path / "empty.md")
