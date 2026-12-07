import json

import numpy as np
import pytest

from fvg.utils.io import save_metrics, save_records


@pytest.mark.parametrize("experiment_id", ["../escape", "a/b", "a\\b", "", ".", ".."])
def test_save_metrics_rejects_unsafe_experiment_id(tmp_path, experiment_id):
    with pytest.raises(ValueError, match="Invalid experiment_id"):
        save_metrics({"score": 1.0}, tmp_path, experiment_id)


def test_save_metrics_converts_numpy_values_recursively(tmp_path):
    json_path, _ = save_metrics(
        {
            "array": np.array([1.0, np.nan]),
            "scalar": np.int64(3),
            "nested": {"infinite": np.float32("inf")},
        },
        tmp_path,
        "numpy",
    )
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["array"] == [1.0, None]
    assert payload["scalar"] == 3
    assert payload["nested"]["infinite"] is None


def test_save_records_accepts_an_empty_collection(tmp_path):
    json_path = tmp_path / "empty.json"
    csv_path = tmp_path / "empty.csv"
    save_records([], json_path, csv_path)
    assert json.loads(json_path.read_text(encoding="utf-8")) == []
    assert csv_path.is_file()
