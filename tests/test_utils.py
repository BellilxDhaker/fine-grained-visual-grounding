import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.utils.checkpoint import checkpoint_info, require_checkpoint
from src.utils.device import device_metadata, get_device
from src.utils.reproducibility import set_seed


class FakeCuda:
    def __init__(self, available=False, count=1):
        self.available = available
        self.count = count

    def is_available(self):
        return self.available

    def device_count(self):
        return self.count

    def get_device_name(self, index):
        return f"fake-gpu-{index}"

    def get_device_properties(self, index):
        return SimpleNamespace(total_memory=1024)


def fake_torch(cuda=None, mps_available=False):
    cuda = cuda or FakeCuda()
    mps = SimpleNamespace(is_available=lambda: mps_available)
    return SimpleNamespace(
        __version__="test-torch",
        version=SimpleNamespace(cuda="12.0"),
        cuda=cuda,
        backends=SimpleNamespace(mps=mps),
        device=lambda value: SimpleNamespace(
            index=int(value.split(":")[1]) if ":" in value else (0 if value.startswith("cuda") else None)
        ),
    )


def test_get_device_auto_and_explicit_devices(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch())
    assert get_device() == "cpu"
    assert get_device("cpu") == "cpu"
    monkeypatch.setitem(sys.modules, "torch", fake_torch(mps_available=True))
    assert get_device("auto") == "mps"
    monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda=FakeCuda(available=True, count=2)))
    assert get_device("cuda:1") == "cuda:1"


def test_get_device_rejects_unsupported_requests(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch())
    with pytest.raises(ValueError, match="Unsupported device"):
        get_device("bogus")
    with pytest.raises(RuntimeError, match="CUDA"):
        get_device("cuda")
    with pytest.raises(RuntimeError, match="MPS"):
        get_device("mps")
    monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda=FakeCuda(available=True, count=1)))
    with pytest.raises(RuntimeError, match="index"):
        get_device("cuda:5")


def test_device_metadata_reports_torch_and_gpu_information(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda=FakeCuda(available=True, count=1)))
    metadata = device_metadata("cuda:0")
    assert metadata["device"] == "cuda:0"
    assert metadata["torch_version"] == "test-torch"
    assert metadata["gpu_name"] == "fake-gpu-0"


def test_checkpoint_info_resolves_paths_and_require_checkpoint_validates(tmp_path):
    checkpoint = tmp_path / "model.pt"
    assert checkpoint_info(checkpoint)["available"] is False
    with pytest.raises(FileNotFoundError):
        require_checkpoint(checkpoint)
    checkpoint.write_text("weights", encoding="utf-8")
    info = checkpoint_info(checkpoint)
    assert info["available"] is True
    assert info["path"] == str(checkpoint.resolve())
    assert require_checkpoint(checkpoint) == checkpoint.resolve()


def test_checkpoint_info_rejects_empty_paths():
    with pytest.raises(ValueError):
        checkpoint_info("")


def test_set_seed_delegates_to_torch_and_validates_seed(monkeypatch):
    calls = []
    cuda = FakeCuda()
    cuda.manual_seed_all = lambda seed: calls.append(("cuda", seed))
    fake = fake_torch(cuda=cuda)
    fake.manual_seed = lambda seed: calls.append(("manual", seed))
    fake.backends.cudnn = SimpleNamespace()
    fake.use_deterministic_algorithms = lambda value: calls.append(("deterministic", value))
    monkeypatch.setitem(sys.modules, "torch", fake)
    set_seed(7, deterministic=True)
    assert ("manual", 7) in calls
    assert ("deterministic", True) in calls
    with pytest.raises(ValueError, match="non-negative"):
        set_seed(-1)
