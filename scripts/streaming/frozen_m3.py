"""Verify the fixed M3 assets before a hardware build or a reference run."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "configs/streaming/m3_freeze.json"


def verify_assets():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for name, expected in manifest["sha256"].items():
        data = (ROOT / name).read_bytes()
        if name.endswith((".json", ".h", ".yaml")):
            data = data.replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Frozen M3 asset changed: {name}")
    return manifest


def patient_test_records(cfg):
    from src.data.splits import check_patient_split

    excluded = json.loads(MANIFEST.read_text(encoding="utf-8"))["exclude_from_test"]
    test = [r for r in cfg["test_records"] if r not in excluded]
    check_patient_split(cfg["calibration_records"] + cfg["train_remaining_records"], cfg["val_records"], test)
    return test


def load_wave_executor():
    from esp_ppq.parser.native import NativeImporter
    from esp_ppq.executor import TorchExecutor

    manifest = verify_assets()
    graph = NativeImporter().build(str(ROOT / manifest["ppq_reference"]))
    return TorchExecutor(graph=graph, device="cpu")


if __name__ == "__main__":
    print(f"Verified {len(verify_assets()['sha256'])} frozen M3 assets")
