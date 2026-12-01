from pathlib import Path
import yaml


def write_dataset_yaml(project_root: Path, *, calibration: bool = False) -> Path:
    """Write a machine-local Ultralytics YAML so no absolute path is hard-coded."""
    project_root = Path(project_root).resolve()
    dataset_dir = project_root / "dataset"
    config_dir = project_root / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "path": str(dataset_dir),
        "train": "images/train",
        # Calibration reads the validation split by default. Point it at the
        # training images so test images remain completely untouched.
        "val": "images/train" if calibration else "images/val",
        "test": "images/test",
        "names": {0: "defect"},
    }
    filename = "calibration.yaml" if calibration else "dataset.yaml"
    config_path = config_dir / filename
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config_path
