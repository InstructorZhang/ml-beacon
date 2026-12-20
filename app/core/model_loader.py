from pathlib import Path
from typing import Any

import joblib


def load_model(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Required artifact not found: {path}")
    with path.open("rb") as artifact_file:
        return joblib.load(artifact_file)
