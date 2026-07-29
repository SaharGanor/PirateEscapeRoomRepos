"""Persistence for a full experiment run: config, seed, metrics and exports.

Every run gets a unique ``run_id`` directory under ``results/`` containing:
  - ``config.json``      the exact hyperparameters and map configuration used
  - ``summary.json``     start/end time, evaluation metrics, software versions
  - ``training_metrics.csv``  the full per-episode training history
This is what "Export Results" and "Reproduce Run" operate on.
"""

from __future__ import annotations

import io
import json
import os
import platform
import sys
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import pandas as pd

from config.defaults import RESULTS_DIR
from training.metrics import EvaluationMetrics, TrainingMetrics


def new_run_id(room_key: str, algorithm: str) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    short_uuid = uuid.uuid4().hex[:6]
    return f"{room_key}_{algorithm}_{timestamp}_{short_uuid}"


def _software_versions() -> Dict[str, str]:
    versions = {"python": sys.version.split()[0], "platform": platform.platform()}
    for pkg in ("numpy", "pandas", "torch", "streamlit"):
        try:
            module = __import__(pkg)
            versions[pkg] = getattr(module, "__version__", "unknown")
        except ImportError:
            versions[pkg] = "not installed"
    return versions


@dataclass
class RunResult:
    run_id: str
    room: str
    algorithm: str
    hyperparameters: Dict[str, Any]
    map_config: Dict[str, Any] = field(default_factory=dict)
    seed: Optional[int] = None
    start_time: str = ""
    end_time: str = ""
    training_metrics: Optional[TrainingMetrics] = None
    evaluation_metrics: Optional[EvaluationMetrics] = None
    software_versions: Dict[str, str] = field(default_factory=_software_versions)
    notes: str = ""

    def run_dir(self) -> str:
        path = os.path.join(RESULTS_DIR, self.run_id)
        os.makedirs(path, exist_ok=True)
        return path

    def save(self) -> str:
        directory = self.run_dir()

        config_payload = {
            "run_id": self.run_id,
            "room": self.room,
            "algorithm": self.algorithm,
            "hyperparameters": self.hyperparameters,
            "map_config": self.map_config,
            "seed": self.seed,
        }
        with open(os.path.join(directory, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config_payload, f, indent=2, default=str)

        summary_payload = {
            "run_id": self.run_id,
            "room": self.room,
            "algorithm": self.algorithm,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "seed": self.seed,
            "evaluation_metrics": self.evaluation_metrics.to_dict() if self.evaluation_metrics else None,
            "software_versions": self.software_versions,
            "notes": self.notes,
        }
        with open(os.path.join(directory, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2, default=str)

        if self.training_metrics is not None:
            self._write_training_csv(directory)

        return directory

    def _write_training_csv(self, directory: str) -> None:
        metrics_dict = self.training_metrics.to_dict()
        # elapsed_seconds is scalar metadata, not a per-episode column.
        columns = {k: v for k, v in metrics_dict.items() if isinstance(v, list)}
        if not columns:
            return
        path = os.path.join(directory, "training_metrics.csv")
        # Columns may have different lengths (e.g. a room-specific custom
        # metric logged less often); pandas pads the shorter ones with NaN.
        pd.DataFrame({k: pd.Series(v) for k, v in columns.items()}).to_csv(path, index=False)

    @classmethod
    def load(cls, run_id: str) -> "RunResult":
        directory = os.path.join(RESULTS_DIR, run_id)
        with open(os.path.join(directory, "config.json"), "r", encoding="utf-8") as f:
            config_payload = json.load(f)
        summary_payload = {}
        summary_path = os.path.join(directory, "summary.json")
        if os.path.exists(summary_path):
            with open(summary_path, "r", encoding="utf-8") as f:
                summary_payload = json.load(f)

        training_metrics = None
        csv_path = os.path.join(directory, "training_metrics.csv")
        if os.path.exists(csv_path):
            training_metrics = _read_training_csv(csv_path)

        return cls(
            run_id=run_id,
            room=config_payload["room"],
            algorithm=config_payload["algorithm"],
            hyperparameters=config_payload["hyperparameters"],
            map_config=config_payload.get("map_config", {}),
            seed=config_payload.get("seed"),
            start_time=summary_payload.get("start_time", ""),
            end_time=summary_payload.get("end_time", ""),
            training_metrics=training_metrics,
            software_versions=summary_payload.get("software_versions", {}),
            notes=summary_payload.get("notes", ""),
        )

    def export_zip_bytes(self) -> bytes:
        """Bundle the run directory (config, summary, metrics CSV, and any
        saved episodes / checkpoints already written to disk) into an
        in-memory ZIP for the "Export Results" download button.
        """
        directory = self.run_dir()
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, _dirs, files in os.walk(directory):
                for fname in files:
                    full_path = os.path.join(root, fname)
                    arcname = os.path.relpath(full_path, directory)
                    zf.write(full_path, arcname=os.path.join(self.run_id, arcname))
        return buffer.getvalue()


def _read_training_csv(path: str) -> TrainingMetrics:
    frame = pd.read_csv(path)
    d: Dict[str, list] = {}
    for col in frame.columns:
        if col in ("episode", "length"):
            d[col] = frame[col].fillna(0).astype(int).tolist()
        elif col == "success":
            d[col] = frame[col].astype(bool).tolist()
        else:
            d[col] = frame[col].tolist()
    return TrainingMetrics.from_dict(d)


def list_runs() -> list[str]:
    if not os.path.isdir(RESULTS_DIR):
        return []
    return sorted(
        d for d in os.listdir(RESULTS_DIR) if os.path.isdir(os.path.join(RESULTS_DIR, d))
    )
