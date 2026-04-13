from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class DetectorArtifacts:
    pipeline: Pipeline
    feature_names: list[str]


def train_detector(rows: list[dict]) -> DetectorArtifacts:
    if not rows:
        raise ValueError("No rows provided for detector training.")
    feature_names = [k for k in rows[0].keys() if k != "label"]
    x = np.array([[row.get(name, np.nan) for name in feature_names] for row in rows], dtype=float)
    y = np.array([int(row["label"]) for row in rows], dtype=int)

    keep_mask = ~np.all(np.isnan(x), axis=0)
    x = x[:, keep_mask]
    feature_names = [name for name, keep in zip(feature_names, keep_mask) if keep]

    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    pipeline.fit(x, y)
    return DetectorArtifacts(pipeline=pipeline, feature_names=feature_names)


def predict_probability(detector: DetectorArtifacts, feature_row: dict[str, float]) -> float:
    x = [[feature_row.get(name, np.nan) for name in detector.feature_names]]
    return float(detector.pipeline.predict_proba(x)[0, 1])


def save_detector(detector: DetectorArtifacts, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": detector.pipeline, "feature_names": detector.feature_names}, output_dir / "detector.joblib")


def load_detector(detector_dir: str | Path) -> DetectorArtifacts:
    payload = joblib.load(Path(detector_dir) / "detector.joblib")
    return DetectorArtifacts(pipeline=payload["pipeline"], feature_names=list(payload["feature_names"]))

