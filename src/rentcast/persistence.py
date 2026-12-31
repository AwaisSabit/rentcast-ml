"""Save and load a trained model with JSON metadata beside it.

The pickle file is a local build output: it is git-ignored and never
committed. Only load pickle files you produced yourself, because unpickling
untrusted data can run arbitrary code.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

from .training import TrainingResult

BUNDLE_FORMAT = "rentcast-bundle-v1"


@dataclass
class ModelBundle:
    """A loaded pipeline plus the metadata recorded when it was trained."""

    pipeline: object
    metadata: dict


def save_model(result: TrainingResult, path: str | Path) -> tuple[Path, Path]:
    """Save the pipeline as pickle and its metadata as a JSON sidecar."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format": BUNDLE_FORMAT, "pipeline": result.pipeline,
               "metadata": result.metadata()}
    with target.open("wb") as handle:
        pickle.dump(payload, handle)
    sidecar = target.with_suffix(".json")
    sidecar.write_text(json.dumps(result.metadata(), indent=2) + "\n", encoding="utf-8")
    return target, sidecar


def load_model(path: str | Path) -> ModelBundle:
    """Load a bundle saved by :func:`save_model`, checking its format tag."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(
            f"model file not found: {source}. Train first, for example: "
            "rentcast train --model models/rentcast.pkl")
    with source.open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, dict) or payload.get("format") != BUNDLE_FORMAT:
        raise ValueError(f"unrecognised model file format: {source}")
    return ModelBundle(pipeline=payload["pipeline"], metadata=payload.get("metadata", {}))


def read_metadata(path: str | Path) -> dict:
    """Read the JSON sidecar for a model without unpickling anything."""
    sidecar = Path(path).with_suffix(".json")
    if not sidecar.exists():
        raise FileNotFoundError(f"metadata sidecar not found: {sidecar}")
    return json.loads(sidecar.read_text(encoding="utf-8"))
