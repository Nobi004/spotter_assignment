"""Persist and restore trained pipelines (Phase 5 model artifacts).

A saved artifact bundles *everything inference needs* — the fitted
imputation medians, the fold-fitted category-code mappings, the estimator,
and provenance metadata — so scoring never refits anything (mandate §11:
reproducible artifacts).

Format: a single ``joblib`` file holding ``{"version", "pipeline",
"metadata"}``. ``metadata`` records the feature set, estimator parameters,
training window and library versions, which is what makes a retrained model
auditable rather than an opaque blob.

Determinism: ``save_pipeline`` → ``load_pipeline`` → ``predict`` must return
bit-identical predictions to the in-memory pipeline (tested in
``tests/test_december_model.py``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

ARTIFACT_VERSION = 1


def build_metadata(
    *,
    feature_set_name: str,
    feature_columns: list[str],
    estimator_params: dict[str, Any],
    n_train: int,
    train_start: str,
    train_end: str,
    target_space: str,
) -> dict[str, Any]:
    """Provenance block stored alongside a trained pipeline."""
    import numpy
    import pandas

    versions = {
        "python": __import__("platform").python_version(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
    }
    try:
        import catboost

        versions["catboost"] = catboost.__version__
    except ImportError:  # pragma: no cover - catboost is a hard dep in Phase 4+
        versions["catboost"] = None

    return {
        "feature_set": feature_set_name,
        "feature_columns": list(feature_columns),
        "estimator_params": dict(estimator_params),
        "n_train": int(n_train),
        "train_start": train_start,
        "train_end": train_end,
        "target_space": target_space,
        "versions": versions,
    }


def save_pipeline(
    pipeline: object,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write ``pipeline`` (+ metadata) to ``path``; returns the resolved path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": ARTIFACT_VERSION,
        "pipeline": pipeline,
        "metadata": metadata or {},
    }
    joblib.dump(payload, target)
    return target


def load_pipeline(path: str | Path) -> tuple[object, dict[str, Any]]:
    """Read an artifact written by :func:`save_pipeline`.

    Raises ``ValueError`` on an incompatible artifact version rather than
    attempting a best-effort load.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"model artifact not found: {source}")
    payload = joblib.load(source)
    version = payload.get("version")
    if version != ARTIFACT_VERSION:
        raise ValueError(
            f"unsupported artifact version {version!r} (expected {ARTIFACT_VERSION})"
        )
    metadata = payload.get("metadata") or {}
    return payload["pipeline"], metadata


def write_metadata_json(metadata: dict[str, Any], path: str | Path) -> Path:
    """Sidecar human-readable copy of the metadata (for audit without joblib)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return target
