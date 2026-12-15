"""Versioned model registry.

Every trained model records what it was trained on -- target, feature source
(dft|mlip|combined), the ``method`` versions behind those features, the feature
columns, a dataset-snapshot hash, the split, and test metrics -- so any
prediction is reproducible (§5). ``InMemoryModelRegistry`` is the reference
implementation; a Postgres-backed ``model`` table implements the same shape.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ModelRecord:
    model_id: str
    version: int
    target: str
    feature_source: str                       # 'dft' | 'mlip' | 'combined'
    feature_names: list[str]
    dataset_hash: str                         # snapshot of (X, y) it was trained on
    split: str = "scaffold"
    method_ids: list[int] = field(default_factory=list)   # versioned methods behind the features
    metrics: dict[str, float | None] = field(default_factory=dict)
    created_by: str | None = None


class InMemoryModelRegistry:
    """Reference registry: id -> version -> ModelRecord."""

    def __init__(self) -> None:
        self._store: dict[str, dict[int, ModelRecord]] = {}

    def register(self, record: ModelRecord) -> ModelRecord:
        self._store.setdefault(record.model_id, {})[record.version] = record
        return record

    def next_version(self, model_id: str) -> int:
        return max(self._store.get(model_id, {}), default=0) + 1

    def get(self, model_id: str, version: int) -> ModelRecord | None:
        return self._store.get(model_id, {}).get(version)

    def latest(self, model_id: str) -> ModelRecord | None:
        versions = self._store.get(model_id)
        return versions[max(versions)] if versions else None

    def all(self) -> list[ModelRecord]:
        return [rec for versions in self._store.values() for rec in versions.values()]
