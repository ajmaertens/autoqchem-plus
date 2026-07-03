"""Service layer -- the business logic behind the API.

This is where the Auto-QChem+ modules meet: molecule storage, the executor job
store (``execute``), the model registry + fitted predictors (``model``), and the
engine catalog (``engines``). The API (``app.py``) is a thin HTTP shell over this;
a Python client or an agentic pipeline can call these methods directly. The
in-memory stores are the reference implementations; Postgres-backed versions
implement the same shapes.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..execute import InMemoryJobStore, JobRecord, JobSpec, JobStatus
from ..model import BootstrapEnsembleRegressor
from ..model.registry import InMemoryModelRegistry, ModelRecord


class MoleculeNotFound(KeyError):
    pass


class ModelNotFound(KeyError):
    pass


class MissingFeatures(ValueError):
    def __init__(self, missing: List[str]):
        super().__init__(f"missing required features: {sorted(missing)}")
        self.missing = sorted(missing)


@dataclass
class _FittedModel:
    model: BootstrapEnsembleRegressor
    feature_names: List[str]
    record: ModelRecord


@dataclass
class Services:
    api_key: Optional[str] = field(default_factory=lambda: os.environ.get("AUTOQCHEM_API_KEY"))
    known_engines: Tuple[str, ...] = ("xtb", "orca", "crest")

    def __post_init__(self) -> None:
        self._molecules: Dict[str, dict] = {}
        self._jobs = InMemoryJobStore()
        self._registry = InMemoryModelRegistry()
        self._models: Dict[str, _FittedModel] = {}   # target -> fitted predictor
        self._counter = 0

    # --- molecules (read open / write gated) ---
    def list_molecules(self) -> List[dict]:
        return list(self._molecules.values())

    def get_molecule(self, inchikey: str) -> dict:
        try:
            return self._molecules[inchikey]
        except KeyError as exc:
            raise MoleculeNotFound(inchikey) from exc

    def add_molecule(self, payload: dict) -> dict:
        self._molecules[payload["inchikey"]] = payload
        return payload

    # --- calculations ---
    def submit_calculation(self, inchikey: str, engine: str, workflow: str) -> JobRecord:
        if inchikey not in self._molecules:
            raise MoleculeNotFound(inchikey)
        if engine not in self.known_engines:
            raise ValueError(f"unknown engine {engine!r}; known: {self.known_engines}")
        self._counter += 1
        calc_id = f"calc-{self._counter}"
        spec = JobSpec(name=calc_id, command=[engine],  # placeholder; real cmd built by the engine
                       metadata={"inchikey": inchikey, "engine": engine, "workflow": workflow})
        record = JobRecord(spec=spec, status=JobStatus.SUBMITTED, executor="local",
                           n_submissions=1)
        self._jobs.put(calc_id, record)
        return record  # note: skeleton records the calc; execution is wired via execute.run_engine

    def get_calculation(self, calc_id: str) -> JobRecord:
        record = self._jobs.get(calc_id)
        if record is None:
            raise KeyError(calc_id)
        return record

    def calculation_id(self, record: JobRecord) -> str:
        for k, v in self._jobs.all().items():
            if v is record:
                return k
        raise KeyError("record not in store")

    # --- models / prediction ---
    def register_model(self, target: str, model: BootstrapEnsembleRegressor,
                       feature_names: List[str], record: ModelRecord) -> None:
        self._registry.register(record)
        self._models[target] = _FittedModel(model, list(feature_names), record)

    def predict(self, target: str, features: Dict[str, float]) -> Tuple[float, float, ModelRecord]:
        fitted = self._models.get(target)
        if fitted is None:
            raise ModelNotFound(target)
        missing = [n for n in fitted.feature_names if n not in features]
        if missing:
            raise MissingFeatures(missing)
        x = [[features[n] for n in fitted.feature_names]]
        mean, std = fitted.model.predict(x)
        return float(mean[0]), float(std[0]), fitted.record
