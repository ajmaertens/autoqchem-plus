"""Pydantic request/response models for the Auto-QChem+ API."""
from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class Health(BaseModel):
    status: str = "ok"
    version: str
    engines: List[str] = []


class MoleculeIn(BaseModel):
    canonical_smiles: str
    inchikey: Optional[str] = None   # derived from SMILES server-side if omitted
    inchi: Optional[str] = None
    formula: Optional[str] = None
    tags: Optional[List[str]] = None  # dataset tags


class MoleculeOut(MoleculeIn):
    pass


class DatasetMolecule(BaseModel):
    inchikey: str
    canonical_smiles: str
    formula: Optional[str] = None
    tags: List[str] = []
    n_calcs: int = 0
    has_descriptors: bool = False


class CalculationIn(BaseModel):
    inchikey: str
    engine: str = Field(description="engine name, e.g. 'xtb' | 'orca' | 'crest'")
    workflow: str = Field(default="single_point",
                          description="equilibrium | transition_state | single_point")


class CalculationOut(BaseModel):
    id: str
    inchikey: str
    engine: str
    workflow: str
    status: str
    failure_kind: Optional[str] = None
    energy_h: Optional[float] = None
    remote_job_id: Optional[str] = None


class PredictIn(BaseModel):
    target: str
    features: Dict[str, float] = Field(description="feature name -> value")


class PredictOut(BaseModel):
    target: str
    mean: float
    std: float = Field(description="predicted uncertainty (ensemble std)")
    model_version: int
    feature_source: str
