"""Pydantic request/response models for the Auto-QChem+ API."""
from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class Health(BaseModel):
    status: str = "ok"
    version: str
    engines: List[str] = []
    executor: Optional[str] = None     # the app-default cluster's name, if one is configured
    features: List[str] = []           # enabled optional feature areas (analysis, predict)
    export_max_molecules: int = 0      # cap on one CSV export, so the UI can gate
    # which build is running: stamped at deploy (build.json), else read from git
    commit: Optional[str] = None       # short commit sha
    built_at: Optional[str] = None     # ISO timestamp of the deploy
    dirty: bool = False                # local checkout with uncommitted changes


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
    calc_id: Optional[str] = None       # representative calc for the detail view
    has_descriptors: bool = False


class CalculationIn(BaseModel):
    inchikey: str
    engine: str = Field(description="QM engine, e.g. 'xtb' | 'orca' | 'gaussian' | 'mlip'")
    workflow: str = Field(default="single_point",
                          description="equilibrium | transition_state | single_point")
    conformer_source: str = Field(default="rdkit", description="rdkit | crest — how conformers are generated")
    options: Dict[str, str] = Field(
        default_factory=dict,
        description="engine options: functional, basis, solvent, solvation_model, mlip_model")


class CampaignIn(BaseModel):
    name: Optional[str] = None
    csv: str = Field(description="CSV or newline SMILES list; optional header 'smiles[,name,tags]'")
    engine: str = Field(default="mlip", description="engine to featurize every molecule with")
    workflow: str = Field(default="single_point")
    conformer_source: str = Field(default="rdkit", description="rdkit | crest")
    options: Optional[Dict[str, str]] = None


class ProjectCsvIn(BaseModel):
    csv: str = Field(description="CSV or newline SMILES list; optional header 'smiles[,name,tags]'")


class ProjectCampaignIn(BaseModel):
    """Featurize a whole project. `name` becomes the dataset tag; it defaults to
    the project's own name, so the run is browsable under a label you already know."""
    name: Optional[str] = None
    engine: str = Field(default="orca", description="engine to featurize every molecule with")
    workflow: str = Field(default="single_point")
    conformer_source: str = Field(default="rdkit", description="rdkit | crest")
    options: Optional[Dict[str, str]] = None


class CalculationOut(BaseModel):
    id: str
    inchikey: str
    engine: str
    workflow: str
    status: str
    failure_kind: Optional[str] = None
    energy_h: Optional[float] = None
    remote_job_id: Optional[str] = None
    rmsd_vs_dft: Optional[float] = None   # geometry agreement vs DFT (Å), if benchmarked
    level_of_theory: Optional[str] = None  # DFT method/basis, e.g. PBE1PBE/6-311+G(d,p)//PBE1PBE/6-31G(d)
    conformer_source: Optional[str] = None  # how conformers were generated: rdkit | crest
    mlip_model: Optional[str] = None         # which MLIP potential, e.g. esen-sm | uma-s
    progress: Optional[dict] = None          # live {stage, pct, label} while running; None otherwise
    # provenance for the job queue's Source column
    submitted_by: Optional[str] = None       # user who submitted a single-molecule run
    campaign_id: Optional[str] = None        # set when the job came from a batch campaign
    campaign: Optional[str] = None           # that campaign's name
    tags: List[str] = []                     # the molecule's dataset tags
    can_delete: bool = False                 # may the caller delete this run?
    outputs_bytes: Optional[int] = None      # size of the archived engine outputs, if kept


class Credentials(BaseModel):
    username: str
    password: str


class RegisterIn(Credentials):
    """Creating an account includes accepting the usage agreement (GET /terms)."""
    accept_terms: bool = Field(default=False,
                               description="accept the current acceptable-use & data-sharing agreement")


class TokenOut(BaseModel):
    token: str
    username: str


class ProjectIn(BaseModel):
    name: str
    is_public: bool = False


class ProjectOut(BaseModel):
    id: str
    name: str
    owner: str
    is_public: bool
    shared_with: List[str] = []
    molecules: List[str] = []
    n_molecules: int = 0


class ShareIn(BaseModel):
    username: str


class ProjectMoleculeIn(BaseModel):
    inchikey: str


class Measurement(BaseModel):
    kind: str = Field(description="distance | angle | dihedral | buried_volume | sterimol")
    atoms: List[int] = Field(description="0-based atom indices (2=distance, 3=angle, 4=dihedral)")
    radius: Optional[float] = None  # buried_volume: single radius instead of a scan


class GeometryMeasureIn(BaseModel):
    conformer: int = 0
    measurements: List[Measurement]


class TrainIn(BaseModel):
    target: str = Field(description="descriptor column to predict, or a label for target_values")
    target_values: Optional[Dict[str, float]] = Field(
        default=None, description="optional inchikey -> value (e.g. yield); learned from all descriptors")
    tag: Optional[str] = None
    substructure: Optional[str] = None
    smiles: Optional[str] = None
    preset: str = "all"
    aggregation: str = "mean"
    split: str = Field(default="scaffold", description="scaffold | random")
    test_frac: float = 0.25
    cv_folds: int = 5
    alpha: float = 1.0


class PredictIn(BaseModel):
    target: str
    features: Dict[str, float] = Field(description="feature name -> value")


class PredictOut(BaseModel):
    target: str
    mean: float
    std: float = Field(description="predicted uncertainty (ensemble std)")
    model_version: int
    feature_source: str
