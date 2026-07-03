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
    #: optional real execution backend; when set, submitted calcs actually run
    executor: Optional[object] = None
    engines: Optional[Dict[str, object]] = None      # engine name -> Engine instance
    run_root: Optional[str] = None                   # local dir for job workdirs

    def __post_init__(self) -> None:
        import tempfile

        self._molecules: Dict[str, dict] = {}
        self._jobs = InMemoryJobStore()
        self._registry = InMemoryModelRegistry()
        self._models: Dict[str, _FittedModel] = {}   # target -> fitted predictor
        self._energy: Dict[str, Optional[float]] = {}
        self._descriptors: Dict[str, list] = {}      # calc_id -> [descriptor row dicts]
        self._conformers: Dict[str, list] = {}       # calc_id -> [{energy_h, xyz}]
        self._engines = self.engines or {}
        self.run_root = self.run_root or tempfile.mkdtemp(prefix="aqp_runs_")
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
        # derive identity from SMILES when the caller only supplies structure
        if not payload.get("inchikey"):
            payload = {**payload, **self._identity_from_smiles(payload["canonical_smiles"])}
        self._molecules[payload["inchikey"]] = payload
        return payload

    @staticmethod
    def _identity_from_smiles(smiles: str) -> dict:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"invalid SMILES: {smiles}")
        return {
            "inchikey": Chem.MolToInchiKey(mol),
            "canonical_smiles": Chem.MolToSmiles(mol),
            "inchi": Chem.MolToInchi(mol),
            "formula": rdMolDescriptors.CalcMolFormula(mol),
        }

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
        record = JobRecord(spec=spec, status=JobStatus.CREATED,
                           executor=(self.executor.name if self.executor else "local"),
                           n_submissions=1)
        self._jobs.put(calc_id, record)
        self._energy[calc_id] = None

        if self.executor and engine in self._engines:
            # actually run it, in the background, updating status live
            import threading

            threading.Thread(target=self._run_calc, args=(calc_id, inchikey, engine),
                             daemon=True).start()
        else:
            record.status = JobStatus.SUBMITTED       # skeleton mode: recorded only
        return record

    def _run_calc(self, calc_id: str, inchikey: str, engine: str) -> None:
        """Background: prep geometry, submit to the executor, poll to done, parse."""
        import os

        from ..engines import smiles_to_xyz
        from ..execute import JobStatus as _JS

        record = self._jobs.get(calc_id)
        try:
            workdir = os.path.join(self.run_root, calc_id)
            os.makedirs(workdir, exist_ok=True)
            xyz = os.path.join(workdir, "mol.xyz")
            smiles_to_xyz(self._molecules[inchikey]["canonical_smiles"], xyz, calc_id)

            engine_obj = self._engines[engine]
            spec = engine_obj.build_jobspec(xyz, workdir)
            handle = self.executor.submit(spec)
            record.remote_job_id = handle.job_id
            record.status = _JS.SUBMITTED

            import time
            while True:
                status = self.executor.poll(handle)
                if status in (_JS.DONE, _JS.FAILED):
                    break
                record.status = status            # intermediate (submitted/running) only
                time.sleep(3)

            # Fetch + parse BEFORE flipping to a terminal status, so the API never
            # reports 'done' before the energy is populated (the status would
            # otherwise race ahead of the result the client is waiting for).
            result = self.executor.result(handle, local_dir=os.path.join(workdir, "out"))
            out_dir = result.output_dir or os.path.join(workdir, "out")
            out = engine_obj.parse(result, out_dir)
            self._energy[calc_id] = out.energy_h
            self._descriptors[calc_id] = self._extract_descriptors(engine_obj, out_dir)
            self._conformers[calc_id] = self._collect_conformers(out, out_dir)
            record.failure_kind = result.failure_kind
            record.status = result.status         # terminal now; energy already set
        except Exception as exc:                       # never let a worker thread die silently
            record.status = _JS.FAILED
            record.detail = f"{type(exc).__name__}: {exc}"

    def calculation_energy(self, calc_id: str) -> Optional[float]:
        return self._energy.get(calc_id)

    @staticmethod
    def _extract_descriptors(engine, out_dir: str) -> list:
        """cclib-featurize a finished calc's output into descriptor row dicts.

        Best-effort: engines without a descriptor log (e.g. CREST) or outputs
        cclib can't parse (e.g. ORCA 6.0 vs cclib 1.8) yield an empty list.
        """
        import logging
        import os

        log_name = getattr(engine, "descriptor_log", None)
        if not log_name:
            return []
        path = os.path.join(out_dir, log_name)
        if not os.path.isfile(path):
            return []
        logging.getLogger("cclib").setLevel(logging.CRITICAL)   # silence parse noise
        try:
            from ..featurize import extract
            res = extract(path)
            return [{**d.to_row(), "units": d.units} for d in res.descriptors]
        except Exception:
            return []

    @staticmethod
    def _collect_conformers(out, out_dir: str) -> list:
        """Conformer geometries for the 3D viewer: prefer the CREST ensemble,
        then an optimized geometry, then the input geometry."""
        import os

        from ..engines.inputs import parse_xyz_conformers

        candidates = [
            getattr(out, "ensemble_path", None),     # CREST ensemble (many)
            getattr(out, "geometry_path", None),     # optimized geometry (xtb --opt)
            os.path.join(out_dir, "crest_conformers.xyz"),
            os.path.join(out_dir, "xtbopt.xyz"),
            os.path.join(out_dir, "mol.xyz"),        # input geometry (fallback)
        ]
        for path in candidates:
            if path and os.path.isfile(path):
                confs = parse_xyz_conformers(path)
                if confs:
                    return confs
        return []

    def get_conformers(self, calc_id: str) -> list:
        if self._jobs.get(calc_id) is None:
            raise KeyError(calc_id)
        return self._conformers.get(calc_id, [])

    def get_descriptors(self, calc_id: str) -> list:
        if self._jobs.get(calc_id) is None:
            raise KeyError(calc_id)
        return self._descriptors.get(calc_id, [])

    def descriptors_csv(self, calc_id: str) -> str:
        import csv
        import io

        rows = self.get_descriptors(calc_id)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=["name", "scope", "atom_index",
                                                 "atom_label", "value", "units"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
        return buf.getvalue()

    def get_calculation(self, calc_id: str) -> JobRecord:
        record = self._jobs.get(calc_id)
        if record is None:
            raise KeyError(calc_id)
        return record

    def list_calculations(self) -> List[dict]:
        """All calculations, most recent first (for the job dashboard)."""
        rows = []
        for cid, rec in self._jobs.all().items():
            m = rec.spec.metadata
            rows.append({
                "id": cid, "inchikey": str(m.get("inchikey", "")),
                "engine": str(m.get("engine", "")), "workflow": str(m.get("workflow", "")),
                "status": rec.status.value,
                "failure_kind": rec.failure_kind.value if rec.failure_kind else None,
                "energy_h": self._energy.get(cid), "remote_job_id": rec.remote_job_id,
            })
        return list(reversed(rows))

    def molecule_svg(self, inchikey: str) -> str:
        """2D depiction of a molecule as an SVG string (RDKit, no external deps)."""
        mol_row = self.get_molecule(inchikey)
        from rdkit import Chem
        from rdkit.Chem.Draw import rdMolDraw2D

        mol = Chem.MolFromSmiles(mol_row["canonical_smiles"])
        drawer = rdMolDraw2D.MolDraw2DSVG(320, 240)
        opts = drawer.drawOptions()
        opts.clearBackground = False
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        return drawer.GetDrawingText()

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
