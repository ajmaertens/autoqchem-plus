"""SqlStore -- durable molecule/calculation/descriptor persistence.

Same code on SQLite (``sqlite:///aqp.db``) and Postgres
(``postgresql+psycopg://...``). Descriptors attach to a conformer per the schema
(single-point calcs get one conformer, index 0). Substructure search is done
app-side with RDKit so it works on SQLite too (Postgres deployments can swap in
the RDKit cartridge later).
"""
from __future__ import annotations

import hashlib
import json
from typing import List, Optional

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from .models import Base, Calculation, Conformer, Descriptor, Method, Molecule, Tag


def method_hash(kind: str, engine: str, **params) -> str:
    payload = json.dumps({"kind": kind, "engine": engine, **params}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class SqlStore:
    def __init__(self, url: str = "sqlite:///aqp.db"):
        self.engine = create_engine(url, future=True)
        Base.metadata.create_all(self.engine)

    # --- molecules / tags ---
    def upsert_molecule(self, inchikey: str, canonical_smiles: str, inchi: str = None,
                        formula: str = None, tags: Optional[List[str]] = None) -> int:
        with Session(self.engine) as s:
            mol = s.scalar(select(Molecule).where(Molecule.inchikey == inchikey))
            if mol is None:
                mol = Molecule(inchikey=inchikey, canonical_smiles=canonical_smiles,
                               inchi=inchi, formula=formula)
                s.add(mol)
            for name in (tags or []):
                tag = s.scalar(select(Tag).where(Tag.name == name)) or Tag(name=name)
                if tag not in mol.tags:
                    mol.tags.append(tag)
            s.commit()
            return mol.id

    def list_molecules(self, tag: Optional[str] = None,
                       substructure: Optional[str] = None) -> List[dict]:
        smarts = None
        if substructure:
            from rdkit import Chem
            smarts = Chem.MolFromSmarts(substructure)
            if smarts is None:
                raise ValueError(f"invalid SMARTS: {substructure}")
        with Session(self.engine) as s:
            rows = []
            for m in s.scalars(select(Molecule)):
                names = [t.name for t in m.tags]
                if tag and tag not in names:
                    continue
                if smarts is not None:
                    from rdkit import Chem
                    rd = Chem.MolFromSmiles(m.canonical_smiles)
                    if not (rd and rd.HasSubstructMatch(smarts)):
                        continue
                rows.append({"inchikey": m.inchikey, "canonical_smiles": m.canonical_smiles,
                             "formula": m.formula, "tags": sorted(names),
                             "n_calcs": len(m.calculations)})
            return rows

    def list_tags(self) -> List[str]:
        with Session(self.engine) as s:
            return sorted(t.name for t in s.scalars(select(Tag)))

    # --- calculations + descriptors ---
    def record_calculation(self, inchikey: str, engine: str, *, kind: str = "dft",
                           workflow: str = "single_point", status: str = "done",
                           energy_h: float = None, executor: str = None,
                           remote_job_id: str = None, descriptors: Optional[list] = None,
                           conformers: Optional[list] = None) -> int:
        with Session(self.engine) as s:
            mol = s.scalar(select(Molecule).where(Molecule.inchikey == inchikey))
            if mol is None:
                raise KeyError(f"unknown molecule {inchikey}")
            mh = method_hash(kind, engine)
            method = s.scalar(select(Method).where(Method.config_hash == mh))
            if method is None:
                method = Method(kind=kind, engine=engine, config_hash=mh)
                s.add(method)
            calc = Calculation(molecule=mol, method=method, workflow=workflow,
                               status=status, energy_h=energy_h, executor=executor,
                               remote_job_id=remote_job_id)
            s.add(calc)
            # single conformer (index 0) carries the single-point descriptors
            conf = Conformer(calculation=calc, conf_index=0, energy=energy_h)
            s.add(conf)
            for d in (descriptors or []):
                s.add(Descriptor(conformer=conf, name=d["name"], scope=d["scope"],
                                 atom_index=d.get("atom_index"), atom_label=d.get("atom_label"),
                                 value=d.get("value"), units=d.get("units")))
            for i, c in enumerate(conformers or [], start=1):
                s.add(Conformer(calculation=calc, conf_index=i, energy=c.get("energy_h"),
                                geometry_blob=c.get("geometry_blob")))
            s.commit()
            return calc.id

    def calculation_descriptors(self, calc_id: int) -> List[dict]:
        with Session(self.engine) as s:
            calc = s.get(Calculation, calc_id)
            if calc is None:
                raise KeyError(calc_id)
            out = []
            for conf in calc.conformers:
                for d in conf.descriptors:
                    out.append({"name": d.name, "scope": d.scope, "atom_index": d.atom_index,
                                "atom_label": d.atom_label, "value": d.value, "units": d.units})
            return out

    def counts(self) -> dict:
        with Session(self.engine) as s:
            return {"molecules": s.scalar(select(func.count(Molecule.id))),
                    "calculations": s.scalar(select(func.count(Calculation.id))),
                    "descriptors": s.scalar(select(func.count(Descriptor.id)))}
