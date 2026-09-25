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
from typing import Dict, List, Optional

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from .models import AppState, Base, Calculation, Conformer, Descriptor, Method, Molecule, Tag


def method_hash(kind: str, engine: str, **params) -> str:
    payload = json.dumps({"kind": kind, "engine": engine, **params}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class SqlStore:
    def __init__(self, url: str = "sqlite:///aqp.db"):
        self.engine = create_engine(url, future=True)
        Base.metadata.create_all(self.engine)
        self._ensure_columns()

    def _ensure_columns(self) -> None:
        """Additive migration for pre-moderation DBs (the 58k legacy db, demo dbs):
        create_all() doesn't ALTER existing tables, so add the new molecule columns
        if absent. Existing rows -> visibility='public' (they're the canonical set)."""
        from sqlalchemy import inspect, text
        insp = inspect(self.engine)
        cols = {c["name"] for c in insp.get_columns("molecule")}
        ccols = {c["name"] for c in insp.get_columns("calculation")}
        stmts = []
        if "visibility" not in cols:
            stmts.append("ALTER TABLE molecule ADD COLUMN visibility VARCHAR DEFAULT 'public'")
        if "contributor" not in cols:
            stmts.append("ALTER TABLE molecule ADD COLUMN contributor VARCHAR")
        if "level_of_theory" not in ccols:
            stmts.append("ALTER TABLE calculation ADD COLUMN level_of_theory VARCHAR")
        if "conformer_source" not in ccols:
            stmts.append("ALTER TABLE calculation ADD COLUMN conformer_source VARCHAR")
        if "submitted_by" not in ccols:
            stmts.append("ALTER TABLE calculation ADD COLUMN submitted_by VARCHAR")
        if "outputs_blob" not in ccols:
            stmts.append("ALTER TABLE calculation ADD COLUMN outputs_blob VARCHAR")
        if "outputs_bytes" not in ccols:
            stmts.append("ALTER TABLE calculation ADD COLUMN outputs_bytes INTEGER")
        # FK indexes are NOT auto-created for pre-existing tables (create_all only
        # covers new tables). Without ix_descriptor_conformer_id, the lazy corpus'
        # per-calc descriptor fetch full-scans the multi-million-row descriptor
        # table (~3s each) -- the cause of the slow analysis/detail pages at 58k.
        stmts.append("CREATE INDEX IF NOT EXISTS ix_descriptor_conformer_id ON descriptor (conformer_id)")
        stmts.append("CREATE INDEX IF NOT EXISTS ix_calculation_molecule_id ON calculation (molecule_id)")
        if stmts:
            with self.engine.begin() as conn:
                for stmt in stmts:
                    conn.execute(text(stmt))

    # --- molecules / tags ---
    def upsert_molecule(self, inchikey: str, canonical_smiles: str, inchi: str = None,
                        formula: str = None, tags: Optional[List[str]] = None,
                        visibility: Optional[str] = None, contributor: Optional[str] = None) -> int:
        with Session(self.engine) as s:
            mol = s.scalar(select(Molecule).where(Molecule.inchikey == inchikey))
            if mol is None:
                mol = Molecule(inchikey=inchikey, canonical_smiles=canonical_smiles,
                               inchi=inchi, formula=formula,
                               visibility=visibility or "public", contributor=contributor)
                s.add(mol)
            else:
                if visibility == "public":             # public wins; never downgrade
                    mol.visibility = "public"
                if contributor and not mol.contributor:
                    mol.contributor = contributor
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

    @staticmethod
    def _apply_filters(stmt, tag, smiles, formula, viewer=None, q=None,
                       level_of_theory=None, conformer_source=None):
        # tags.any() -> correlated EXISTS, so no join row multiplication in counts
        if tag:
            stmt = stmt.where(Molecule.tags.any(Tag.name == tag))
        if formula:
            stmt = stmt.where(Molecule.formula == formula)
        if smiles:
            stmt = stmt.where(Molecule.canonical_smiles.ilike(f"%{smiles}%"))
        # Narrow a tag to ONE method so the selection is internally consistent:
        # a tag can span years of submissions at different levels of theory.
        if level_of_theory:
            stmt = stmt.where(Molecule.calculations.any(
                Calculation.level_of_theory == level_of_theory))
        if conformer_source:
            stmt = stmt.where(Molecule.calculations.any(
                Calculation.conformer_source == conformer_source))
        if q:
            # free-text search across the identifiers a chemist actually types:
            # formula, SMILES, InChIKey, and tag name
            like = f"%{q}%"
            stmt = stmt.where(Molecule.formula.ilike(like)
                              | Molecule.canonical_smiles.ilike(like)
                              | Molecule.inchikey.ilike(like)
                              | Molecule.tags.any(Tag.name.ilike(like)))
        # moderation: the shared corpus is public-only; a viewer additionally sees
        # their own staged (private) molecules. viewer="*" -> no filter (admin/all).
        if viewer == "*":
            pass
        elif viewer:
            stmt = stmt.where((Molecule.visibility == "public") |
                              (Molecule.contributor == viewer))
        else:
            stmt = stmt.where(Molecule.visibility == "public")
        return stmt

    def list_molecules_page(self, tag: Optional[str] = None, smiles: Optional[str] = None,
                            formula: Optional[str] = None, limit: int = 50,
                            cursor: Optional[str] = None, viewer: Optional[str] = None,
                            q: Optional[str] = None, level_of_theory: Optional[str] = None,
                            conformer_source: Optional[str] = None) -> List[dict]:
        """One keyset-paginated page, ordered by inchikey. ``cursor`` is the last
        inchikey of the previous page (``WHERE inchikey > cursor``) -- flat cost at
        1M, unlike OFFSET. Substructure is NOT applied here; it's an app-side
        filter on the returned page (the Postgres RDKit cartridge does it in-DB at
        scale -- see docs/modernization/scaling.md)."""
        with Session(self.engine) as s:
            stmt = self._apply_filters(select(Molecule), tag, smiles, formula, viewer, q,
                                       level_of_theory, conformer_source)
            if cursor:
                stmt = stmt.where(Molecule.inchikey > cursor)
            stmt = stmt.order_by(Molecule.inchikey).limit(limit)
            return [{"inchikey": m.inchikey, "canonical_smiles": m.canonical_smiles,
                     "formula": m.formula, "tags": sorted(t.name for t in m.tags),
                     "n_calcs": len(m.calculations), "visibility": m.visibility,
                     "contributor": m.contributor} for m in s.scalars(stmt)]

    def count_molecules(self, tag: Optional[str] = None, smiles: Optional[str] = None,
                        formula: Optional[str] = None, viewer: Optional[str] = None,
                        q: Optional[str] = None, level_of_theory: Optional[str] = None,
                        conformer_source: Optional[str] = None) -> int:
        with Session(self.engine) as s:
            stmt = self._apply_filters(select(func.count(Molecule.id)), tag, smiles, formula,
                                       viewer, q, level_of_theory, conformer_source)
            return int(s.scalar(stmt) or 0)

    def set_public(self, inchikey: str, tag: Optional[str] = None) -> bool:
        """Promote a molecule into the canonical corpus (visibility=public) and
        optionally apply a tag -- the admin-approval step (moderation.md)."""
        with Session(self.engine) as s:
            mol = s.scalar(select(Molecule).where(Molecule.inchikey == inchikey))
            if mol is None:
                return False
            mol.visibility = "public"
            if tag:
                t = s.scalar(select(Tag).where(Tag.name == tag)) or Tag(name=tag)
                if t not in mol.tags:
                    mol.tags.append(t)
            s.commit()
            return True

    def delete_molecule(self, inchikey: str) -> bool:
        """Remove a molecule and everything under it (calcs -> conformers ->
        descriptors cascade via the ORM relationships). Returns False if absent."""
        with Session(self.engine) as s:
            mol = s.scalar(select(Molecule).where(Molecule.inchikey == inchikey))
            if mol is None:
                return False
            s.delete(mol)
            s.commit()
            return True

    def remove_tag(self, tag: str) -> int:
        """Retire a dataset label: drop the tag from every molecule and delete the
        tag row itself. Molecules and calculations are untouched. Returns how many
        molecules were detached."""
        with Session(self.engine) as s:
            t = s.scalar(select(Tag).where(Tag.name == tag))
            if t is None:
                return 0
            n = len(t.molecules)
            t.molecules.clear()          # drops the molecule_tag rows
            s.delete(t)
            s.commit()
            return n

    def delete_calculation(self, external_id: str) -> bool:
        """Remove ONE calculation and everything under it (conformers, descriptors
        cascade via the ORM relationships), leaving the molecule and its other
        calculations intact. Returns False if there is no such calc."""
        with Session(self.engine) as s:
            calc = s.scalar(
                select(Calculation).where(Calculation.external_id == external_id))
            if calc is None:
                return False
            s.delete(calc)
            s.commit()
            return True

    def list_tags(self) -> List[str]:
        with Session(self.engine) as s:
            return sorted(t.name for t in s.scalars(select(Tag)))

    # --- calculations + descriptors ---
    def record_calculation(self, inchikey: str, engine: str, *, kind: str = "dft",
                           workflow: str = "single_point", status: str = "done",
                           energy_h: float = None, executor: str = None,
                           remote_job_id: str = None, descriptors: Optional[list] = None,
                           conformers: Optional[list] = None, external_id: str = None,
                           level_of_theory: str = None, conformer_source: str = None,
                           failure_kind: str = None, submitted_by: str = None,
                           outputs_blob: str = None, outputs_bytes: int = None) -> int:
        with Session(self.engine) as s:
            mol = s.scalar(select(Molecule).where(Molecule.inchikey == inchikey))
            if mol is None:
                raise KeyError(f"unknown molecule {inchikey}")
            mh = method_hash(kind, engine)
            method = s.scalar(select(Method).where(Method.config_hash == mh))
            if method is None:
                method = Method(kind=kind, engine=engine, config_hash=mh)
                s.add(method)
            calc = Calculation(molecule=mol, method=method, workflow=workflow, status=status,
                               energy_h=energy_h, executor=executor, remote_job_id=remote_job_id,
                               external_id=external_id, level_of_theory=level_of_theory,
                               conformer_source=conformer_source, failure_kind=failure_kind,
                               submitted_by=submitted_by, outputs_blob=outputs_blob,
                               outputs_bytes=outputs_bytes)
            s.add(calc)
            # conformer 0 always exists and carries the (aggregated) descriptors + its
            # geometry; extra conformers carry their own geometries for the 3D viewer.
            geoms = conformers or [{}]
            conf0 = None
            for i, c in enumerate(geoms):
                conf = Conformer(calculation=calc, conf_index=i, energy=c.get("energy_h"),
                                 geometry_xyz=c.get("xyz"))
                s.add(conf)
                if i == 0:
                    conf0 = conf
            for d in (descriptors or []):
                s.add(Descriptor(conformer=conf0, name=d["name"], scope=d["scope"],
                                 atom_index=d.get("atom_index"), atom_label=d.get("atom_label"),
                                 value=d.get("value"), units=d.get("units")))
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

    def is_empty(self) -> bool:
        with Session(self.engine) as s:
            return s.scalar(select(func.count(Molecule.id))) == 0

    # --- hydration: rebuild an in-memory Services working set from the DB ---
    def hydrate(self) -> dict:
        """All molecules + calculations (with descriptors + conformer geometries)."""
        with Session(self.engine) as s:
            molecules = [{"inchikey": m.inchikey, "canonical_smiles": m.canonical_smiles,
                          "inchi": m.inchi, "formula": m.formula,
                          "visibility": m.visibility, "contributor": m.contributor,
                          "tags": sorted(t.name for t in m.tags)}
                         for m in s.scalars(select(Molecule))]
            calculations = []
            for calc in s.scalars(select(Calculation)):
                confs = sorted(calc.conformers, key=lambda c: c.conf_index)
                descriptors = [{"name": d.name, "scope": d.scope, "atom_index": d.atom_index,
                                "atom_label": d.atom_label, "value": d.value, "units": d.units}
                               for d in (confs[0].descriptors if confs else [])]
                geoms = [{"energy_h": c.energy, "xyz": c.geometry_xyz}
                         for c in confs if c.geometry_xyz]
                calculations.append({
                    "external_id": calc.external_id, "inchikey": calc.molecule.inchikey,
                    "engine": calc.method.engine if calc.method else "",
                    "workflow": calc.workflow, "status": calc.status,
                    "failure_kind": calc.failure_kind, "energy_h": calc.energy_h,
                    "executor": calc.executor, "remote_job_id": calc.remote_job_id,
                    "level_of_theory": calc.level_of_theory, "conformer_source": calc.conformer_source,
                    "submitted_by": calc.submitted_by,
                    "outputs_blob": calc.outputs_blob, "outputs_bytes": calc.outputs_bytes,
                    "descriptors": descriptors, "conformers": geoms})
            return {"molecules": molecules, "calculations": calculations}

    def get_molecule(self, inchikey: str) -> Optional[dict]:
        """One molecule's metadata (no calcs) -- for lazy read-through."""
        with Session(self.engine) as s:
            m = s.scalar(select(Molecule).where(Molecule.inchikey == inchikey))
            if m is None:
                return None
            return {"inchikey": m.inchikey, "canonical_smiles": m.canonical_smiles,
                    "inchi": m.inchi, "formula": m.formula,
                    "visibility": m.visibility, "contributor": m.contributor,
                    "tags": sorted(t.name for t in m.tags)}

    def hydrate_light(self) -> dict:
        """Molecules + LIGHT calc summaries: no descriptor rows or geometries, just
        a ``has_descriptors`` flag. For a lazy corpus that keeps the small working
        set resident and loads heavy per-calc data on demand (scaling.md P4)."""
        from .models import Conformer
        with Session(self.engine) as s:
            molecules = [{"inchikey": m.inchikey, "canonical_smiles": m.canonical_smiles,
                          "inchi": m.inchi, "formula": m.formula,
                          "visibility": m.visibility, "contributor": m.contributor,
                          "tags": sorted(t.name for t in m.tags)}
                         for m in s.scalars(select(Molecule))]
            # one query: which calcs have >=1 descriptor (via their conformers)
            with_desc = set(s.scalars(
                select(Conformer.calculation_id)
                .join(Descriptor, Descriptor.conformer_id == Conformer.id).distinct()))
            calcs = [{"external_id": c.external_id, "inchikey": c.molecule.inchikey,
                      "engine": c.method.engine if c.method else "", "workflow": c.workflow,
                      "status": c.status, "failure_kind": c.failure_kind, "energy_h": c.energy_h,
                      "executor": c.executor, "remote_job_id": c.remote_job_id,
                      "level_of_theory": c.level_of_theory, "conformer_source": c.conformer_source,
                      "submitted_by": c.submitted_by, "has_descriptors": c.id in with_desc,
                      "outputs_blob": c.outputs_blob, "outputs_bytes": c.outputs_bytes}
                     for c in s.scalars(select(Calculation))]
            return {"molecules": molecules, "calculations": calcs}

    def import_batch(self, records: list) -> int:
        """Bulk-insert a batch of {inchikey, canonical_smiles, inchi, formula, tags,
        engine, workflow, external_id, energy_h, descriptors, conformers} in ONE
        transaction (one commit/batch) -- the scalable path for a large migration
        (the legacy 58k). Molecules dedup by inchikey; calcs are appended."""
        inserted = 0
        with Session(self.engine) as s:
            tags_cache = {t.name: t for t in s.scalars(select(Tag))}
            methods_cache: dict = {}
            for r in records:
                eng = r.get("engine", "")
                mh = method_hash(r.get("kind", "dft"), eng)
                method = methods_cache.get(mh)
                if method is None:
                    method = s.scalar(select(Method).where(Method.config_hash == mh))
                    if method is None:
                        method = Method(kind=r.get("kind", "dft"), engine=eng, config_hash=mh)
                        s.add(method)
                    methods_cache[mh] = method
                mol = s.scalar(select(Molecule).where(Molecule.inchikey == r["inchikey"]))
                if mol is None:
                    mol = Molecule(inchikey=r["inchikey"], canonical_smiles=r["canonical_smiles"],
                                   inchi=r.get("inchi"), formula=r.get("formula"))
                    s.add(mol)
                for name in (r.get("tags") or []):
                    tag = tags_cache.get(name)
                    if tag is None:
                        tag = Tag(name=name); s.add(tag); tags_cache[name] = tag
                    if tag not in mol.tags:
                        mol.tags.append(tag)
                calc = Calculation(molecule=mol, method=method, workflow=r.get("workflow", "legacy"),
                                   status=r.get("status", "done"), energy_h=r.get("energy_h"),
                                   executor=r.get("executor", "legacy"), external_id=r.get("external_id"),
                                   level_of_theory=r.get("level_of_theory"),
                                   conformer_source=r.get("conformer_source"))
                s.add(calc)
                conf0 = None
                for i, c in enumerate(r.get("conformers") or [{}]):
                    conf = Conformer(calculation=calc, conf_index=i, energy=c.get("energy_h"),
                                     geometry_xyz=c.get("xyz"))
                    s.add(conf)
                    if i == 0:
                        conf0 = conf
                for d in (r.get("descriptors") or []):
                    s.add(Descriptor(conformer=conf0, name=d["name"], scope=d["scope"],
                                     atom_index=d.get("atom_index"), atom_label=d.get("atom_label"),
                                     value=d.get("value"), units=d.get("units")))
                inserted += 1
            s.commit()
        return inserted

    def calc_payload(self, external_id: str) -> Optional[dict]:
        """One calc's heavy data (descriptors + conformer geometries), by external
        id -- the on-demand load behind the lazy corpus cache."""
        with Session(self.engine) as s:
            calc = s.scalar(select(Calculation).where(Calculation.external_id == external_id))
            if calc is None:
                return None
            confs = sorted(calc.conformers, key=lambda c: c.conf_index)
            descriptors = [{"name": d.name, "scope": d.scope, "atom_index": d.atom_index,
                            "atom_label": d.atom_label, "value": d.value, "units": d.units}
                           for d in (confs[0].descriptors if confs else [])]
            geoms = [{"energy_h": c.energy, "xyz": c.geometry_xyz} for c in confs if c.geometry_xyz]
            return {"descriptors": descriptors, "conformers": geoms, "energy_h": calc.energy_h}

    def calc_descriptors_batch(self, external_ids: "List[str]") -> "Dict[str, list]":
        """Descriptors for many calcs in a fixed number of queries.

        ``calc_payload`` is one session + query per calc, which made a descriptor
        export N round-trips -- 26s for a 2,048-molecule tag on the production RDS.
        Descriptors come from the first conformer (same rule as calc_payload), and
        geometry is deliberately NOT fetched: the export never reads it.
        Returns {external_id: [descriptor rows]} plus {} for ids with no data.
        """
        out: "Dict[str, list]" = {}
        ids = [i for i in dict.fromkeys(external_ids) if i]
        if not ids:
            return out
        with Session(self.engine) as s:
            for chunk in (ids[i:i + 500] for i in range(0, len(ids), 500)):   # bound the IN list
                calcs = s.execute(
                    select(Calculation.id, Calculation.external_id)
                    .where(Calculation.external_id.in_(chunk))).all()
                if not calcs:
                    continue
                by_calc_id = {cid: ext for cid, ext in calcs}
                # first conformer per calc (descriptors hang off it)
                confs = s.execute(
                    select(Conformer.id, Conformer.calculation_id, Conformer.conf_index)
                    .where(Conformer.calculation_id.in_(list(by_calc_id)))
                    .order_by(Conformer.calculation_id, Conformer.conf_index)).all()
                first: "Dict[int, int]" = {}
                for conf_id, calc_id, _ix in confs:
                    first.setdefault(calc_id, conf_id)
                if not first:
                    continue
                conf_to_ext = {conf_id: by_calc_id[calc_id] for calc_id, conf_id in first.items()}
                rows = s.execute(
                    select(Descriptor.conformer_id, Descriptor.name, Descriptor.scope,
                           Descriptor.atom_index, Descriptor.atom_label,
                           Descriptor.value, Descriptor.units)
                    .where(Descriptor.conformer_id.in_(list(conf_to_ext)))).all()
                for conf_id, name, scope, atom_index, atom_label, value, units in rows:
                    out.setdefault(conf_to_ext[conf_id], []).append(
                        {"name": name, "scope": scope, "atom_index": atom_index,
                         "atom_label": atom_label, "value": value, "units": units})
        return out

    def calc_geometries_batch(self, external_ids: "List[str]") -> "Dict[str, list]":
        """Conformer geometries for many calcs in a fixed number of queries --
        ``[{conf_index, energy_h, xyz}]`` per external id, in conformer order. The
        batch structure export's counterpart to calc_descriptors_batch: no
        descriptor rows, and no per-calc session."""
        out: "Dict[str, list]" = {}
        ids = [i for i in dict.fromkeys(external_ids) if i]
        if not ids:
            return out
        with Session(self.engine) as s:
            for chunk in (ids[i:i + 500] for i in range(0, len(ids), 500)):
                rows = s.execute(
                    select(Calculation.external_id, Conformer.conf_index, Conformer.energy,
                           Conformer.geometry_xyz)
                    .join(Conformer, Conformer.calculation_id == Calculation.id)
                    .where(Calculation.external_id.in_(chunk))
                    .where(Conformer.geometry_xyz.is_not(None))
                    .order_by(Calculation.external_id, Conformer.conf_index)).all()
                for ext, ix, energy, xyz in rows:
                    out.setdefault(ext, []).append({"conf_index": ix, "energy_h": energy, "xyz": xyz})
        return out

    # --- small key/JSON app state (users, projects) ---
    def get_state(self, key: str):
        with Session(self.engine) as s:
            row = s.get(AppState, key)
            return row.value if row else None

    def put_state(self, key: str, value) -> None:
        with Session(self.engine) as s:
            row = s.get(AppState, key)
            if row is None:
                s.add(AppState(key=key, value=value))
            else:
                row.value = value
            s.commit()
