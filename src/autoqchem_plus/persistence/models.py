"""SQLAlchemy ORM models -- the durable store behind Auto-QChem+.

Mirrors db/schema/001_core_schema.sql (molecule / method / calculation /
conformer / descriptor / tag) but portably: it runs on SQLite for local/dev
durability and on Postgres in production with the same code (the RDKit cartridge
and JSONB are Postgres-only niceties; substructure search falls back to app-side
RDKit, and params use the portable JSON type). This closes the roadmap's Phase-1
gap -- the schema was designed but the running app was in-memory.
"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Table,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    pass


molecule_tag = Table(
    "molecule_tag", Base.metadata,
    Column("molecule_id", ForeignKey("molecule.id", ondelete="CASCADE"), primary_key=True),
    Column("tag_id", ForeignKey("tag.id", ondelete="CASCADE"), primary_key=True),
)


class Molecule(Base):
    __tablename__ = "molecule"
    id = Column(Integer, primary_key=True)
    inchikey = Column(String, nullable=False, unique=True)
    inchi = Column(String)
    canonical_smiles = Column(String, nullable=False)
    formula = Column(String)
    charge = Column(Integer, default=0)
    multiplicity = Column(Integer, default=1)
    created_at = Column(DateTime, default=datetime.utcnow)
    # moderation (docs/modernization/moderation.md): "public" = in the canonical
    # corpus everyone browses; "private" = a contributor's staged molecule.
    visibility = Column(String, default="public", nullable=False)
    contributor = Column(String)                     # who staged it (null = seed/import)
    tags = relationship("Tag", secondary=molecule_tag, back_populates="molecules")
    calculations = relationship("Calculation", back_populates="molecule",
                                cascade="all, delete-orphan")


class Tag(Base):
    __tablename__ = "tag"
    id = Column(Integer, primary_key=True)
    name = Column(String, nullable=False, unique=True)
    molecules = relationship("Molecule", secondary=molecule_tag, back_populates="tags")


class Method(Base):
    __tablename__ = "method"
    id = Column(Integer, primary_key=True)
    kind = Column(String, nullable=False)          # dft|mlip|xtb|semiempirical|ff
    engine = Column(String, nullable=False)
    engine_version = Column(String)
    functional = Column(String)
    basis_light = Column(String)
    basis_heavy = Column(String)
    solvent = Column(String)
    params = Column(JSON, default=dict)
    config_hash = Column(String, nullable=False, unique=True)


class Calculation(Base):
    __tablename__ = "calculation"
    id = Column(Integer, primary_key=True)
    external_id = Column(String, index=True)       # the app's calc id (e.g. "calc-7")
    molecule_id = Column(ForeignKey("molecule.id", ondelete="CASCADE"), nullable=False, index=True)
    method_id = Column(ForeignKey("method.id"))
    workflow = Column(String, default="single_point")
    status = Column(String, default="created")
    failure_kind = Column(String)
    n_submissions = Column(Integer, default=0)
    executor = Column(String)
    remote_job_id = Column(String)
    energy_h = Column(Float)
    # the composite method string (sp//opt, e.g. "wB97-XD/def2-TZVPP/SMD(DCM)//eSEN-sm")
    # and how conformers were generated (rdkit|crest) -- kept denormalized so the job
    # queue / detail can show them without reconstructing from the method row.
    level_of_theory = Column(String)
    conformer_source = Column(String)
    # who ran it -- the job queue is per-user, so ownership must survive a restart
    submitted_by = Column(String)
    # the run's engine outputs (logs, inputs, final geometries) as one .tar.gz in the
    # blob store (S3 in production): its content hash, and its size in bytes
    outputs_blob = Column(String)
    outputs_bytes = Column(Integer)
    created_at = Column(DateTime, default=datetime.utcnow)
    molecule = relationship("Molecule", back_populates="calculations")
    method = relationship("Method")
    conformers = relationship("Conformer", back_populates="calculation",
                              cascade="all, delete-orphan")


class Conformer(Base):
    __tablename__ = "conformer"
    id = Column(Integer, primary_key=True)
    calculation_id = Column(ForeignKey("calculation.id", ondelete="CASCADE"), nullable=False)
    conf_index = Column(Integer, nullable=False)
    energy = Column(Float)
    boltzmann_weight = Column(Float)
    geometry_xyz = Column(String)       # xyz text (self-contained; blob is the S3 path)
    geometry_blob = Column(String)      # content-addressed blob hash (S3/FS)
    log_blob = Column(String)
    __table_args__ = (UniqueConstraint("calculation_id", "conf_index"),)
    calculation = relationship("Calculation", back_populates="conformers")
    descriptors = relationship("Descriptor", back_populates="conformer",
                               cascade="all, delete-orphan")


class AppState(Base):
    """Small key/JSON store for app state that isn't worth a relational model yet
    (users, projects) -- persisted so the running app survives restarts."""
    __tablename__ = "app_state"
    key = Column(String, primary_key=True)
    value = Column(JSON)


class Descriptor(Base):
    __tablename__ = "descriptor"
    id = Column(Integer, primary_key=True)
    # index is essential: the lazy corpus fetches descriptors by conformer_id, and
    # without it every fetch full-scans the (multi-million-row) descriptor table.
    conformer_id = Column(ForeignKey("conformer.id", ondelete="CASCADE"), nullable=False, index=True)
    name = Column(String, nullable=False)
    scope = Column(String, nullable=False)   # global | atomic
    atom_index = Column(Integer)
    atom_label = Column(String)
    value = Column(Float)
    units = Column(String)
    conformer = relationship("Conformer", back_populates="descriptors")
