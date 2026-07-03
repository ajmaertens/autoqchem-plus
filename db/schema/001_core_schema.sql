-- ============================================================================
-- Auto-QChem+  core relational schema  (PostgreSQL 15+)
-- ----------------------------------------------------------------------------
-- Design goals (from project decisions):
--   * scale to ~1M molecules  (=> ~5-10M conformer rows; blobs go to S3, not here)
--   * DFT is ground-truth default; MLIP is a parallel, benchmarkable track
--       => `method` is a FIRST-CLASS, VERSIONED entity, and the same conformer
--          can carry a DFT calculation AND an MLIP calculation side-by-side.
--   * public open access  => read-only role for the query path, write role for ingest
--   * full property-prediction model => `property` table doubles as a feature/label store
--
-- Blob rule: raw Gaussian/ORCA logs, .xyz/.sdf geometries, cube files -> S3.
--   Postgres stores only the S3 key + a content hash (fixes Mongo's 16MB doc limit,
--   which the legacy code silently swallowed via the DocumentTooLarge except).
--
-- NOTE: DDL is written against the schema INFERRED from db_functions.py.
--       Validate against a real mongodump sample before running the migration.
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS rdkit;      -- SMARTS / similarity search in-DB (replaces Mongo scans)
CREATE EXTENSION IF NOT EXISTS pg_trgm;    -- fuzzy text search on names/tags

-- ---------------------------------------------------------------------------
-- molecule : one row per unique chemical species (keyed by InChIKey)
-- ---------------------------------------------------------------------------
CREATE TABLE molecule (
    id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    inchikey        TEXT NOT NULL UNIQUE,
    inchi           TEXT NOT NULL,
    canonical_smiles TEXT NOT NULL,
    formula         TEXT,
    mol_weight      DOUBLE PRECISION,
    charge          INTEGER NOT NULL DEFAULT 0,
    multiplicity    INTEGER NOT NULL DEFAULT 1,
    -- rdkit mol object for substructure/similarity search (built from canonical_smiles)
    rdmol           mol,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX molecule_rdmol_idx ON molecule USING gist (rdmol);   -- substructure search
CREATE INDEX molecule_smiles_trgm ON molecule USING gin (canonical_smiles gin_trgm_ops);

-- ---------------------------------------------------------------------------
-- method : a VERSIONED level-of-theory / engine configuration.
--   This is the pivot that makes DFT-vs-MLIP benchmarking a simple join.
--   Two rows can describe the same molecule computed different ways.
-- ---------------------------------------------------------------------------
CREATE TABLE method (
    id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    kind            TEXT NOT NULL CHECK (kind IN ('dft','mlip','xtb','semiempirical','ff')),
    engine          TEXT NOT NULL,                 -- gaussian | orca | uma | aimnet2 | orb | xtb | crest
    engine_version  TEXT,                          -- e.g. 'g16.C01', 'orca-6.0.1', 'uma-1.0'
    functional      TEXT,                          -- DFT only  (e.g. 'M062X', 'B3LYP')
    basis_light     TEXT,                          -- DFT only  (e.g. 'def2-TZVP')
    basis_heavy     TEXT,                          -- DFT only  (e.g. 'LANL2DZ')
    solvent         TEXT,                          -- implicit solvent model target or NULL
    params          JSONB NOT NULL DEFAULT '{}',   -- everything else (dispersion, grid, MLIP task, etc.)
    config_hash     TEXT NOT NULL UNIQUE,          -- deterministic hash of the full config => dedup
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX method_kind_idx ON method (kind);

-- ---------------------------------------------------------------------------
-- calculation : one attempt to compute a molecule under a given method.
--   Holds job/provenance state (moves job status OFF the laptop pickle cache
--   and into the DB => durable, multi-user, machine-independent restarts).
-- ---------------------------------------------------------------------------
CREATE TABLE calculation (
    id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    molecule_id     BIGINT NOT NULL REFERENCES molecule(id) ON DELETE CASCADE,
    method_id       BIGINT NOT NULL REFERENCES method(id),
    workflow        TEXT NOT NULL CHECK (workflow IN ('equilibrium','transition_state','single_point')),
    status          TEXT NOT NULL DEFAULT 'created'
                    CHECK (status IN ('created','submitted','running','done','failed',
                                      'incomplete','inspect','uploaded')),
    failure_kind    TEXT,                          -- scf_nonconvergence | geometry | walltime | node_death | ...
    n_submissions   INTEGER NOT NULL DEFAULT 0,
    executor        TEXT,                          -- slurm | local | gpu | aws_batch | sge
    remote_job_id   TEXT,
    provenance      JSONB NOT NULL DEFAULT '{}',   -- who/when/host/git-sha of the pipeline
    submitted_by    TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (molecule_id, method_id, workflow)      -- one live calc per (mol, method, workflow)
);
CREATE INDEX calculation_status_idx ON calculation (status);
CREATE INDEX calculation_mol_idx ON calculation (molecule_id);

-- ---------------------------------------------------------------------------
-- conformer : per-conformer energy + Boltzmann weight + S3 pointers to blobs
-- ---------------------------------------------------------------------------
CREATE TABLE conformer (
    id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    calculation_id  BIGINT NOT NULL REFERENCES calculation(id) ON DELETE CASCADE,
    conf_index      INTEGER NOT NULL,
    energy          DOUBLE PRECISION,              -- Hartree (final free energy G or SCF, per method)
    boltzmann_weight DOUBLE PRECISION,
    geometry_s3_key TEXT,                          -- .xyz in S3  (=> downloadable .xyz, wishlist item)
    log_s3_key      TEXT,                          -- raw QM log in S3 (no 16MB limit)
    geometry_sha256 TEXT,                          -- content hash => dedup identical geometries
    UNIQUE (calculation_id, conf_index)
);

-- ---------------------------------------------------------------------------
-- descriptor : tidy/long store of every extracted feature.
--   scope='global' => atom_index NULL ; scope='atomic' => atom_index set.
--   Long form (not one-column-per-feature) so new descriptor families need
--   NO schema change -- critical for the pluggable featurizer.
-- ---------------------------------------------------------------------------
CREATE TABLE descriptor (
    conformer_id    BIGINT NOT NULL REFERENCES conformer(id) ON DELETE CASCADE,
    name            TEXT NOT NULL,                 -- e.g. 'homo_energy', 'NPA_charge', 'VBur'
    scope           TEXT NOT NULL CHECK (scope IN ('global','atomic')),
    atom_index      INTEGER,                       -- NULL for global (see uniqueness note below)
    atom_label      TEXT,                          -- e.g. 'C3','N1' for atomic
    value           DOUBLE PRECISION,
    id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY
);
-- Uniqueness: a PK cannot span a nullable column (PG forces PK cols NOT NULL),
-- so a global-scope row (atom_index NULL) could not exist under a composite PK.
-- Use a surrogate PK + a unique index that folds NULL to a sentinel so global
-- rows (one per conformer+name) and atomic rows (one per conformer+name+atom) are
-- both enforced correctly.
CREATE UNIQUE INDEX descriptor_natural_uidx
    ON descriptor (conformer_id, name, COALESCE(atom_index, -1));
CREATE INDEX descriptor_name_idx ON descriptor (name);
CREATE INDEX descriptor_conformer_idx ON descriptor (conformer_id);

-- ---------------------------------------------------------------------------
-- property : molecule-level properties -- experimental, computed, or PREDICTED.
--   Doubles as the feature/label store for the property-prediction model.
-- ---------------------------------------------------------------------------
CREATE TABLE property (
    id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    molecule_id     BIGINT NOT NULL REFERENCES molecule(id) ON DELETE CASCADE,
    name            TEXT NOT NULL,                 -- e.g. 'yield', 'logP', 'reduction_potential'
    value           DOUBLE PRECISION,
    source          TEXT NOT NULL CHECK (source IN ('experimental','dft','mlip','predicted')),
    method_id       BIGINT REFERENCES method(id),  -- how it was produced (NULL for experimental)
    uncertainty     DOUBLE PRECISION,              -- error bar (UQ from the model)
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX property_mol_idx ON property (molecule_id);
CREATE INDEX property_name_idx ON property (name);

-- ---------------------------------------------------------------------------
-- tags : proper many-to-many (legacy stored tags as loose docs referencing mol_id)
-- ---------------------------------------------------------------------------
CREATE TABLE tag (
    id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name            TEXT NOT NULL UNIQUE,
    description     TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE molecule_tag (
    molecule_id     BIGINT NOT NULL REFERENCES molecule(id) ON DELETE CASCADE,
    tag_id          BIGINT NOT NULL REFERENCES tag(id) ON DELETE CASCADE,
    PRIMARY KEY (molecule_id, tag_id)
);

-- ============================================================================
-- Public-access roles (open read, gated write) -- fixes the shared-write creds.
-- ============================================================================
-- Run once, set passwords out-of-band (Secrets Manager), not in this file:
--   CREATE ROLE aqp_readonly LOGIN;
--   GRANT CONNECT ON DATABASE autoqchem TO aqp_readonly;
--   GRANT USAGE ON SCHEMA public TO aqp_readonly;
--   GRANT SELECT ON ALL TABLES IN SCHEMA public TO aqp_readonly;
--   CREATE ROLE aqp_writer LOGIN;
--   GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA public TO aqp_writer;
