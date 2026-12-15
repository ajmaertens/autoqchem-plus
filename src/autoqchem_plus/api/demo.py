"""Beta demo app: the API + a toy model.

Compute is **per-user by default** (docs/modernization/per-user-hpc.md): each user
attaches their own HPC in Compute settings and jobs run under their account; a user
with no profile gets a 409. To run this box against a *shared* maintainer pool (the
dev/self-hosted path -- its own Hoffman2 account), set AQP_MANAGED_COMPUTE=1:

    AQP_MANAGED_COMPUTE=1 PYTHONPATH=src python -m uvicorn autoqchem_plus.api.demo:app --port 8000

Override the cluster via env: AQP_HOFFMAN2_HOST, AQP_HOFFMAN2_SCRATCH.
AQP_DEMO_OFFLINE=1 runs the self-contained offline demo (LocalExecutor, no cluster).
AQP_PRODUCTION=1 runs the hardened full app: durable Postgres (AQP_DATABASE_URL),
no demo seeding, writes gated by AUTOQCHEM_API_KEY, per-user compute, admins via
AQP_ADMIN_USERS (docs/modernization/production-v1.md).
"""
from __future__ import annotations

import os

import numpy as np

from ..engines import CRESTEngine, GaussianEngine, ORCAEngine, XTBEngine
from ..execute.remote import SGEExecutor, SSHRemote
from ..model import BootstrapEnsembleRegressor
from ..model.registry import ModelRecord
from .app import create_app
from .services import Services


def _cluster_engines() -> dict:
    """The QM engine set + Hoffman2 invocation details (ORCA full path, g16 module)."""
    # A bare name, resolved to a full path inside the job (from the connection's
    # modules / engine location). The old default was Hoffman2's Grid Engine ORCA
    # install, which no longer exists on its Slurm nodes -- and was one cluster's
    # path imposed on every user's cluster.
    orca_bin = os.environ.get("AQP_ORCA_BIN", "orca")
    # NOT a personal path by default: the previous default pointed into one user's
    # Hoffman2 home directory, so CREST conformer generation could only work for
    # that account. A bare command resolves through the cluster's own modules/PATH;
    # set AQP_CREST_BIN to a full path for a private build.
    crest_bin = os.environ.get("AQP_CREST_BIN", "crest")
    return {
        "xtb": XTBEngine(),
        # descriptor-rich DFT chains: opt -> freq -> SP -> TD-DFT -> NMR
        "orca": ORCAEngine(binary=orca_bin, properties=True),
        "gaussian": GaussianEngine(properties=True),
        "crest": CRESTEngine(binary=crest_bin),  # conformer *source*, not a QM engine
    }


def _shared_pool_executor():
    """Build the maintainer's shared-pool executor (this box's own Hoffman2 account).
    The CALLER decides whether to use it -- per-user compute is the default."""
    host = os.environ.get("AQP_HOFFMAN2_HOST", "hoffman2")
    scratch = os.environ.get("AQP_HOFFMAN2_SCRATCH", "/u/scratch/m/maertens/aqp_runs")
    module_map = {"xtb": "xtb/6.4.1", "orca": "orca/6.0.0",
                  "gaussian": "gaussian/g16c02_avx", "crest": "xtb/6.4.1"}
    return SGEExecutor(SSHRemote(host), scratch, module_map=module_map,
                       walltime="00:30:00", mem="8G")


def build_demo_services(managed_compute: bool = False) -> Services:
    # Dev/self-hosted: in-memory, per-user compute by default (managed_compute opts
    # into this box's shared Hoffman2 pool). No durable store, no seeding.
    services = Services(known_engines=("xtb", "orca", "gaussian"),
                        executor=_shared_pool_executor() if managed_compute else None,
                        engines=_cluster_engines())
    _register_toy_model(services)
    return services


def build_production_services() -> Services:
    """Full app for a real deployment (docs/modernization/production-v1.md):
    durable Postgres store (AQP_DATABASE_URL), writes gated by AUTOQCHEM_API_KEY,
    per-user compute (AQP_MANAGED_COMPUTE opts into a shared pool), admins via
    AQP_ADMIN_USERS. NO demo seeding -- the corpus comes from the legacy import and
    user contributions. Set AQP_SECRET_KEY to encrypt per-user cluster keys."""
    executor = _shared_pool_executor() if os.environ.get("AQP_MANAGED_COMPUTE") else None
    services = Services(known_engines=("xtb", "orca", "gaussian"),
                        executor=executor, engines=_cluster_engines(),
                        store=_default_store(), api_key=os.environ.get("AUTOQCHEM_API_KEY"))
    _register_toy_model(services)
    return services


def build_offline_services() -> Services:
    """Cluster-free demo: LocalExecutor + stub engines that emit a bundled real
    Gaussian log, so the full UI (incl. descriptor extraction) works with no SSH.
    Set AQP_DEMO_OFFLINE=1. Values are illustrative, not molecule-specific."""
    import sys

    from ..engines.base import Engine, EngineOutput
    from ..engines.gaussian import parse_energy as g16_energy
    from ..engines.xtb import parse_energy as xtb_energy
    from ..execute import JobSpec, LocalExecutor

    sample = os.path.join(os.path.dirname(__file__), "samples", "g16_water.log")

    class OfflineGaussian(Engine):
        name, kind, descriptor_log = "gaussian", "dft", "mol.log"
        def build_jobspec(self, input_xyz, workdir, **o):
            code = (f"import shutil,time; time.sleep(1); "
                    f"shutil.copy({sample!r}, {os.path.join(workdir, 'mol.log')!r})")
            return JobSpec(name="g", workdir=workdir, metadata={"engine": "gaussian"},
                           command=[sys.executable, "-c", code])
        def parse(self, result, workdir):
            p = os.path.join(workdir, "mol.log")
            t = open(p, errors="ignore").read() if os.path.isfile(p) else ""
            return EngineOutput(engine="gaussian", energy_h=g16_energy(t))

    class OfflineXTB(Engine):
        name, kind, descriptor_log = "xtb", "xtb", None
        def build_jobspec(self, input_xyz, workdir, **o):
            return JobSpec(name="x", workdir=workdir, metadata={"engine": "xtb"},
                           command=[sys.executable, "-c",
                                    "import time; time.sleep(1); print('TOTAL ENERGY  -11.3909 Eh')"])
        def parse(self, result, workdir):
            t = open(result.stdout_path).read() if result.stdout_path and os.path.isfile(result.stdout_path) else ""
            return EngineOutput(engine="xtb", energy_h=xtb_energy(t))

    class OfflineORCA(Engine):
        # ORCA runs the same full chain (opt->freq->sp->tddft->nmr); the offline
        # stub reuses the bundled DFT log so the UI shows a rich descriptor set.
        name, kind, descriptor_log = "orca", "dft", "mol.log"
        def build_jobspec(self, input_xyz, workdir, **o):
            code = (f"import shutil,time; time.sleep(1); "
                    f"shutil.copy({sample!r}, {os.path.join(workdir, 'mol.log')!r})")
            return JobSpec(name="orca", workdir=workdir, metadata={"engine": "orca"},
                           command=[sys.executable, "-c", code])
        def parse(self, result, workdir):
            p = os.path.join(workdir, "mol.log")
            t = open(p, errors="ignore").read() if os.path.isfile(p) else ""
            return EngineOutput(engine="orca", energy_h=g16_energy(t))

    ensemble = os.path.join(os.path.dirname(__file__), "samples", "crest_ensemble.xyz")

    class OfflineCREST(Engine):
        name, kind, descriptor_log = "crest", "xtb", None
        def build_jobspec(self, input_xyz, workdir, **o):
            dst = os.path.join(workdir, "crest_conformers.xyz")
            code = f"import shutil,time; time.sleep(1); shutil.copy({ensemble!r}, {dst!r})"
            return JobSpec(name="c", workdir=workdir, metadata={"engine": "crest"},
                           command=[sys.executable, "-c", code])
        def parse(self, result, workdir):
            from ..engines.crest import parse_crest_energies
            es = parse_crest_energies(workdir)
            return EngineOutput(engine="crest", energy_h=min(es) if es else None,
                                conformer_energies_h=es,
                                ensemble_path=os.path.join(workdir, "crest_conformers.xyz"))

    from ..engines import MLIPEngine

    # MLIP runs via the LocalExecutor (no cluster); 'mock' is torch-free, real
    # ANI-2x/MACE with the [mlip] extra (set AQP_MLIP_MODEL).
    mlip_model = os.environ.get("AQP_MLIP_MODEL", "mock")
    # QM engines appear in the dropdown; CREST is a conformer *source*, not a QM
    # engine, so it's registered for conformer generation but not offered as one.
    services = Services(known_engines=("xtb", "orca", "gaussian", "mlip"),
                        executor=LocalExecutor(), store=_default_store(),
                        engines={"xtb": OfflineXTB(), "orca": OfflineORCA(),
                                 "gaussian": OfflineGaussian(), "crest": OfflineCREST(),
                                 "mlip": MLIPEngine(model=mlip_model)})
    _register_toy_model(services)
    # persist by default: seed only once (an empty store); restarts hydrate instead
    if services.store is None or services.store.is_empty():
        bundle = _default_dataset()
        if bundle:                                # precomputed standing dataset (rich descriptors)
            from ..persistence.bundle import seed_services_from_bundle
            seed_services_from_bundle(services, bundle)
        elif int(os.environ.get("AQP_DEMO_SEED", "20")):
            _seed_dataset(services, int(os.environ.get("AQP_DEMO_SEED", "20")))
    return services


def _default_dataset():
    """Standing dataset to seed: AQP_DEMO_DATASET if set, else the bundled 100
    carboxylic acids (the flagship multi-workflow set) so the Docker/HF demo shows
    it out of the box. None -> fall back to the lightweight RDKit seed."""
    ds = os.environ.get("AQP_DEMO_DATASET")
    if ds:
        return ds if os.path.isfile(ds) else None
    acids = os.path.join(os.path.dirname(__file__), "samples", "carboxylic_acids.json")
    return acids if os.path.isfile(acids) else None


def _default_store():
    """Durable store by default (Postgres via AQP_DATABASE_URL, else a SQLite file).

    In production set AQP_DATABASE_URL to a Postgres DSN. With no URL the app uses a
    per-dataset SQLite file (so the demo modes don't share one DB), written to
    AQP_DATA_DIR if set (a writable dir -- containers/HF Spaces have a read-only
    CWD), else the CWD. Set AQP_DATABASE_URL='' or AQP_NO_PERSIST=1 for an
    ephemeral in-memory app."""
    if os.environ.get("AQP_NO_PERSIST"):
        return None
    url = os.environ.get("AQP_DATABASE_URL")
    if url == "":
        return None
    explicit = bool(url)                               # a real DSN was configured
    if not url:
        ds = _default_dataset()
        name = f"aqp_{os.path.splitext(os.path.basename(ds))[0]}.db" if ds else "aqp_demo.db"
        data_dir = os.environ.get("AQP_DATA_DIR")
        if data_dir:
            os.makedirs(data_dir, exist_ok=True)
            name = os.path.join(data_dir, name)
        url = f"sqlite:///{name}"
    from ..persistence.store import SqlStore
    if not explicit:
        # dev SQLite fallback: an in-memory app is an acceptable degradation.
        try:
            return SqlStore(url)
        except Exception:
            return None
    # Production: the store IS the corpus. A brief DB outage at boot (e.g. an RDS
    # failover, or the Space restarting while RDS is momentarily unreachable) must
    # NOT silently degrade to an empty in-memory app that serves 0 molecules behind
    # a healthy-looking /health. Retry with backoff, then fail loudly so the
    # container exits and is restarted -- it recovers once the DB is reachable.
    import time
    attempts = max(1, int(os.environ.get("AQP_STORE_CONNECT_ATTEMPTS", "5")))
    last = None
    for i in range(attempts):
        try:
            return SqlStore(url)
        except Exception as exc:                        # noqa: BLE001 -- reported below
            last = exc
            if i < attempts - 1:
                time.sleep(min(2 ** i, 15))
    raise RuntimeError(
        f"AQP_DATABASE_URL is set but the database was unreachable after {attempts} "
        f"attempts; refusing to start with an empty corpus. Last error: {last}")


# 24 diverse molecules with tags -> a realistic dataset to inspect the UI + analytics
_SEED = [
    ("CCO", "alcohols"), ("CCCO", "alcohols"), ("CCCCO", "alcohols"), ("CC(C)O", "alcohols"),
    ("CC(C)(C)O", "alcohols"), ("OCCO", "alcohols"),
    ("c1ccccc1O", "phenols"), ("Cc1ccccc1O", "phenols"), ("Oc1ccc(Cl)cc1", "phenols"),
    ("CC(=O)O", "acids"), ("CCC(=O)O", "acids"), ("OC(=O)c1ccccc1", "acids"),
    ("CCN", "amines"), ("CCCN", "amines"), ("Nc1ccccc1", "amines"), ("CN(C)C", "amines"),
    ("c1ccccc1", "aromatics"), ("Cc1ccccc1", "aromatics"), ("c1ccncc1", "aromatics"), ("c1ccc2ccccc2c1", "aromatics"),
    ("CC(=O)C", "carbonyls"), ("CCC(=O)C", "carbonyls"),
    ("COC", "ethers"), ("CCOCC", "ethers"),
]


def _seed_dataset(services: Services, n: int) -> None:
    """Populate the demo with diverse molecules + varied, real RDKit descriptors
    (global physchem + Gasteiger atomic charges) and 3D geometry -- so the dataset
    browser, analytics, and 3D viewer show meaningful data with no cluster."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

    from ..engines import smiles_to_xyz
    from ..engines.inputs import parse_xyz_conformers

    def globals_of(m):
        return {"mol_weight": Descriptors.MolWt(m), "logp": Descriptors.MolLogP(m),
                "tpsa": rdMolDescriptors.CalcTPSA(m), "num_h_donors": Descriptors.NumHDonors(m),
                "num_h_acceptors": Descriptors.NumHAcceptors(m),
                "num_rot_bonds": Descriptors.NumRotatableBonds(m),
                "fraction_csp3": Descriptors.FractionCSP3(m),
                "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(m)}

    for smi, tag in _SEED[:n]:
        mol_row = services.add_molecule({"canonical_smiles": smi, "tags": [tag]})
        ik = mol_row["inchikey"]
        m = Chem.MolFromSmiles(smi)
        AllChem.ComputeGasteigerCharges(m)
        rows = [{"name": k, "scope": "global", "atom_index": None, "atom_label": None,
                 "value": float(v), "units": ""} for k, v in globals_of(m).items()]
        for a in m.GetAtoms():
            q = a.GetDoubleProp("_GasteigerCharge")
            if q == q:  # skip NaN
                rows.append({"name": "gasteiger_charge", "scope": "atomic", "atom_index": a.GetIdx(),
                             "atom_label": a.GetSymbol(), "value": float(q), "units": "e"})
        try:
            import os as _os
            import tempfile
            xyz = _os.path.join(tempfile.mkdtemp(), "m.xyz")
            smiles_to_xyz(smi, xyz)
            conformers = parse_xyz_conformers(xyz)
        except Exception:
            conformers = []
        services.add_completed_calc(ik, "rdkit", descriptors=rows, conformers=conformers,
                                    workflow="descriptors")


def _register_toy_model(services: Services) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 2))
    y = X @ np.array([1.3, -0.7]) + 0.05 * rng.normal(size=80)
    model = BootstrapEnsembleRegressor(n_estimators=30, alpha=0.1, seed=0).fit(X, y)
    fnames = ["homo_lumo_gap_eV", "dipole"]
    services.register_model("reactivity", model, fnames,
                            ModelRecord("reactivity:demo", 1, "reactivity", "dft", fnames, "demo"))


def _load_legacy_env() -> None:
    """Load .env.legacy (project root, gitignored) into os.environ if present, so
    credentials/tag don't depend on the launcher shell sourcing the file."""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    path = os.path.join(root, ".env.legacy")
    if not os.path.isfile(path):
        return
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def build_legacy_services() -> Services:
    """Import a tag from the legacy autoqchem.org Mongo (read-only) so the real
    corpus is browsable in the new frontend. Env: AQP_LEGACY_TAG, AQP_LEGACY_LIMIT,
    AUTOQCHEM_DB_USER/PASSWORD (or .env.legacy at the project root)."""
    from ..persistence import LegacyMongoImporter

    _load_legacy_env()
    services = Services(known_engines=("xtb", "gaussian"))
    _register_toy_model(services)
    tag = os.environ.get("AQP_LEGACY_TAG")
    if tag:
        importer = LegacyMongoImporter()          # creds from env; read-only
        importer.import_tag(services, tag, limit=int(os.environ.get("AQP_LEGACY_LIMIT", "30")))
    return services


def _select_services() -> Services:
    mode = os.environ.get("AQP_DEMO_MODE")
    if mode == "legacy":
        return build_legacy_services()
    if os.environ.get("AQP_PRODUCTION"):
        return build_production_services()            # durable, no seed, auth-gated
    if os.environ.get("AQP_DEMO_OFFLINE"):
        return build_offline_services()
    # Dev full app: in-memory, per-user compute by default (no shared cluster
    # identity); opt into a maintainer pool with AQP_MANAGED_COMPUTE=1.
    return build_demo_services(managed_compute=bool(os.environ.get("AQP_MANAGED_COMPUTE")))


app = create_app(_select_services())
