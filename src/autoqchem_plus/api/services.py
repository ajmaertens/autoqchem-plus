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
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..execute import InMemoryJobStore, JobRecord, JobSpec, JobStatus
from ..model import BootstrapEnsembleRegressor
from ..model.registry import InMemoryModelRegistry, ModelRecord

if TYPE_CHECKING:
    from ..execute import Executor
    from ..persistence.store import SqlStore



class MoleculeNotFound(KeyError):
    pass


class ProjectNotFound(KeyError):
    pass


class Forbidden(Exception):
    pass


class ModelNotFound(KeyError):
    pass


class MissingFeatures(ValueError):
    def __init__(self, missing: list[str]):
        super().__init__(f"missing required features: {sorted(missing)}")
        self.missing = sorted(missing)


def parse_smiles_csv(text: str) -> list[dict]:
    """Parse a CSV / newline-delimited list into ``[{smiles, name?, tags?}]``.

    Accepts either a header row with a ``smiles`` column (plus optional ``name`` /
    ``tags``, tags ``;``-separated) or one SMILES per line. Blank lines and lines
    starting with ``#`` are ignored. This backs the batch-campaign upload."""
    import csv
    import io

    records = [r for r in csv.reader(io.StringIO(text))
               if r and any(c.strip() for c in r) and not r[0].lstrip().startswith("#")]
    if not records:
        return []
    header = [h.strip().lower() for h in records[0]]
    rows: list[dict] = []
    if "smiles" in header:
        si = header.index("smiles")
        ni = header.index("name") if "name" in header else None
        ti = header.index("tags") if "tags" in header else None
        for r in records[1:]:
            if len(r) <= si or not r[si].strip():
                continue
            row = {"smiles": r[si].strip()}
            if ni is not None and len(r) > ni and r[ni].strip():
                row["name"] = r[ni].strip()
            if ti is not None and len(r) > ti and r[ti].strip():
                row["tags"] = [t.strip() for t in r[ti].split(";") if t.strip()]
            rows.append(row)
    else:                                                # headerless: first column is SMILES
        for r in records:
            if r[0].strip():
                rows.append({"smiles": r[0].strip()})
    return rows


@dataclass
class _FittedModel:
    model: BootstrapEnsembleRegressor
    feature_names: list[str]
    record: ModelRecord


#: Feature areas that are OFF unless explicitly enabled. Analysis and property
#: prediction are parked while their scientific details are reviewed, so the public
#: app ships as a calculation manager + dataset viewer. The code stays here and stays
#: tested -- enable with ``AQP_FEATURES=analysis,predict``.
OPTIONAL_FEATURES = ("analysis", "predict")


def _features_from_env() -> frozenset[str]:
    raw = os.environ.get("AQP_FEATURES", "")
    return frozenset(f.strip().lower() for f in raw.split(",") if f.strip())


#: Default DFT functional per engine, in each program's OWN keyword spelling.
#: Gaussian writes "wB97XD"; ORCA writes "wB97M-V" (hyphenated). Mixing the two
#: spellings is what made an earlier batch die with a route-line syntax error.
DEFAULT_FUNCTIONAL = {"gaussian": "wB97XD", "orca": "wB97X-D3"}

#: The acceptable-use & data-sharing agreement (docs/terms.md). Bump it when the text
#: changes: everyone is asked to accept the new version before their next run,
#: cluster connection or submission. tests keep it in step with the document.
TERMS_VERSION = "2026-09-25"

#: What the method pickers offer, per engine, in each program's own keyword
#: spelling. A pick-list, not a whitelist: "Custom…" in the UI sends any keyword
#: that passes _METHOD_TOKEN. Solvents are (value, label) -- Gaussian and ORCA name
#: the same solvent differently, and the value is what lands in the input file.
_COMMON_BASIS = ["def2-SVP", "def2-TZVP", "def2-TZVPP", "def2-QZVP", "6-31G(d)",
                 "6-31+G(d,p)", "6-311+G(d,p)", "cc-pVDZ", "cc-pVTZ", "aug-cc-pVDZ"]
METHOD_CATALOG = {
    "gaussian": {
        "functionals": ["wB97XD", "B3LYP", "M062X", "PBE1PBE", "APFD", "CAM-B3LYP", "B97D3"],
        "basis_sets": _COMMON_BASIS,
        "solvation_models": ["SMD", "CPCM", "PCM"],
        "solvents": [("Water", "water"), ("Methanol", "methanol"), ("Ethanol", "ethanol"),
                     ("Acetonitrile", "acetonitrile"), ("DiMethylSulfoxide", "DMSO"),
                     ("N,N-DiMethylFormamide", "DMF"), ("TetraHydroFuran", "THF"),
                     ("Dichloromethane", "dichloromethane"), ("Chloroform", "chloroform"),
                     ("Toluene", "toluene"), ("Benzene", "benzene"), ("n-Hexane", "hexane"),
                     ("Acetone", "acetone")],
    },
    "orca": {
        # wB97M-V / wB97X-V are DFT-NL: numerical frequencies and no TD-DFT step
        # (engines/orca.py handles both), so they are slower but valid
        "functionals": ["wB97X-D3", "wB97M-V", "wB97X-V", "B3LYP D3BJ", "PBE0 D3BJ",
                        "M06-2X", "TPSSh D3BJ"],
        "basis_sets": _COMMON_BASIS,
        "solvation_models": ["SMD", "CPCM"],
        "solvents": [("Water", "water"), ("Methanol", "methanol"), ("Ethanol", "ethanol"),
                     ("Acetonitrile", "acetonitrile"), ("DMSO", "DMSO"), ("DMF", "DMF"),
                     ("THF", "THF"), ("CH2Cl2", "dichloromethane"), ("Chloroform", "chloroform"),
                     ("Toluene", "toluene"), ("Benzene", "benzene"), ("Hexane", "hexane"),
                     ("Acetone", "acetone")],
    },
    "mlip": {"models": ["uma-s", "uma-m", "esen-sm", "esen-md", "mace", "mock"]},
}

#: a method keyword goes verbatim into an engine input file: letters, digits and
#: the punctuation real keywords use -- never a newline, which would let a
#: "functional" smuggle in whole extra input blocks
_METHOD_TOKEN = re.compile(r"^[A-Za-z0-9()+,*\-_/ .=]{1,64}$")
_GEOMETRY_MODES = ("optimize", "input")

#: Kept from a run folder: what a chemist needs to read, reproduce or re-parse a run.
#: Binary checkpoints / wavefunctions (.chk .gbw .densities, often 100s of MB) and
#: scratch are not.
OUTPUT_SUFFIXES = (".log", ".out", ".inp", ".gjf", ".com", ".xyz", ".txt", ".sh", ".err")
OUTPUT_FILE_MAX = int(os.environ.get("AQP_OUTPUT_FILE_MAX_MB", "200")) * 1024 * 1024


def _outputs_store_from_env():
    """S3 in production (AQP_OUTPUTS_BUCKET), a local folder otherwise
    (AQP_OUTPUTS_DIR), or nothing -- a run then keeps no outputs, as before."""
    bucket = os.environ.get("AQP_OUTPUTS_BUCKET", "").strip()
    if bucket:
        try:
            from ..persistence.blobs import S3BlobStore
            return S3BlobStore(bucket, prefix=os.environ.get("AQP_OUTPUTS_PREFIX", "outputs"))
        except Exception:
            return None
    folder = os.environ.get("AQP_OUTPUTS_DIR", "").strip()
    if folder:
        from ..persistence.blobs import FilesystemBlobStore
        return FilesystemBlobStore(folder)
    return None


def scrub_output_text(text: str, *, user: str | None = None, host: str | None = None,
                      paths: tuple = ()) -> str:
    """Remove who ran a job and where: the cluster username (as a path segment or
    user@), the login host and the run's scratch paths. Public runs' logs are
    downloadable by anyone; the chemistry stays, the account details don't."""
    for p in sorted({p.rstrip("/") for p in paths if p and len(p) > 3}, key=len, reverse=True):
        text = text.replace(p, "<scratch>")
    if host:
        text = text.replace(host, "<cluster>")
    if user and len(user) >= 2:
        u = re.escape(user)
        text = re.sub(rf"(?<=/){u}(?=/|\b)", "<user>", text)
        text = re.sub(rf"\b{u}@", "<user>@", text)
        text = re.sub(rf"(?<=[=:\s]){u}(?=\s|$)", "<user>", text, flags=re.M)
    return text


#: method-filter value meaning "this field was never recorded" -- a real filter,
#: not "any". Dropping a null field from the filter used to widen it to every
#: method, so a combo listed with 1 molecule opened as several.
METHOD_NONE = "__none__"


def _field_matches(value, want) -> bool:
    if not want:
        return True
    if want == METHOD_NONE:
        return not value
    return value == want


def _clean_engine_paths(raw) -> dict | None:
    """{engine: absolute path} for self-installed engines; blanks dropped. Only known
    engines and absolute paths without shell metacharacters are accepted, since the
    value is written into a job script."""
    if not raw:
        return None
    if not isinstance(raw, dict):
        raise ValueError("engine_paths must be an object of engine -> path")
    out = {}
    for eng, path in raw.items():
        path = (path or "").strip()
        if not path:
            continue
        if eng not in ("xtb", "orca", "gaussian", "crest"):
            raise ValueError(f"unknown engine {eng!r} in engine_paths")
        if not path.startswith("/") or not re.fullmatch(r"[A-Za-z0-9_./+@-]+", path):
            raise ValueError(f"engine path for {eng} must be an absolute path "
                             "(letters, digits, / . _ - + @)")
        out[eng] = path
    return out or None


@dataclass
class Services:
    api_key: str | None = field(default_factory=lambda: os.environ.get("AUTOQCHEM_API_KEY"))
    #: enabled optional features (see OPTIONAL_FEATURES); empty = core app only
    features: frozenset[str] = field(default_factory=_features_from_env)
    known_engines: tuple[str, ...] = ("xtb", "orca", "crest")
    #: optional real execution backend; when set, submitted calcs actually run
    executor: Executor | None = None
    engines: dict[str, object] | None = None      # engine name -> Engine instance
    run_root: str | None = None                   # local dir for job workdirs
    store: SqlStore | None = None                 # optional, for durability
    #: where each finished run's engine outputs are archived (a BlobStore). None ->
    #: from the environment: AQP_OUTPUTS_BUCKET (S3), else AQP_OUTPUTS_DIR, else off
    outputs: object | None = None

    def has_feature(self, name: str) -> bool:
        """Whether an optional feature area is enabled on this deployment."""
        return name in self.features

    def __post_init__(self) -> None:
        import tempfile

        self._molecules: dict[str, dict] = {}
        self._jobs = InMemoryJobStore()
        self._registry = InMemoryModelRegistry()
        self._models: dict[str, _FittedModel] = {}   # target -> fitted predictor
        self._energy: dict[str, float | None] = {}
        self._descriptors: dict[str, list] = {}      # calc_id -> [descriptor row dicts]
        self._conformers: dict[str, list] = {}       # calc_id -> [{energy_h, xyz}]
        self._svg_cache: dict[str, str] = {}         # inchikey -> rendered 2D SVG (render-once)
        # interactive analytics never process more than this many molecules -- a
        # deterministic sample is used above it, and results are cached by
        # (selection, params) so a standing dataset is computed once (scaling.md P3)
        self._analytics_cap = int(os.environ.get("AQP_ANALYTICS_CAP", "3000"))
        # the correlation heatmap shows at most this many features (the most
        # strongly correlated) -- a full p x p grid is unreadable past a few dozen
        self._heatmap_cap = int(os.environ.get("AQP_HEATMAP_CAP", "40"))
        self._analytics_cache: dict[str, dict] = {}
        # MCS/common-substructure runs one on-demand descriptor fetch per molecule
        # (a DB round-trip each in the lazy corpus), so bound it to a small
        # representative sample and cache the result -- the core + per-position
        # mean/std are stable well under a hundred molecules.
        self._mcs_cap = int(os.environ.get("AQP_MCS_CAP", "150"))
        self._mcs_cache: dict[str, dict] = {}
        # A substructure filter parses EVERY molecule's SMILES with RDKit, so the
        # whole corpus is rescanned on each request -- including every page of the
        # same query. Cache which inchikeys match a SMARTS, keyed by corpus version
        # so an add/delete invalidates it. Bounded: SMARTS come from user input.
        self._failure_logs: dict[str, dict] = {}
        self._smarts_cache: dict[str, tuple] = {}
        self._smarts_cache_max = int(os.environ.get("AQP_SMARTS_CACHE", "32"))
        self._corpus_version = 0
        # Deriving the descriptor VOCABULARY does not need the analytics sample:
        # the column set is stable, but building the matrix for 3000 molecules to
        # read off its column names cost ~16s on the 52k corpus.
        self._feature_cols_cap = int(os.environ.get("AQP_FEATURE_COLS_CAP", "400"))
        self._engines = self.engines or {}
        if self.outputs is None:
            self.outputs = _outputs_store_from_env()
        self.run_root = self.run_root or tempfile.mkdtemp(prefix="aqp_runs_")
        self._counter = 0

        from .auth import UserStore
        self._users = UserStore()
        # Admins may delete molecules that carry calculation data. Two ways to grant it:
        #   AQP_ADMIN_USERS=alice,bob  -> those usernames register/load as admins
        #   AQP_ADMIN=1                -> deployment-level admin (single-owner boxes):
        #                                 every writer is treated as admin
        self._admin_users = {u.strip() for u in os.environ.get("AQP_ADMIN_USERS", "").split(",") if u.strip()}
        self._admin_mode = os.environ.get("AQP_ADMIN", "").strip().lower() in ("1", "true", "yes")
        self._projects: dict[str, dict] = {}         # project id -> project
        self._project_counter = 0
        self._campaigns: dict[str, dict] = {}        # campaign id -> {name, calc_ids, ...}
        self._campaign_counter = 0
        # moderation (moderation.md): a contributor's request to publish their staged
        # (private) molecules into the shared corpus -> admin approve/reject.
        self._submissions: dict[str, dict] = {}      # submission id -> record
        self._submission_counter = 0

        # per-user HPC (docs/modernization/per-user-hpc.md): each user's cluster
        # profile (encrypted key) + a cache of live executors/identity files so
        # ControlMaster stays warm across a campaign.
        self._compute_profiles: dict[str, dict] = {}  # profile id -> profile (private_key_enc)
        self._compute_counter = 0
        self._executors: dict[str, object] = {}       # profile id -> live Executor
        self._profile_keyfiles: dict[str, str] = {}   # profile id -> 0600 identity path

        # Lazy corpus (scaling.md P4): keep the *light* working set resident
        # (molecule metadata + calc summaries) but load the *heavy* per-calc
        # descriptors/conformers on demand, bounding them with an LRU. Off by
        # default -> full hydration, unchanged. Only meaningful with a store.
        self._lazy = os.environ.get("AQP_LAZY_CORPUS", "").strip().lower() in ("1", "true", "yes")
        self._calc_has_desc: dict[str, bool] = {}    # calc_id -> has >=1 descriptor (light)
        # inchikey -> [calc_id]: keeps _calc_ids_for (hence every dataset-browser
        # row) O(1) instead of scanning all jobs per molecule -- without it, browse
        # is O(page x total_calcs) and stalls at 58k (scaling.md).
        self._calc_ids_by_ik: dict[str, list[str]] = {}
        self._corpus_cache_cap = int(os.environ.get("AQP_CORPUS_CACHE", "4096"))
        self._lazy_lru: list = []                    # calc_ids with heavy data resident (LRU order)

        if self.store is not None:                   # rebuild working set from the DB
            try:
                self._hydrate_from_store()
                self._load_failure_logs()
            except Exception:                        # never let a bad DB block startup
                pass

    # --- durability: hydrate the in-memory working set + mirror writes ---
    def _load_failure_logs(self) -> None:
        if self.store is None:
            return
        try:
            data = self.store.get_state("failure_logs")
            if isinstance(data, dict):
                self._failure_logs.update(data)
        except Exception:
            pass

    def _hydrate_from_store(self) -> None:
        from ..execute import JobRecord, JobSpec, JobStatus

        # Lazy: pull the LIGHT working set (no descriptor rows / geometries); heavy
        # per-calc data loads on demand via _descriptors_for / _conformers_for.
        data = self.store.hydrate_light() if self._lazy else self.store.hydrate()
        for m in data["molecules"]:
            self._corpus_version += 1                 # invalidates _smarts_cache
            self._molecules[m["inchikey"]] = {
                "inchikey": m["inchikey"], "canonical_smiles": m["canonical_smiles"],
                "inchi": m.get("inchi"), "formula": m.get("formula"), "tags": (m.get("tags") or []),
                # Without these every staged (private) molecule came back PUBLIC after a
                # restart -- and the Space restarts on every deploy.
                "visibility": m.get("visibility") or "public", "contributor": m.get("contributor")}
        max_n = 0
        for calc in data["calculations"]:
            cid = calc.get("external_id")
            if not cid:
                self._counter += 1
                cid = f"calc-{self._counter}"
            else:
                try:
                    max_n = max(max_n, int(cid.rsplit("-", 1)[-1]))
                except ValueError:
                    pass
            try:
                status = JobStatus(calc.get("status") or "done")
            except ValueError:
                status = JobStatus.DONE
            meta = {"inchikey": calc["inchikey"], "engine": calc.get("engine", ""),
                    "workflow": calc.get("workflow", "single_point")}
            if calc.get("level_of_theory"):
                meta["level_of_theory"] = calc["level_of_theory"]
            if calc.get("conformer_source"):
                meta["conformer_source"] = calc["conformer_source"]
            if calc.get("submitted_by"):
                meta["submitted_by"] = calc["submitted_by"]
            if calc.get("outputs_blob"):
                meta["outputs_blob"] = calc["outputs_blob"]
                meta["outputs_bytes"] = calc.get("outputs_bytes")
            spec = JobSpec(name=cid, command=[calc.get("engine", "")], metadata=meta)
            rec = JobRecord(spec=spec, status=status,
                            executor=calc.get("executor") or "store",
                            remote_job_id=calc.get("remote_job_id"))
            # restore WHY it failed too, or the failure card comes back with no
            # title, cause, action or retry affordance
            fk = calc.get("failure_kind")
            if fk:
                try:
                    from ..execute.base import FailureKind
                    rec.failure_kind = FailureKind(fk)
                except Exception:
                    rec.failure_kind = None
            self._register_job(cid, rec)
            self._energy[cid] = calc.get("energy_h")
            if self._lazy:
                # light only: heavy rows load on demand; keep the has-descriptors flag
                self._calc_has_desc[cid] = bool(calc.get("has_descriptors"))
            else:
                self._descriptors[cid] = calc.get("descriptors", [])
                self._conformers[cid] = calc.get("conformers", [])
                self._calc_has_desc[cid] = bool(calc.get("descriptors"))
        self._counter = max(self._counter, max_n)

        if (users := self.store.get_state("users")):
            self._users.load(users)
            self._apply_admin_users()
        if (projects := self.store.get_state("projects")):
            self._projects = {pid: {**p, "shared_with": set(p.get("shared_with", [])),
                                    "molecules": set(p.get("molecules", []))}
                              for pid, p in projects.get("projects", {}).items()}
            self._project_counter = projects.get("counter", 0)
        if (camps := self.store.get_state("campaigns")):
            self._campaigns = camps.get("campaigns", {})
            self._campaign_counter = camps.get("counter", 0)
            # the calc rows don't carry their campaign; the campaign carries its calcs.
            # Re-link them so a campaign's jobs stay its owner's after a restart.
            for camp_id, camp in self._campaigns.items():
                for cid in camp.get("calc_ids") or []:
                    rec = self._jobs.get(cid)
                    if rec is not None:
                        rec.spec.metadata.setdefault("campaign_id", camp_id)
        if (subs := self.store.get_state("submissions")):
            self._submissions = subs.get("submissions", {})
            self._submission_counter = subs.get("counter", 0)
        if (cp := self.store.get_state("compute_profiles")):
            self._compute_profiles = cp.get("profiles", {})
            self._compute_counter = cp.get("counter", 0)
            self._migrate_hoffman2_profiles()

    #: Hoffman2 moved from Grid Engine to Slurm in 2026 on a new login host; the old
    #: host is the legacy Grid Engine partition, where OARC allows no new qsub jobs
    #: without an exception. $HOME and $SCRATCH are shared between the two, so the
    #: installed key and the scratch path keep working on the new host.
    _HOFFMAN2_LEGACY_HOST = "hoffman2.idre.ucla.edu"
    _HOFFMAN2_HOST = "hoffman2.oarc.ucla.edu"

    def _migrate_hoffman2_profiles(self) -> None:
        """Move saved Hoffman2 Grid Engine profiles to Hoffman2's Slurm (once: a
        profile someone deliberately made with the legacy preset is marked
        ``legacy_ok`` and left alone)."""
        changed = False
        for p in self._compute_profiles.values():
            if (p.get("host") == self._HOFFMAN2_LEGACY_HOST and p.get("scheduler") == "sge"
                    and not p.get("legacy_ok")):
                p.update(host=self._HOFFMAN2_HOST, scheduler="slurm", verified_at=None)
                from . import compute
                h2 = compute.PRESETS["hoffman2"]
                if not p.get("module_map"):            # the old modules are gone
                    p["module_map"] = dict(h2["module_map"])
                p["engine_paths"] = {**h2["engine_paths"], **(p.get("engine_paths") or {})}
                self._executors.pop(p["id"], None)
                changed = True
            changed |= self._fix_hoffman2_scratch(p)
        if changed:
            self._persist_compute_profiles()

    def _fix_hoffman2_scratch(self, p: dict) -> bool:
        """A Hoffman2 profile made with a generic preset got /scratch/<user>/aqp (or
        node-local /tmp), neither of which a Hoffman2 job can stage into: point it at
        the user's real scratch and give it Hoffman2's module setup. Returns whether
        the profile changed."""
        if p.get("host") not in (self._HOFFMAN2_HOST, self._HOFFMAN2_LEGACY_HOST):
            return False
        user = p.get("username") or ""
        scratch = p.get("scratch_base") or ""
        if not user or not (scratch.startswith("/scratch/") or scratch.startswith("/tmp")):
            return False
        from . import compute
        h2 = compute.PRESETS["hoffman2"]
        p["scratch_base"] = f"/u/scratch/{user[0]}/{user}/aqp"
        p["module_init"] = p.get("module_init") or h2["module_init"]
        if p.get("scheduler") == "slurm":
            p["module_map"] = p.get("module_map") or dict(h2["module_map"])
            p["engine_paths"] = {**h2["engine_paths"], **(p.get("engine_paths") or {})}
        p["verified_at"] = None
        self._executors.pop(p["id"], None)
        return True

    def _persist_compute_profiles(self) -> None:
        if self.store is not None:
            try:
                self.store.put_state("compute_profiles",
                                     {"profiles": self._compute_profiles,
                                      "counter": self._compute_counter})
            except Exception:
                pass

    # --- per-user HPC compute profiles ------------------------------------------
    _CP_PUBLIC = ("id", "owner", "label", "scheduler", "host", "port", "username",
                  "auth_mode", "public_key", "scratch_base", "module_init",
                  "module_map", "engine_paths", "defaults", "is_default", "verified_at")

    @staticmethod
    def _public_profile(p: dict) -> dict:
        """Profile view safe to return -- excludes the encrypted private key."""
        return {k: p.get(k) for k in Services._CP_PUBLIC}

    def list_compute_presets(self) -> list:
        from . import compute
        return list(compute.PRESETS.values())

    def create_compute_profile(self, owner: str, payload: dict) -> dict:
        from . import compute
        preset = compute.PRESETS.get(payload.get("preset") or "")
        # A known cluster entered through a generic preset gets that cluster's own
        # preset: Hoffman2 typed into "SLURM cluster" otherwise got the generic
        # scratch folder /scratch/<user>/aqp, which does not exist there.
        host_in = (payload.get("host") or "").strip().lower()
        if host_in and (preset is None or preset["name"].startswith("generic")):
            preset = next((pr for pr in compute.PRESETS.values()
                           if pr.get("host") == host_in
                           and not pr["name"].endswith("_legacy")), preset)
        if preset:                                     # preset fills cluster-specifics
            user_paths = payload.get("engine_paths") or {}
            payload = {**{k: preset[k] for k in ("scheduler", "host", "module_init",
                                                 "module_map")
                          if preset.get(k)},
                       "label": preset["label"],
                       **{k: v for k, v in payload.items() if v}}
            # the preset's engine locations, with the user's taking precedence
            if preset.get("engine_paths") or user_paths:
                payload["engine_paths"] = {**(preset.get("engine_paths") or {}),
                                           **user_paths}
        label = (payload.get("label") or "").strip()
        scheduler = (payload.get("scheduler") or "sge").strip().lower()
        host = (payload.get("host") or "").strip()
        username = (payload.get("username") or "").strip()
        if not (label and host and username):
            raise ValueError("label, host and username are required")
        if scheduler not in ("sge", "slurm"):
            raise ValueError("scheduler must be 'sge' or 'slurm'")
        if (payload.get("auth_mode") or "app_key") == "uploaded_key":
            priv = payload.get("private_key")
            if not priv:
                raise ValueError("uploaded_key requires private_key")
            auth_mode = "uploaded_key"
            public_key = payload.get("public_key") or compute.public_from_private(priv)
        else:                                          # app-managed keypair (default)
            auth_mode = "app_key"
            priv, public_key = compute.generate_ssh_keypair()
        self._compute_counter += 1
        pid = f"cp-{self._compute_counter}"
        # Prefer the preset's shared-scratch hint over node-local /tmp: on a real
        # cluster /tmp is per-node, so a job whose inputs were scp'd via the login
        # node can't see them on the compute node where it runs -> nonzero exit.
        scratch_default = f"/tmp/aqp_{username}"
        hint = (preset or {}).get("scratch_hint")
        if hint and username:
            resolved = hint.replace("<u>", username[:1]).replace("<user>", username)
            if "<" not in resolved:                    # fully templated -> usable
                scratch_default = resolved
        prof = {
            "id": pid, "owner": owner, "label": label, "scheduler": scheduler,
            "host": host, "port": int(payload.get("port") or 22), "username": username,
            "auth_mode": auth_mode, "public_key": public_key,
            "private_key_enc": compute.encrypt(priv),
            "scratch_base": payload.get("scratch_base") or scratch_default,
            "module_init": payload.get("module_init"),
            "module_map": payload.get("module_map"),
            "engine_paths": _clean_engine_paths(payload.get("engine_paths")),
            "defaults": payload.get("defaults") or {}, "verified_at": None,
            # made on purpose with the legacy Grid Engine preset -> never migrated
            "legacy_ok": (payload.get("preset") == "hoffman2_legacy"
                          or (preset or {}).get("name") == "hoffman2_legacy"),
            "is_default": not any(p["owner"] == owner for p in self._compute_profiles.values()),
        }
        self._compute_profiles[pid] = prof
        self._persist_compute_profiles()
        return self._public_profile(prof)

    def list_compute_profiles(self, owner: str) -> list:
        return [self._public_profile(p) for p in self._compute_profiles.values()
                if p["owner"] == owner]

    def _owned_profile(self, pid: str, owner: str) -> dict:
        p = self._compute_profiles.get(pid)
        if p is None or p["owner"] != owner:
            raise KeyError(pid)
        return p

    def get_compute_profile(self, pid: str, owner: str) -> dict:
        return self._public_profile(self._owned_profile(pid, owner))

    def update_compute_profile(self, pid: str, owner: str, payload: dict) -> dict:
        p = self._owned_profile(pid, owner)
        for k in ("label", "host", "username", "scratch_base", "module_init",
                  "module_map", "defaults"):
            if payload.get(k) is not None:
                p[k] = payload[k]
        if payload.get("engine_paths") is not None:
            p["engine_paths"] = _clean_engine_paths(payload["engine_paths"])
        if payload.get("scheduler"):                   # e.g. Hoffman2: sge -> slurm
            scheduler = str(payload["scheduler"]).strip().lower()
            if scheduler not in ("sge", "slurm"):
                raise ValueError("scheduler must be 'sge' or 'slurm'")
            p["scheduler"] = scheduler
        if payload.get("port"):
            p["port"] = int(payload["port"])
        p["verified_at"] = None                        # config changed -> re-verify
        self._executors.pop(pid, None)                 # rebuild the executor next use
        self._persist_compute_profiles()
        return self._public_profile(p)

    def delete_compute_profile(self, pid: str, owner: str) -> None:
        was_default = self._owned_profile(pid, owner).get("is_default")
        del self._compute_profiles[pid]
        self._executors.pop(pid, None)
        kf = self._profile_keyfiles.pop(pid, None)
        if kf:
            try:
                os.remove(kf)
            except OSError:
                pass
        if was_default:
            rest = [p for p in self._compute_profiles.values() if p["owner"] == owner]
            if rest:
                rest[0]["is_default"] = True
        self._persist_compute_profiles()

    def set_default_compute_profile(self, pid: str, owner: str) -> dict:
        target = self._owned_profile(pid, owner)
        for p in self._compute_profiles.values():
            if p["owner"] == owner:
                p["is_default"] = (p["id"] == pid)
        self._persist_compute_profiles()
        return self._public_profile(target)

    def test_compute_profile(self, pid: str, owner: str) -> dict:
        """Cheap connectivity + engine probe over the profile's SSH transport (a
        login shell, so cluster `module`s resolve). Sets verified_at on success.
        Never raises for a bad cluster -> {ok, hostname, engines, error}."""
        from datetime import datetime
        prof = self._owned_profile(pid, owner)
        try:
            ex = self._build_executor(prof)
            remote = ex.remote
        except Exception as exc:
            return {"ok": False, "error": f"could not build transport: {exc}"[:200]}
        # Each engine is looked for in the environment a JOB gets (its modules and
        # engine location), by the command the engine actually runs -- Gaussian's
        # is g16, which the old bare `command -v gaussian` could never find.
        commands = {"xtb": "xtb", "orca": "orca", "gaussian": "g16", "crest": "crest"}
        probe = "hostname\n"
        for eng, cmd in commands.items():
            env = ex.env_lines(eng) if hasattr(ex, "env_lines") else ""
            probe += (f"( {env.strip().replace(chr(10), '; ')}{'; ' if env.strip() else ''}"
                      f"command -v {cmd} ) >/dev/null 2>&1 && echo ENGINE:{eng}\n")
        # Jobs are staged into the scratch folder, so it must exist (or be creatable)
        # and be writable. The test used to stop at "can log in, can find g16", which
        # passed a profile whose scratch folder the cluster does not have -- and then
        # every job of a 716-molecule campaign failed on upload.
        import shlex
        scratch = getattr(ex, "scratch_base", None)
        if scratch:
            q = shlex.quote(scratch)
            probe += (f"mkdir -p {q} >/dev/null 2>&1 && test -w {q} "
                      "&& echo SCRATCH:ok || echo SCRATCH:fail\n")
        try:
            rc, out, err = remote.run(probe)
        except Exception as exc:
            return {"ok": False, "error": str(exc)[:200]}
        lines = [ln.strip() for ln in (out or "").splitlines() if ln.strip()]
        if not lines:
            return {"ok": False, "error": (err or "connection failed").strip()[:200]}
        found = [ln.split(":", 1)[1] for ln in lines if ln.startswith("ENGINE:")]
        if scratch and "SCRATCH:ok" not in lines:
            prof["verified_at"] = None             # it was never really usable
            self._persist_compute_profiles()
            return {"ok": False, "hostname": lines[0], "engines": found,
                    "error": (f"connected to {lines[0]}, but the scratch folder {scratch} "
                              "cannot be created or written to. Set a folder you can "
                              "write to on the cluster's shared filesystem"
                              + (f" (on Hoffman2: /u/scratch/{prof['username'][:1]}/"
                                 f"{prof['username']}/aqp)" if "hoffman2" in
                                 (prof.get("host") or "") and prof.get("username") else "")
                              + " on the Compute page, under Scratch folder, engines "
                              "& account, then test again.")}
        prof["verified_at"] = datetime.utcnow().isoformat()
        self._persist_compute_profiles()
        return {"ok": True, "hostname": lines[0], "engines": found}

    def default_compute_profile(self, owner: str | None) -> dict | None:
        if not owner:
            return None
        owned = [p for p in self._compute_profiles.values() if p["owner"] == owner]
        if not owned:
            return None
        return next((p for p in owned if p.get("is_default")), owned[0])

    # --- per-user executor resolution -------------------------------------------
    def executor_for(self, user: str | None):
        """Executor to run a user's jobs on: their cluster if they have a profile,
        else the app-wide default (offline demo / dev). May be None in a public
        deployment with no default -> caller treats it as 'no compute configured'."""
        prof = self.default_compute_profile(user)
        if prof is not None:
            return self._build_executor(prof)
        return self.executor

    def _materialize_key(self, prof: dict) -> str:
        """Decrypt the private key to a cached 0600 identity file for SSH."""
        import tempfile

        from . import compute
        path = self._profile_keyfiles.get(prof["id"])
        if path and os.path.isfile(path):
            return path
        fd, path = tempfile.mkstemp(prefix=f"aqp_key_{prof['id']}_")
        os.write(fd, compute.decrypt(prof["private_key_enc"]).encode())
        os.close(fd)
        os.chmod(path, 0o600)
        self._profile_keyfiles[prof["id"]] = path
        return path

    def _build_executor(self, prof: dict):
        cached = self._executors.get(prof["id"])
        if cached is not None:
            return cached
        from ..execute.remote import SGEExecutor, SlurmRemoteExecutor, SSHRemote
        remote = SSHRemote(prof["host"], user=prof.get("username"),
                           port=int(prof.get("port") or 22),
                           identity_file=self._materialize_key(prof))
        d = prof.get("defaults") or {}
        common = {"module_map": prof.get("module_map") or None,
                  "engine_paths": prof.get("engine_paths") or None}
        for k in ("walltime", "mem"):
            if d.get(k):
                common[k] = d[k]
        scratch = prof.get("scratch_base") or "/tmp/aqp"
        if prof.get("scheduler") == "slurm":
            ex = SlurmRemoteExecutor(remote, scratch, module_init=prof.get("module_init"),
                                     partition=d.get("partition"), account=d.get("account"),
                                     qos=d.get("qos"), **common)
        elif prof.get("module_init"):
            ex = SGEExecutor(remote, scratch, module_init=prof["module_init"], **common)
        else:
            ex = SGEExecutor(remote, scratch, **common)
        self._executors[prof["id"]] = ex
        return ex

    def _persist_users(self) -> None:
        if self.store is not None:
            try:
                self.store.put_state("users", self._users.dump())
            except Exception:
                pass

    def _persist_projects(self) -> None:
        if self.store is None:
            return
        try:
            ser = {pid: {**p, "shared_with": sorted(p.get("shared_with", set())),
                         "molecules": sorted(p.get("molecules", set()))}
                   for pid, p in self._projects.items()}
            self.store.put_state("projects", {"projects": ser, "counter": self._project_counter})
        except Exception:
            pass

    def add_completed_calc(self, inchikey: str, engine: str, *, descriptors: list,
                           conformers: list, energy_h: float | None = None,
                           workflow: str = "single_point",
                           rmsd_vs_dft: float | None = None,
                           level_of_theory: str | None = None,
                           conformer_source: str | None = None,
                           mlip_model: str | None = None) -> str:
        """Register a finished calculation (from a bundle / seed) in memory **and**
        the durable store, so it survives restarts. ``rmsd_vs_dft`` (Å), when given,
        is the cross-engine geometry agreement vs the DFT reference (benchmark);
        ``level_of_theory`` is the DFT method/basis string; ``conformer_source``
        (rdkit|crest) and ``mlip_model`` describe the method for the detail view."""
        from ..execute import JobRecord, JobSpec, JobStatus

        self._counter += 1
        cid = f"calc-{self._counter}"
        meta = {"inchikey": inchikey, "engine": engine, "workflow": workflow}
        if rmsd_vs_dft is not None:
            meta["rmsd_vs_dft"] = rmsd_vs_dft
        if level_of_theory:
            meta["level_of_theory"] = level_of_theory
        if conformer_source:
            meta["conformer_source"] = conformer_source
        if mlip_model:
            meta["mlip_model"] = mlip_model
        spec = JobSpec(name=cid, command=[engine], metadata=meta)
        self._register_job(cid, JobRecord(spec=spec, status=JobStatus.DONE, executor="local"))
        self._descriptors[cid] = descriptors
        self._calc_has_desc[cid] = bool(descriptors)
        self._energy[cid] = energy_h
        self._conformers[cid] = conformers
        if self.store is not None:
            try:
                self.store.record_calculation(inchikey, engine, status="done", energy_h=energy_h,
                                              workflow=workflow, descriptors=descriptors,
                                              conformers=conformers, external_id=cid,
                                              level_of_theory=level_of_theory,
                                              conformer_source=conformer_source)
            except Exception:
                pass
        return cid

    # --- molecules (read open / write gated) ---
    def list_molecules(self, viewer: str | None = None) -> list[dict]:
        return [m for m in self._molecules.values() if self._visible(m, viewer)]

    def get_visible_molecule(self, inchikey: str, viewer: str | None) -> dict:
        """get_molecule, but a staged molecule the viewer can't see does not exist."""
        m = self.get_molecule(inchikey)
        if not self._visible(m, viewer):
            raise MoleculeNotFound(inchikey)
        return m

    def get_molecule(self, inchikey: str) -> dict:
        m = self._molecules.get(inchikey)
        if m is None and self._lazy and self.store is not None:
            m = self.store.get_molecule(inchikey)     # read-through; cache metadata (small)
            if m is not None:
                self._molecules[inchikey] = m
                self._corpus_version += 1             # invalidates _smarts_cache
        if m is None:
            raise MoleculeNotFound(inchikey)
        return m

    def add_molecule(self, payload: dict, contributor: str | None = None) -> dict:
        # derive identity from SMILES when the caller only supplies structure
        if not payload.get("inchikey"):
            payload = {**payload, **self._identity_from_smiles(payload["canonical_smiles"])}
        payload["tags"] = payload.get("tags") or []    # coerce None (Pydantic default) -> []
        # Moderation (moderation.md): a logged-in user's molecule is staged PRIVATE
        # (theirs, not in the shared corpus yet); seed/import/anonymous adds are
        # public. Public wins on re-add (never downgrade an approved molecule).
        new_vis = "private" if contributor else "public"
        existing = self._molecules.get(payload["inchikey"])
        if existing:
            payload["tags"] = sorted(set(existing.get("tags", [])) | set(payload["tags"]))
            existing_public = existing.get("visibility", "public") == "public"
            payload["visibility"] = "public" if (existing_public or new_vis == "public") else "private"
            payload["contributor"] = existing.get("contributor") or (
                contributor if payload["visibility"] == "private" else None)
        else:
            payload["visibility"] = new_vis
            payload["contributor"] = contributor if new_vis == "private" else None
        self._molecules[payload["inchikey"]] = payload
        self._corpus_version += 1                     # invalidates _smarts_cache
        if self.store is not None:                     # durable mirror (optional)
            self.store.upsert_molecule(
                payload["inchikey"], payload["canonical_smiles"],
                inchi=payload.get("inchi"), formula=payload.get("formula"),
                tags=payload.get("tags"), visibility=payload["visibility"],
                contributor=payload["contributor"])
        return payload

    def molecule_has_data(self, inchikey: str) -> bool:
        """Does this molecule carry a RESULT -- a completed calculation? A failed
        run is not data; counting it as data is what left non-admins unable to clean
        up their own failed jobs."""
        return bool(self.successful_calc_ids(inchikey))

    def _is_success(self, rec) -> bool:
        return getattr(rec.status, "value", rec.status) in self.SUCCESS_STATUSES

    #: terminal states that mean a run actually produced a result worth keeping
    SUCCESS_STATUSES = ("done", "uploaded")

    def successful_calc_ids(self, inchikey: str) -> list[str]:
        """The molecule's calculations that COMPLETED. Deleting the molecule would
        destroy these, so the delete refuses while any remain (docs/moderation)."""
        out = []
        for cid in self._calc_ids_for(inchikey):
            rec = self._jobs.get(cid)
            if rec is None:
                continue
            if getattr(rec.status, "value", rec.status) in self.SUCCESS_STATUSES:
                out.append(cid)
        return out

    def calculation_owner_molecule(self, calc_id: str) -> str:
        """The inchikey a calculation belongs to. Raises KeyError if unknown."""
        record = self._jobs.get(calc_id)
        if record is None:
            raise KeyError(calc_id)
        return str(record.spec.metadata.get("inchikey", ""))

    def can_delete_calculation(self, calc_id: str, user: str | None) -> bool:
        """Admin: any run. A contributor: any run inside their own private staging
        area. Anyone: their OWN run that did not complete (failed, inspect,
        incomplete, never finished) -- a failure is not corpus data. A completed run
        on a public molecule is the shared corpus, and stays admin-only."""
        rec = self._jobs.get(calc_id)
        if rec is None:
            return False
        if self.is_admin(user):
            return True
        m = self._molecules.get(rec.spec.metadata.get("inchikey"), {})
        if m.get("visibility") == "private" and user is not None and m.get("contributor") == user:
            return True
        return not self._is_success(rec) and self.owns_calc(rec, user)

    def delete_calculation(self, calc_id: str) -> None:
        """Remove ONE calculation -- the job record, its descriptors, conformers and
        energy -- keeping the molecule and its sibling calculations. This is how a
        failed or corrupt run is cleaned up without discarding good results.
        Raises KeyError if there is no such calculation."""
        ik = self.calculation_owner_molecule(calc_id)      # raises KeyError
        self._jobs.remove(calc_id)
        self._descriptors.pop(calc_id, None)
        self._conformers.pop(calc_id, None)
        self._energy.pop(calc_id, None)
        self._calc_has_desc.pop(calc_id, None)
        self._failure_logs.pop(calc_id, None)
        remaining = [c for c in self._calc_ids_by_ik.get(ik, []) if c != calc_id]
        if remaining:
            self._calc_ids_by_ik[ik] = remaining
        else:
            self._calc_ids_by_ik.pop(ik, None)
        self._corpus_version += 1                     # invalidates _smarts_cache
        if self.store is not None:
            try:
                self.store.delete_calculation(calc_id)
                self.store.put_state("failure_logs", self._failure_logs)
            except Exception:
                pass                                   # store best-effort; memory is authoritative

    def delete_molecule(self, inchikey: str) -> None:
        """Remove a molecule and everything hanging off it (calcs, descriptors,
        conformers, energies), drop it from any project, and mirror the delete to
        the durable store. Raises MoleculeNotFound if it isn't there."""
        if inchikey not in self._molecules:
            raise MoleculeNotFound(inchikey)
        had_logs = False
        for cid in self._calc_ids_for(inchikey):
            self._jobs.remove(cid)
            self._descriptors.pop(cid, None)
            self._conformers.pop(cid, None)
            self._energy.pop(cid, None)
            self._calc_has_desc.pop(cid, None)
            had_logs = self._failure_logs.pop(cid, None) is not None or had_logs
        self._calc_ids_by_ik.pop(inchikey, None)       # drop the index entry too
        if had_logs and self.store is not None:
            try:
                self.store.put_state("failure_logs", self._failure_logs)
            except Exception:
                pass
        self._molecules.pop(inchikey, None)
        self._corpus_version += 1                     # invalidates _smarts_cache
        for proj in self._projects.values():
            proj.get("molecules", set()).discard(inchikey)
        if self.store is not None:
            try:
                self.store.delete_molecule(inchikey)
            except Exception:
                pass                                   # store best-effort; memory is authoritative
        self._persist_projects()

    # --- dataset browsing / query (Phase C) ---
    def list_tags(self, viewer: str | None = None) -> list[str]:
        """Tags the VIEWER can actually browse. Without the visibility filter the
        picker offered tags carried only by staged (private) molecules, so choosing
        one returned an empty dataset -- the tag existed, the molecules were hidden."""
        return sorted({t for m in self._molecules.values() if self._visible(m, viewer)
                       for t in (m.get("tags") or [])})

    @staticmethod
    def _visible(m: dict, viewer: str | None) -> bool:
        """Moderation visibility: the shared corpus is public; viewer also sees their
        own private molecules; viewer='*' sees all (admin/internal)."""
        if viewer == "*" or m.get("visibility", "public") == "public":
            return True
        return viewer is not None and m.get("contributor") == viewer

    def browse_molecules(self, tag: str | None = None, substructure: str | None = None,
                         smiles: str | None = None, viewer: str | None = None,
                         q: str | None = None, level_of_theory: str | None = None,
                         conformer_source: str | None = None) -> list[dict]:
        """Filtered, enriched molecule list for the dataset browser. ``viewer`` gates
        moderation visibility (None -> public-only shared corpus)."""
        matched = self._smarts_matches(substructure) if substructure else None
        ql = (q or "").strip().lower()

        rows = []
        for ik, m in self._molecules.items():
            if not self._visible(m, viewer):
                continue
            if tag and tag not in (m.get("tags") or []):
                continue
            if smiles and smiles.lower() not in m["canonical_smiles"].lower():
                continue
            if ql and not any(ql in f for f in
                              (str(m.get("formula") or "").lower(),
                               m["canonical_smiles"].lower(), ik.lower(),
                               *(t.lower() for t in (m.get("tags") or [])))):
                continue
            if matched is not None and ik not in matched:
                continue
            if (level_of_theory or conformer_source) and not self._calc_matches_method(
                    ik, level_of_theory, conformer_source):
                continue
            rows.append(self._dataset_row(ik, m, level_of_theory, conformer_source))
        return rows

    def _calc_ids_for_method(self, inchikey: str, level_of_theory: str | None = None,
                             conformer_source: str | None = None) -> list[str]:
        """The molecule's calc ids, restricted to one method when asked.

        Narrowing the molecule LIST is not enough: a molecule can hold several
        calculations at different levels of theory, and both the consistency badge
        and the exported descriptors read every calc a molecule has. Without this,
        narrowing to one method still produced a 'mixed' badge and a CSV that
        aggregated across methods.
        """
        ids = self._calc_ids_for(inchikey)
        if not (level_of_theory or conformer_source):
            return ids
        keep = []
        for cid in ids:
            rec = self._jobs.get(cid)
            if rec is None:
                continue
            if self._rec_matches_method(rec, level_of_theory, conformer_source):
                keep.append(cid)
        return keep

    @staticmethod
    def _rec_matches_method(rec, level_of_theory: str | None,
                            conformer_source: str | None) -> bool:
        md = rec.spec.metadata
        return (_field_matches(md.get("level_of_theory"), level_of_theory)
                and _field_matches(md.get("conformer_source"), conformer_source))

    @staticmethod
    def _method_key(rec) -> tuple:
        md = rec.spec.metadata
        return (md.get("level_of_theory"), md.get("conformer_source"))

    def _has_desc(self, cid: str) -> bool:
        """Light has-descriptors check: the lazy corpus' flag, or rows already resident."""
        return bool(self._calc_has_desc.get(cid) or self._descriptors.get(cid))

    def representative_calc(self, inchikey: str, level_of_theory: str | None = None,
                            conformer_source: str | None = None) -> str | None:
        """The one calculation that stands for a molecule in the browser, the
        detail page and the feature matrix: the NEWEST successful run with
        descriptors (at the requested method, when one is), else the newest with
        descriptors, else the newest. It used to be the oldest descriptor-bearing
        calc regardless of method, so a re-run at a new level of theory never showed."""
        ids = self._calc_ids_for_method(inchikey, level_of_theory, conformer_source)
        if not ids:
            return None
        newest_first = list(reversed(ids))

        def ok(cid):
            rec = self._jobs.get(cid)
            return rec is not None and getattr(rec.status, "value", rec.status) in self.SUCCESS_STATUSES
        for pred in (lambda c: ok(c) and self._has_desc(c),
                     lambda c: self._has_desc(c)):
            hit = next((c for c in newest_first if pred(c)), None)
            if hit:
                return hit
        return newest_first[0]

    def feature_calc_ids(self, inchikey: str, level_of_theory: str | None = None,
                         conformer_source: str | None = None) -> list[str]:
        """The calcs whose descriptors make up a molecule's feature row. Only ever
        ONE method: the requested one, or the representative calc's. Averaging
        across a molecule's calcs used to blend levels of theory -- and Boltzmann
        weighting across methods let whichever had the lowest absolute energy take
        ~100% of the weight, so one level silently replaced the other."""
        if not (level_of_theory or conformer_source):
            rep = self.representative_calc(inchikey)
            rec = self._jobs.get(rep) if rep else None
            if rec is None:
                return []
            level_of_theory, conformer_source = (v or METHOD_NONE for v in self._method_key(rec))
        # completed runs only: a failed QM job's rows are geometry-only, and with no
        # energy it silently turned a Boltzmann average into a plain mean
        return [c for c in self._calc_ids_for_method(inchikey, level_of_theory, conformer_source)
                if self._has_desc(c) and self._jobs.get(c) is not None
                and self._is_success(self._jobs.get(c))]

    def _calc_matches_method(self, inchikey: str, level_of_theory: str | None,
                             conformer_source: str | None) -> bool:
        """Whether any of the molecule's calculations used this method. Narrowing a
        tag to one method is what turns a 'mixed' selection into a consistent one."""
        for cid in self._calc_ids_for(inchikey):
            rec = self._jobs.get(cid)
            if rec is not None and self._rec_matches_method(rec, level_of_theory, conformer_source):
                return True
        return False

    def _smarts_matches(self, substructure: str) -> frozenset:
        """Inchikeys whose structure contains ``substructure``, cached per corpus
        version. The scan itself is O(corpus) with an RDKit parse per molecule, so
        without this every page of one query pays the full cost again."""
        from rdkit import Chem

        key = substructure
        hit = self._smarts_cache.get(key)
        if hit is not None and hit[0] == self._corpus_version:
            return hit[1]
        smarts = Chem.MolFromSmarts(substructure)
        if smarts is None:
            raise ValueError(f"invalid SMARTS: {substructure}")
        found = frozenset(ik for ik, m in self._molecules.items()
                          if self._matches_smarts(m["canonical_smiles"], smarts))
        if len(self._smarts_cache) >= self._smarts_cache_max:
            self._smarts_cache.pop(next(iter(self._smarts_cache)))     # oldest out
        self._smarts_cache[key] = (self._corpus_version, found)
        return found

    def _dataset_row(self, ik: str, m: dict, level_of_theory: str | None = None,
                     conformer_source: str | None = None) -> dict:
        """One enriched dataset-browser row (calc count + representative calc, at
        the filtered method when there is one). Uses only the light has-descriptors
        map -- never loads heavy descriptor rows -- so browse stays cheap under the
        lazy corpus."""
        calc_ids = self._calc_ids_for(ik)
        calc_id = self.representative_calc(ik, level_of_theory, conformer_source)
        rec = self._jobs.get(calc_id) if calc_id else None
        lot, conf = self._method_key(rec) if rec is not None else (None, None)
        recs = [r for r in (self._jobs.get(c) for c in calc_ids) if r is not None]
        n_done = sum(1 for r in recs if self._is_success(r))
        n_failed = sum(1 for r in recs if getattr(r.status, "value", r.status)
                       in ("failed", "inspect", "incomplete"))
        return {
            "inchikey": ik, "canonical_smiles": m["canonical_smiles"],
            "formula": m.get("formula"), "tags": (m.get("tags") or []),
            "n_calcs": len(calc_ids), "calc_id": calc_id,
            "level_of_theory": lot, "conformer_source": conf,
            "n_done": n_done, "n_failed": n_failed,
            # a failed QM run still carries RDKit-geometry rows (SASA, buried volume);
            # those are not "this molecule has descriptors"
            "has_descriptors": any(self._has_desc(c) and self._is_success(self._jobs.get(c))
                                   for c in calc_ids if self._jobs.get(c) is not None),
            "visibility": m.get("visibility", "public"),
            "contributor": m.get("contributor"),
        }

    # --- lazy heavy-data access (scaling.md P4) -----------------------------
    def _lazy_load_calc(self, cid: str) -> None:
        """Fetch a calc's heavy rows (descriptors + conformers) from the store and
        cache them, evicting the least-recently-used calc past AQP_CORPUS_CACHE.
        Only the heavy rows are evicted; the light summary/energy stay resident."""
        if not (self._lazy and self.store):
            return
        if cid in self._descriptors and cid in self._conformers:
            return                    # a descriptors-only prefetch still needs the geometry
        payload = self.store.calc_payload(cid) or {}
        self._descriptors[cid] = payload.get("descriptors", []) or []
        self._conformers[cid] = payload.get("conformers", []) or []
        if payload.get("energy_h") is not None:
            self._energy.setdefault(cid, payload["energy_h"])
        self._lazy_lru.append(cid)
        while len(self._lazy_lru) > self._corpus_cache_cap:
            old = self._lazy_lru.pop(0)
            if old != cid:
                self._descriptors.pop(old, None)
                self._conformers.pop(old, None)

    def prefetch_descriptors(self, calc_ids: list[str]) -> None:
        """Warm the descriptor cache for many calcs in a fixed number of queries.

        Without this, iterating molecules costs one store round-trip each -- the
        pattern behind both the missing-index incident and the 26s export."""
        if not (self._lazy and self.store):
            return
        want = [c for c in dict.fromkeys(calc_ids) if c and c not in self._descriptors]
        if not want or not hasattr(self.store, "calc_descriptors_batch"):
            return
        try:
            batch = self.store.calc_descriptors_batch(want)
        except Exception:
            return                                   # fall back to per-calc loads
        for cid in want:
            self._descriptors[cid] = batch.get(cid, [])
            self._lazy_lru.append(cid)
        while len(self._lazy_lru) > self._corpus_cache_cap:
            old = self._lazy_lru.pop(0)
            if old not in want:                      # don't evict what we just warmed
                self._descriptors.pop(old, None)
                self._conformers.pop(old, None)

    def _descriptors_for(self, cid: str | None) -> list:
        if cid is None:
            return []
        if cid not in self._descriptors and self._lazy:
            self._lazy_load_calc(cid)
        return self._descriptors.get(cid, [])

    def _conformers_for(self, cid: str | None) -> list:
        if cid is None:
            return []
        if cid not in self._conformers and self._lazy:
            self._lazy_load_calc(cid)
        return self._conformers.get(cid, [])

    def _cap_selection(self, molecules: list, cap: int | None = None) -> tuple[list, dict | None]:
        """Bound an interactive-analytics selection to ``cap`` (default
        AQP_ANALYTICS_CAP) molecules. Above the cap, take a deterministic
        inchikey-strided sample (representative + stable, so the cache key is
        stable). Returns (molecules, sampled|None)."""
        cap = cap or self._analytics_cap
        n = len(molecules)
        if n <= cap:
            return molecules, None
        ordered = sorted(molecules, key=lambda m: m["inchikey"])
        step = n / cap
        sampled = [ordered[int(i * step)] for i in range(cap)]
        return sampled, {"n": len(sampled), "of": n}

    def browse_molecules_page(self, tag: str | None = None, substructure: str | None = None,
                              smiles: str | None = None, limit: int = 48,
                              cursor: str | None = None, viewer: str | None = None,
                              q: str | None = None, level_of_theory: str | None = None,
                              conformer_source: str | None = None) -> dict:
        """Keyset-paginated dataset page for the browser UI -- bounded work per
        request (see docs/modernization/scaling.md). Returns
        ``{items, next_cursor, total}``, ordered by inchikey. ``viewer`` gates
        moderation visibility (None -> public-only shared corpus).

        With a durable store and no substructure filter, the page comes from SQL
        keyset pagination (scales past the in-memory set). The substructure path
        and the no-store fallback filter/sort/slice in memory."""
        limit = max(1, min(int(limit or 48), 200))
        # the method filter needs per-calc metadata, which only the in-memory path has
        if substructure or self.store is None or level_of_theory or conformer_source:
            rows = self.browse_molecules(tag=tag, substructure=substructure, smiles=smiles,
                                         viewer=viewer, q=q, level_of_theory=level_of_theory,
                                         conformer_source=conformer_source)
            rows.sort(key=lambda r: r["inchikey"])
            total = len(rows)
            start = next((i for i, r in enumerate(rows) if r["inchikey"] > cursor), total) if cursor else 0
            page = rows[start:start + limit]
        else:
            store_rows = self.store.list_molecules_page(tag=tag, smiles=smiles, limit=limit,
                                                        cursor=cursor, viewer=viewer, q=q)
            total = self.store.count_molecules(tag=tag, smiles=smiles, viewer=viewer, q=q)
            page = [self._dataset_row(r["inchikey"], self._molecules.get(r["inchikey"], r))
                    for r in store_rows]
        next_cursor = page[-1]["inchikey"] if len(page) == limit else None
        return {"items": page, "next_cursor": next_cursor, "total": total}

    # --- moderation: contribution submissions (moderation.md) -------------------
    def _persist_submissions(self) -> None:
        if self.store is not None:
            try:
                self.store.put_state("submissions", {"submissions": self._submissions,
                                                     "counter": self._submission_counter})
            except Exception:
                pass

    def my_staged_molecules(self, submitter: str) -> list:
        """The contributor's own private (not-yet-shared) molecules."""
        return [self._dataset_row(ik, m) for ik, m in self._molecules.items()
                if m.get("visibility") == "private" and m.get("contributor") == submitter]

    def _resolve_staged(self, submitter: str, kind: str, ref) -> list:
        def mine_private(ik):
            m = self._molecules.get(ik, {})
            return m.get("visibility") == "private" and m.get("contributor") == submitter
        if kind == "molecules":
            return sorted(ik for ik in (ref or []) if mine_private(ik))
        if kind == "tag":
            return sorted(ik for ik, m in self._molecules.items()
                          if ref in (m.get("tags") or []) and mine_private(ik))
        if kind == "project":
            proj = self._projects.get(ref)
            pool = proj["molecules"] if proj and proj.get("owner") == submitter else set()
            return sorted(ik for ik in pool if mine_private(ik))
        raise ValueError("kind must be project | tag | molecules")

    def create_submission(self, submitter: str, payload: dict) -> dict:
        """Request to publish the submitter's staged molecules -> a pending record
        (snapshots the resolved inchikeys) for admin review."""
        from datetime import datetime
        kind = payload.get("kind", "molecules")
        proposed_tag = (payload.get("proposed_tag") or "").strip()
        if not proposed_tag:
            raise ValueError("proposed_tag is required")
        iks = self._resolve_staged(submitter, kind, payload.get("ref"))
        if not iks:
            raise ValueError("no staged (private) molecules of yours match this request")
        self._submission_counter += 1
        sid = f"sub-{self._submission_counter}"
        sub = {"id": sid, "submitter": submitter, "kind": kind, "ref": payload.get("ref"),
               "inchikeys": iks, "n": len(iks), "proposed_tag": proposed_tag,
               "note": payload.get("note", ""), "status": "pending",
               "created_at": datetime.utcnow().isoformat(),
               "reviewed_by": None, "reviewed_at": None, "decision_note": None}
        self._submissions[sid] = sub
        self._persist_submissions()
        return sub

    def list_submissions(self, submitter: str) -> list:
        return sorted((s for s in self._submissions.values() if s["submitter"] == submitter),
                      key=lambda s: s["created_at"], reverse=True)

    def withdraw_submission(self, sid: str, submitter: str) -> None:
        s = self._submissions.get(sid)
        if s is None or s["submitter"] != submitter:
            raise KeyError(sid)
        if s["status"] != "pending":
            raise ValueError("only a pending submission can be withdrawn")
        del self._submissions[sid]
        self._persist_submissions()

    # --- moderation: admin review ----------------------------------------------
    def admin_submissions(self) -> list:
        """The moderation queue -- every submission, pending first."""
        order = {"pending": 0, "approved": 1, "rejected": 2}
        return sorted(self._submissions.values(),
                      key=lambda s: (order.get(s["status"], 9), s["created_at"]))

    def approve_submission(self, sid: str, admin: str, tag: str | None = None,
                           note: str | None = None) -> dict:
        """Promote a pending submission's molecules private -> public under a tag,
        stamping provenance. The ONLY path (besides seed/import) to public."""
        from datetime import datetime
        s = self._submissions.get(sid)
        if s is None:
            raise KeyError(sid)
        if s["status"] != "pending":
            raise ValueError("submission already reviewed")
        final_tag = (tag or s.get("proposed_tag") or "").strip()
        for ik in s.get("inchikeys", []):
            m = self._molecules.get(ik)
            if m is not None:
                m["visibility"] = "public"
                if final_tag:
                    m["tags"] = sorted(set(m.get("tags") or []) | {final_tag})
            if self.store is not None:
                try:
                    self.store.set_public(ik, final_tag or None)
                except Exception:
                    pass
        s.update({"status": "approved", "reviewed_by": admin, "proposed_tag": final_tag,
                  "reviewed_at": datetime.utcnow().isoformat(), "decision_note": note})
        self._persist_submissions()
        return s

    def reject_submission(self, sid: str, admin: str, note: str | None = None) -> dict:
        """Decline a submission -- the contributor's molecules stay private (nothing
        deleted); they see the note and can fix + resubmit."""
        from datetime import datetime
        s = self._submissions.get(sid)
        if s is None:
            raise KeyError(sid)
        if s["status"] != "pending":
            raise ValueError("submission already reviewed")
        s.update({"status": "rejected", "reviewed_by": admin,
                  "reviewed_at": datetime.utcnow().isoformat(), "decision_note": note})
        self._persist_submissions()
        return s

    def can_delete_molecule(self, inchikey: str, user: str | None) -> bool:
        """Admin deletes anything. A PRIVATE molecule is deletable only by its own
        contributor (staging is yours alone). A PUBLIC molecule: a no-data mistake
        anyone may clean up, but one with data is admin-only (protect the corpus)."""
        if self.is_admin(user):
            return True
        m = self._molecules.get(inchikey, {})
        if m.get("visibility") == "private":
            return m.get("contributor") == user
        # a public molecule with no result: removable by whoever owns every run on
        # it (vacuously, anyone when it has none -- an accidental add)
        if self.molecule_has_data(inchikey):
            return False
        return all(self.owns_calc(r, user) for r in
                   (self._jobs.get(c) for c in self._calc_ids_for(inchikey)) if r is not None)

    @staticmethod
    def _matches_smarts(smiles: str, smarts) -> bool:
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles)
        return bool(mol and mol.HasSubstructMatch(smarts))

    def _register_job(self, cid: str, record) -> None:
        """Put a job AND maintain the inchikey->calc_ids index. Every job insert
        must go through here so _calc_ids_for stays O(1)."""
        self._jobs.put(cid, record)
        ik = record.spec.metadata.get("inchikey")
        if ik:
            lst = self._calc_ids_by_ik.setdefault(ik, [])
            if cid not in lst:
                lst.append(cid)

    def _calc_ids_for(self, inchikey: str) -> list[str]:
        return list(self._calc_ids_by_ik.get(inchikey, []))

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
    def submit_calculation(self, inchikey: str, engine: str, workflow: str,
                           conformer_source: str = "rdkit", options: dict | None = None,
                           user: str | None = None) -> JobRecord:
        if inchikey not in self._molecules:
            raise MoleculeNotFound(inchikey)
        if engine not in self.known_engines:
            raise ValueError(f"unknown engine {engine!r}; known: {self.known_engines}")
        options = self.validate_method_options(engine, options)
        ex = self.executor_for(user)                  # the caller's cluster, or the app default
        self._counter += 1
        calc_id = f"calc-{self._counter}"
        spec = JobSpec(name=calc_id, command=[engine],  # placeholder; real cmd built by the engine
                       metadata={"inchikey": inchikey, "engine": engine, "workflow": workflow,
                                 "conformer_source": conformer_source, "options": dict(options or {}),
                                 "submitted_by": user})
        record = JobRecord(spec=spec, status=JobStatus.CREATED,
                           executor=(ex.name if ex else "local"), n_submissions=1)
        self._register_job(calc_id, record)
        self._energy[calc_id] = None

        if ex and engine in self._engines:
            # actually run it, in the background, updating status live
            import threading

            threading.Thread(target=self._run_calc, args=(calc_id, inchikey, engine, ex),
                             daemon=True).start()
        else:
            record.status = JobStatus.SUBMITTED       # skeleton mode: recorded only
        return record

    # --- campaigns: batch featurization of many molecules -------------------------
    #: a submitted/running calc older than this (minutes) is flagged as stalled
    STALL_MINUTES = 180
    #: Max concurrent calcs a campaign worker drives (bounds cluster + thread load).
    #: Each worker drives ONE molecule and runs its conformers sequentially, so this
    #: is also the ceiling on simultaneous cluster jobs. Raise it via
    #: AQP_CAMPAIGN_CONCURRENCY if your scheduler will take more.
    CAMPAIGN_CONCURRENCY = int(os.environ.get("AQP_CAMPAIGN_CONCURRENCY", "8"))

    # --- method selection: one source of truth for runs, preflight and the UI -----
    def _resolved_method(self, engine: str, opts: dict) -> dict:
        """The method a run with these options WILL use: user choice, else the
        engine's own configured default. Keys: functional, opt_basis, sp_basis,
        solvent (None = gas phase), solvation, optimize."""
        eng = self._engines.get(engine)
        model = opts.get("solvation_model")
        if model == "none":
            solvent, solvation = None, None
        else:
            solvent = opts.get("solvent") or getattr(eng, "solvent", None)
            solvation = model or getattr(eng, "solvation", None)
        return {
            "functional": opts.get("functional") or getattr(eng, "method", None)
                          or DEFAULT_FUNCTIONAL.get(engine, ""),
            "opt_basis": opts.get("opt_basis") or opts.get("basis")
                         or getattr(eng, "opt_basis", None) or getattr(eng, "basis", None)
                         or "def2-SVP",
            "sp_basis": opts.get("sp_basis") or getattr(eng, "sp_basis", None),
            "solvent": solvent, "solvation": solvation,
            "optimize": opts.get("geometry", "optimize") != "input",
        }

    def level_of_theory_for(self, engine: str, opts: dict,
                            conformer_source: str = "rdkit") -> str:
        """The level-of-theory string for a run -- recorded on the calc, shown in
        preflight, and what the Dataset's method filter groups by. A single point on
        an unoptimized geometry says where the geometry came from (SP//MMFF94), so
        it is never pooled with a DFT-optimized run at the same functional."""
        from ..engines import level_of_theory as _lot
        if engine in ("gaussian", "orca"):
            r = self._resolved_method(engine, opts)
            eng = self._engines.get(engine)
            if r["optimize"]:
                return _lot(r["functional"], r["opt_basis"], sp_basis=r["sp_basis"],
                            solvent=r["solvent"], solvation=r["solvation"],
                            linked=getattr(eng, "linked", False))
            sp = _lot(r["functional"], r["sp_basis"] or r["opt_basis"],
                      solvent=r["solvent"], solvation=r["solvation"])
            return f"{sp}//{'GFN2-xTB' if conformer_source == 'crest' else 'MMFF94'}"
        if engine == "xtb":
            return f"GFN{opts.get('gfn', 2)}-xTB"
        if engine == "mlip":
            return opts.get("mlip_model") or getattr(self._engines.get("mlip"), "model", None) or "MLIP"
        if engine == "crest":
            return "CREST (GFN2-xTB)"
        return engine

    def method_catalog(self) -> dict:
        """Per-engine pick-lists + the defaults a run uses when the user picks
        nothing -- read from the configured engines, so the form shows what will
        actually run (the engines default to SMD(dichloromethane), not gas phase)."""
        from ..engines.gaussian import _DISPLAY_BASIS, _disp
        out = {}
        for engine in self.known_engines:
            cat = METHOD_CATALOG.get(engine)
            if cat is None:
                continue
            entry = {k: list(v) for k, v in cat.items()}
            if engine in ("gaussian", "orca"):
                r = self._resolved_method(engine, {})
                solvents = [{"value": v, "label": lab} for v, lab in cat["solvents"]]
                dflt_solv = r["solvent"]
                if dflt_solv:                         # match the engine default to a list entry
                    hit = next((x["value"] for x in solvents
                                if x["value"].lower() == dflt_solv.lower()
                                or x["label"].lower() == dflt_solv.lower()), None)
                    if hit is None:
                        solvents.insert(0, {"value": dflt_solv, "label": dflt_solv})
                    else:
                        dflt_solv = hit
                entry["solvents"] = solvents
                entry["defaults"] = {
                    "functional": r["functional"],
                    "opt_basis": _disp(r["opt_basis"], _DISPLAY_BASIS),
                    "sp_basis": _disp(r["sp_basis"], _DISPLAY_BASIS) if r["sp_basis"] else None,
                    "solvation_model": (r["solvation"] or "SMD").upper() if dflt_solv else "none",
                    "solvent": dflt_solv or "", "geometry": "optimize"}
                entry["two_basis"] = bool(getattr(self._engines.get(engine), "linked", False))
            elif engine == "mlip":
                entry["defaults"] = {"mlip_model": getattr(self._engines.get("mlip"), "model", None)
                                     or "uma-s"}
            out[engine] = entry
        return out

    def validate_method_options(self, engine: str, opts: dict | None) -> dict:
        """Refuse options that can't be right before anything is queued. Returns a
        cleaned copy. ValueError carries a message for the user."""
        opts = {k: ("" if v is None else str(v)).strip() for k, v in (opts or {}).items()}
        opts = {k: v for k, v in opts.items() if v != ""}
        for key in ("functional", "basis", "opt_basis", "sp_basis", "solvent", "mlip_model"):
            if key in opts and not _METHOD_TOKEN.match(opts[key]):
                raise ValueError(f"{key.replace('_', ' ')} {opts[key]!r} is not a valid keyword")
        if opts.get("geometry", "optimize") not in _GEOMETRY_MODES:
            raise ValueError(f"geometry must be one of {', '.join(_GEOMETRY_MODES)}")
        model = opts.get("solvation_model")
        if model and model != "none":
            allowed = (METHOD_CATALOG.get(engine) or {}).get("solvation_models")
            if allowed and model.upper() not in allowed:
                raise ValueError(f"{engine} does not support the {model} solvation model "
                                 f"(choose {', '.join(allowed)} or gas phase)")
            opts["solvation_model"] = model.upper()
            if not opts.get("solvent"):
                raise ValueError(f"choose a solvent for {model.upper()}, or pick gas phase")
        if "n_conformers" in opts:
            try:
                n = int(opts["n_conformers"])
            except ValueError:
                raise ValueError("number of conformers must be a whole number")
            if not 1 <= n <= 50:
                raise ValueError("number of conformers must be between 1 and 50")
        return opts

    def campaign_preflight(self, rows: list[dict], engine: str,
                           conformer_source: str = "rdkit",
                           options: dict | None = None) -> dict:
        """Validate + summarize a batch WITHOUT submitting: valid/invalid/duplicate
        counts, the level of theory, and estimated work. This is the review screen
        the audit asked for -- 'never wait until submission to tell the user
        something failed.'"""
        from rdkit import Chem
        opts = self.validate_method_options(engine, options)
        valid, invalid, seen = [], [], set()
        n_dup = 0
        for row in rows:
            smi = (row.get("smiles") or "").strip()
            if not smi:
                continue
            m = Chem.MolFromSmiles(smi)
            if m is None:
                invalid.append(smi)
                continue
            can = Chem.MolToSmiles(m)
            if can in seen:
                n_dup += 1
                continue
            seen.add(can)
            valid.append(can)
        n_unique = len(valid)
        n_conf = None if conformer_source == "crest" else max(1, int(opts.get("n_conformers", 5) or 5))
        warnings = []
        if invalid:
            warnings.append(f"{len(invalid)} invalid SMILES will be skipped")
        if n_dup:
            warnings.append(f"{n_dup} duplicate structure(s) will be de-duplicated")
        if engine not in self.known_engines:
            warnings.append(f"engine '{engine}' is not available in this deployment "
                            f"(available: {', '.join(sorted(self.known_engines))})")
        if not n_unique:
            warnings.append("no valid unique molecules to submit")
        return {
            "engine": engine, "engine_available": engine in self.known_engines,
            "level_of_theory": self.level_of_theory_for(engine, opts, conformer_source),
            "conformer_source": conformer_source, "n_conformers": n_conf,
            "n_rows": len([r for r in rows if (r.get("smiles") or "").strip()]),
            "n_valid": n_unique, "n_invalid": len(invalid), "n_duplicates": n_dup,
            "invalid": invalid[:50],
            "est_calculations": n_unique,
            "est_conformers": n_unique * (n_conf or 1),
            "warnings": warnings,
        }

    def submit_campaign(self, name: str | None, rows: list[dict], engine: str,
                        workflow: str = "single_point", conformer_source: str = "rdkit",
                        options: dict | None = None, owner: str | None = None,
                        stage_private: bool = False) -> dict:
        """Create a campaign from parsed CSV rows ({smiles, name?, tags?}) and submit a
        calculation per molecule. Returns the campaign summary. Invalid SMILES are
        skipped and reported in the summary."""
        from datetime import datetime

        from ..execute import JobRecord, JobSpec, JobStatus
        if engine not in self.known_engines:
            raise ValueError(f"unknown engine {engine!r}; known: {self.known_engines}")
        options = self.validate_method_options(engine, options)

        self._campaign_counter += 1
        camp_id = f"camp-{self._campaign_counter}"
        # The campaign's name IS the dataset tag. A campaign is "these molecules, this
        # method, this run"; a tag is the durable name of what it produced. Keeping
        # them separate meant a finished batch was not findable in the browser at all
        # unless the CSV happened to carry its own tags.
        camp_tag = (name or camp_id).strip()
        calc_ids, skipped = [], []
        for row in rows:
            smi = (row.get("smiles") or "").strip()
            if not smi:
                continue
            tags = list(row.get("tags") or [])
            if camp_tag and camp_tag not in tags:
                tags.append(camp_tag)
            try:
                # A standalone campaign's molecules go straight into the shared
                # corpus, as they always have: staging them would hide a finished
                # batch behind moderation. A campaign run from a PRIVATE project is
                # the exception -- an unstaged add would publish the project's
                # molecules ("public wins" on re-add), so they stay staged.
                mol = self.add_molecule({"canonical_smiles": smi, "tags": tags},
                                        contributor=owner if stage_private else None)
            except Exception:
                skipped.append(smi)
                continue
            self._counter += 1
            calc_id = f"calc-{self._counter}"
            meta = {"inchikey": mol["inchikey"], "engine": engine, "workflow": workflow,
                    "conformer_source": conformer_source, "options": dict(options or {}),
                    "campaign_id": camp_id, "created_at": datetime.utcnow().isoformat()}
            spec = JobSpec(name=calc_id, command=[engine], metadata=meta)
            self._register_job(calc_id, JobRecord(spec=spec, status=JobStatus.CREATED,
                              executor=(self.executor.name if self.executor else "local"), n_submissions=1))
            self._energy[calc_id] = None
            calc_ids.append(calc_id)

        self._campaigns[camp_id] = {"id": camp_id, "name": name or camp_id, "engine": engine,
                                    "workflow": workflow, "owner": owner, "calc_ids": calc_ids,
                                    "skipped": skipped, "created_at": datetime.utcnow().isoformat()}
        self._persist_campaigns()
        if calc_ids:
            import threading
            threading.Thread(target=self._run_campaign, args=(camp_id,), daemon=True).start()
        return self.campaign_summary(camp_id)

    def _run_campaign(self, camp_id: str) -> None:
        """Drive a campaign's calcs with bounded concurrency (so thousands of
        molecules don't spawn thousands of threads or flood the scheduler)."""
        from concurrent.futures import ThreadPoolExecutor

        from ..execute import JobStatus
        camp = self._campaigns.get(camp_id)
        if not camp:
            return
        from ..execute import FailureKind
        ex = self.executor_for(camp.get("owner"))    # run on the campaign owner's cluster
        # The first run that fails on a cluster SETUP problem (a scratch folder the
        # cluster does not have) stops the rest: they would all fail the same way.
        # Before, a 716-molecule campaign made 715 SSH round trips to fail 715 times.
        halt: dict = {}

        def run_one(calc_id):
            rec = self._jobs.get(calc_id)
            if rec is None or rec.status not in (JobStatus.CREATED, JobStatus.FAILED):
                return
            if halt:
                rec.status = JobStatus.FAILED
                rec.failure_kind = FailureKind.SETUP
                rec.detail = f"not submitted: {halt['detail']}"
                return
            ink, eng = rec.spec.metadata["inchikey"], rec.spec.metadata["engine"]
            if ex and eng in self._engines:
                self._run_calc(calc_id, ink, eng, ex)     # synchronous here; pool bounds it
                if rec.failure_kind is FailureKind.SETUP:
                    halt.setdefault("detail", rec.detail)
            else:
                rec.status = JobStatus.SUBMITTED
        with ThreadPoolExecutor(max_workers=self.CAMPAIGN_CONCURRENCY) as pool:
            pool.map(run_one, list(camp["calc_ids"]))

    def _persist_campaigns(self) -> None:
        if self.store is None:
            return
        try:
            self.store.put_state("campaigns", {"campaigns": self._campaigns,
                                               "counter": self._campaign_counter})
        except Exception:
            pass

    def can_see_campaign(self, camp_id: str, user: str | None) -> bool:
        """A campaign is its owner's (and an admin's). Its name, its molecules' SMILES
        and its failures are nobody else's business."""
        camp = self._campaigns.get(camp_id)
        if camp is None:
            return False
        if self.is_admin(user):
            return True
        if camp.get("owner") is None:                 # anonymous batch: see owns_calc
            return self.anonymous_compute
        return camp.get("owner") == user

    def list_campaigns_for(self, user: str | None) -> list[dict]:
        """The viewer's campaigns: their own, or all of them for an admin."""
        return [c for c in self.list_campaigns() if self.can_see_campaign(c["id"], user)]

    def list_campaigns(self, owner: str | None = None) -> list[dict]:
        camps = [c for c in self._campaigns.values() if owner is None or c.get("owner") == owner]
        return [self.campaign_summary(c["id"], attention_limit=0) for c in
                sorted(camps, key=lambda c: c.get("created_at", ""), reverse=True)]

    def campaign_summary(self, camp_id: str, attention_limit: int = 50) -> dict:
        """Aggregate progress for a campaign: status counts + a *bounded* list of
        jobs needing attention (failed / inspect / stalled). Scales to thousands of
        molecules because the UI polls counts, not per-job rows."""
        from collections import Counter
        from datetime import datetime

        camp = self._campaigns.get(camp_id)
        if camp is None:
            raise KeyError(camp_id)
        counts: Counter = Counter()
        attention, n_attention = [], 0
        terminal_bad = {"failed", "inspect", "incomplete"}
        for calc_id in camp["calc_ids"]:
            rec = self._jobs.get(calc_id)
            if rec is None:
                continue
            st = rec.status.value
            stalled = False
            if st in ("submitted", "running", "created"):
                ca = rec.spec.metadata.get("created_at")
                if ca:
                    try:
                        age_min = (datetime.utcnow() - datetime.fromisoformat(ca)).total_seconds() / 60
                        stalled = age_min > self.STALL_MINUTES
                    except ValueError:
                        pass
            counts[("stalled" if stalled else st)] += 1
            if st in terminal_bad or stalled:
                n_attention += 1
                if len(attention) < attention_limit:
                    m = rec.spec.metadata
                    attention.append({
                        "calc_id": calc_id, "inchikey": m.get("inchikey"),
                        "smiles": self._molecules.get(m.get("inchikey"), {}).get("canonical_smiles"),
                        "status": "stalled" if stalled else st,
                        "failure_kind": rec.failure_kind.value if rec.failure_kind else None,
                        "detail": getattr(rec, "detail", "")})
        total = len(camp["calc_ids"])
        done = counts.get("done", 0) + counts.get("uploaded", 0)
        return {"id": camp_id, "name": camp["name"], "engine": camp["engine"],
                "workflow": camp["workflow"], "owner": camp.get("owner"),
                "created_at": camp.get("created_at"), "total": total, "done": done,
                "counts": dict(counts), "attention_count": n_attention,
                "attention": attention, "skipped": camp.get("skipped", [])}

    def retry_campaign(self, camp_id: str) -> dict:
        """Re-queue a campaign's failed/stalled calcs (resets them to CREATED and
        re-runs)."""
        from datetime import datetime

        from ..execute import JobStatus
        camp = self._campaigns.get(camp_id)
        if camp is None:
            raise KeyError(camp_id)
        n = 0
        for calc_id in camp["calc_ids"]:
            rec = self._jobs.get(calc_id)
            if rec is None:
                continue
            if rec.status in (JobStatus.FAILED, JobStatus.INSPECT, JobStatus.INCOMPLETE):
                rec.status = JobStatus.CREATED
                rec.failure_kind = None
                rec.spec.metadata["created_at"] = datetime.utcnow().isoformat()
                n += 1
        if n:
            import threading
            threading.Thread(target=self._run_campaign, args=(camp_id,), daemon=True).start()
        return {"retried": n, **self.campaign_summary(camp_id, attention_limit=0)}

    def _run_geometry(self, engine_obj, workdir: str, xyz_path: str, bkw: dict, record,
                      executor=None):
        """Submit one geometry, poll to a terminal state, fetch+parse. Returns
        (EngineOutput, out_dir, JobResult)."""
        import os
        import time

        from ..execute import JobStatus as _JS

        spec = engine_obj.build_jobspec(xyz_path, workdir, **bkw)
        ex = executor or self.executor               # per-user executor, else app default
        handle = ex.submit(spec)
        record.remote_job_id = handle.job_id
        record.status = _JS.SUBMITTED
        while True:
            status = ex.poll(handle)
            if status in (_JS.DONE, _JS.FAILED):
                break
            record.status = status
            time.sleep(3)
        result = ex.result(handle, local_dir=os.path.join(workdir, "out"))
        out_dir = result.output_dir or os.path.join(workdir, "out")
        return engine_obj.parse(result, out_dir), out_dir, result

    def _crest_ensemble(self, calc_id: str, smiles: str, workdir: str, n_conf: int,
                        record, executor, progress) -> list:
        """Run a CREST conformer search on the cluster; return its ``n_conf``
        lowest-energy conformers as ``[(xyz_text, energy_h), ...]``. Raises when
        CREST is not configured or finds nothing, so the run fails with that reason
        instead of quietly falling back to RDKit under a CREST label."""
        import os

        from ..engines import smiles_to_xyz
        from ..engines.inputs import parse_xyz_conformers
        from ..execute import JobStatus as _JS

        crest = (self._engines or {}).get("crest")
        if crest is None:
            raise RuntimeError("CREST is not available on this server")
        progress("conformers", 0.05, "Searching conformers with CREST")
        cdir = os.path.join(workdir, "crest")
        os.makedirs(cdir, exist_ok=True)
        seed = os.path.join(cdir, "seed.xyz")
        smiles_to_xyz(smiles, seed, calc_id)
        out, _out_dir, result = self._run_geometry(crest, cdir, seed, {}, record, executor)
        confs = parse_xyz_conformers(out.ensemble_path) if out.ensemble_path else []
        if result.status is not _JS.DONE or not confs:
            raise RuntimeError(
                "the CREST conformer search failed"
                + (f" (exit code {result.exit_code})" if result.exit_code not in (None, 0) else "")
                + " -- check that CREST is installed and set under Compute > Scratch folder, engines & account")
        confs.sort(key=lambda c: c["energy_h"] if c.get("energy_h") is not None else 0.0)
        return [(c["xyz"], c.get("energy_h")) for c in confs[:n_conf]]

    def _run_calc(self, calc_id: str, inchikey: str, engine: str, executor=None) -> None:
        """Background: prep geometry(ies), run the engine, parse. With
        ``n_conformers > 1`` it runs the engine per RDKit conformer and
        Boltzmann-averages the descriptors (the auto-qchem conformer workflow)."""
        import os

        from ..engines import generate_conformers, smiles_to_xyz
        from ..execute import FailureKind as _FK
        from ..execute import JobStatus as _JS
        from ..featurize.aggregate import boltzmann_aggregate_descriptors

        record = self._jobs.get(calc_id)
        # live stage progress -- written from this worker thread, read by the API
        # thread in _calc_row (a whole-dict assignment under the GIL, best-effort).
        def _prog(stage, pct, label):
            record.spec.metadata["progress"] = {"stage": stage, "pct": round(float(pct), 3),
                                                 "label": label}
        try:
            # NB: the row is NOT marked RUNNING here. Everything up to the first
            # _run_geometry is local work (workdir, level of theory, RDKit conformer
            # generation), so claiming "running" made a campaign report 8 running
            # jobs the instant it launched while the cluster queue was still empty.
            # RUNNING is set where a job is actually dispatched; until then the live
            # `progress` field carries the real stage ("Preparing", "Generating N
            # conformers"), which is what the progress bar reads.
            _prog("prep", 0.02, "Preparing")
            workdir = os.path.join(self.run_root, calc_id)
            os.makedirs(workdir, exist_ok=True)
            engine_obj = self._engines[engine]
            opts = (record.spec.metadata.get("options") or {})
            bkw = {}
            if opts.get("functional"): bkw["method"] = opts["functional"]
            if opts.get("opt_basis") or opts.get("basis"):
                bkw["basis"] = opts.get("opt_basis") or opts["basis"]
            if opts.get("mlip_model"): bkw["model"] = opts["mlip_model"]
            if getattr(engine_obj, "kind", None) == "dft":
                if opts.get("sp_basis"): bkw["sp_basis"] = opts["sp_basis"]
                if opts.get("geometry") == "input": bkw["optimize"] = False
                if opts.get("solvation_model") == "none":
                    # explicit gas phase. Omitting the solvent (what "gas phase" used
                    # to send) fell through to the engine default, SMD(DCM).
                    bkw["solvent"] = ""
                else:
                    if opts.get("solvent"): bkw["solvent"] = opts["solvent"]
                    if opts.get("solvation_model"): bkw["solvation"] = opts["solvation_model"]
            # record the level of theory so the detail view shows what the
            # descriptors were computed at (same function preflight shows)
            lot = self.level_of_theory_for(
                engine, opts, record.spec.metadata.get("conformer_source", "rdkit"))
            if getattr(engine_obj, "kind", None) == "dft" or engine in ("xtb", "mlip"):
                record.spec.metadata["level_of_theory"] = lot
            smiles = self._molecules[inchikey]["canonical_smiles"]
            # default to a 5-conformer RDKit ensemble (Boltzmann-averaged descriptors).
            # CREST is a conformer *source* -- it samples its own ensemble from one
            # seed, so the RDKit-ensemble path doesn't apply there.
            conformer_source = record.spec.metadata.get("conformer_source", "rdkit")
            n_conf = max(1, int(opts.get("n_conformers", 5) or 5))
            # CREST as the conformer source: actually run the CREST search on the
            # cluster and compute on its lowest-energy conformers. Before, this
            # branch only forced a single RDKit conformer -- CREST never ran, yet
            # the run was recorded at "...//GFN2-xTB".
            ensemble = None
            if conformer_source == "crest" and engine != "crest":
                ensemble = self._crest_ensemble(calc_id, smiles, workdir, n_conf,
                                                record, executor, _prog)
            elif engine == "crest":
                n_conf = 1

            if n_conf <= 1 and ensemble is None:
                _prog("geometry", 0.2, "Optimizing geometry")
                record.status = _JS.RUNNING          # now it really is on the cluster
                xyz = os.path.join(workdir, "mol.xyz")
                smiles_to_xyz(smiles, xyz, calc_id)
                out, out_dir, result = self._run_geometry(engine_obj, workdir, xyz, bkw, record, executor)
                record.status = _JS.RUNNING
                _prog("descriptors", 0.9, "Extracting descriptors")
                self._energy[calc_id] = out.energy_h
                confs = self._collect_conformers(out, out_dir)
                rows = self._extract_descriptors(engine_obj, out_dir) + self._geometric_rows(confs)
                self._descriptors[calc_id] = rows
                self._calc_has_desc[calc_id] = bool(rows)
                self._conformers[calc_id] = confs
                failure_kind, status = result.failure_kind, result.status
            else:
                if ensemble is None:
                    _prog("conformers", 0.08, f"Generating {n_conf} conformers")
                    ensemble = generate_conformers(smiles, n_conformers=n_conf, name=calc_id)
                n_ens = len(ensemble) or 1
                per_conf_rows, energies, geoms = [], [], []
                failure_kind, status = None, _JS.DONE
                for ci, (xyz_text, _mmff_e) in enumerate(ensemble):
                    _prog("geometry", 0.1 + 0.78 * (ci / n_ens),
                          f"Optimizing conformer {ci + 1}/{n_ens}")
                    record.status = _JS.RUNNING     # keep the row "running" across the ensemble
                    cdir = os.path.join(workdir, f"conf{ci}")
                    os.makedirs(cdir, exist_ok=True)
                    xyz = os.path.join(cdir, "mol.xyz")
                    open(xyz, "w").write(xyz_text)
                    out, out_dir, result = self._run_geometry(engine_obj, cdir, xyz, bkw, record, executor)
                    cgeoms = self._collect_conformers(out, out_dir)
                    per_conf_rows.append(self._extract_descriptors(engine_obj, out_dir)
                                         + self._geometric_rows(cgeoms))
                    energies.append(out.energy_h)
                    geoms.append({"energy_h": out.energy_h,
                                  "xyz": cgeoms[0]["xyz"] if cgeoms else xyz_text})
                    failure_kind, status = result.failure_kind, result.status
                _prog("descriptors", 0.92, "Aggregating descriptors")
                # Boltzmann-weight by QM energy when every conformer has one, else equal
                use_e = energies if all(e is not None for e in energies) else []
                self._descriptors[calc_id] = boltzmann_aggregate_descriptors(per_conf_rows, use_e)
                self._calc_has_desc[calc_id] = bool(self._descriptors[calc_id])
                self._conformers[calc_id] = geoms
                have = [e for e in energies if e is not None]
                self._energy[calc_id] = min(have) if have else None
                record.detail = f"Boltzmann-averaged over {len(ensemble)} conformers"

            # A QM job that finished without a single energy did not really run. The
            # geometric descriptors (SASA, buried volume) come from the input
            # conformer, not the QM output, so they are present either way -- which is
            # how a whole ORCA campaign was recorded DONE with no energies and no QM
            # descriptors at all. Refuse to call that a success -- for one conformer
            # as well as for an ensemble (the single-conformer path never checked, so
            # an ORCA run whose MPI launch failed on Slurm came back "done").
            if (self._energy.get(calc_id) is None and status is _JS.DONE
                    and getattr(engine_obj, "kind", "dft") == "dft"):
                status = _JS.FAILED
                failure_kind = _FK.MISSING_OUTPUT
                record.detail = ("the run produced no energy — the engine did not finish "
                                 "(not found, or it stopped with an error: see its output)")

            self._archive_outputs(calc_id, workdir, executor or self.executor)
            if self.store is not None:            # durable record of the finished calc
                try:
                    # Persist the REAL outcome. This hardcoded "done", so a failed job
                    # came back from a restart as a completed calculation with no energy
                    # and no descriptors -- the failure, its reason and its retry button
                    # all silently disappeared.
                    self.store.record_calculation(
                        inchikey, engine, kind=getattr(engine_obj, "kind", "dft"),
                        status=getattr(status, "value", status) or "done",
                        failure_kind=failure_kind,
                        energy_h=self._energy[calc_id], executor=record.executor,
                        remote_job_id=record.remote_job_id, external_id=calc_id,
                        descriptors=self._descriptors[calc_id],
                        conformers=self._conformers[calc_id],
                        level_of_theory=record.spec.metadata.get("level_of_theory"),
                        conformer_source=record.spec.metadata.get("conformer_source"),
                        submitted_by=self.calc_owner(record),
                        outputs_blob=record.spec.metadata.get("outputs_blob"),
                        outputs_bytes=record.spec.metadata.get("outputs_bytes"))
                except Exception as exc:
                    record.detail = f"persist warning: {exc}"
            record.failure_kind = failure_kind
            if failure_kind:
                self._capture_failure(calc_id, locals().get("result"))
            record.spec.metadata.pop("progress", None)   # terminal -> the bar reads from status
            record.status = status                # terminal now; energy already set
        except Exception as exc:                       # never let a worker thread die silently
            import traceback
            record.spec.metadata.pop("progress", None)
            record.status = _JS.FAILED
            record.detail = f"{type(exc).__name__}: {exc}"
            # Without this the row was 'failed' with NO failure_kind and NO
            # diagnostics at all -- the one failure mode the user cannot act on.
            # A profile the cluster cannot honour (its scratch folder) is a setup
            # problem, not missing output: nothing ran, and a retry changes nothing.
            from ..execute import ScratchUnavailable
            record.failure_kind = (_FK.SETUP if isinstance(exc, ScratchUnavailable)
                                   else _FK.MISSING_OUTPUT)
            self._failure_logs[calc_id] = {
                "exit_code": None,
                "detail": f"the app's worker raised before the engine finished: {record.detail}"[:500],
                "log": traceback.format_exc()[-self.FAILURE_LOG_CHARS:],
            }
            if self.store is not None:
                try:
                    self.store.put_state("failure_logs", self._failure_logs)
                except Exception:
                    pass

    #: how much of an engine log to keep for a failed job
    FAILURE_LOG_CHARS = int(os.environ.get("AQP_FAILURE_LOG_CHARS", "4000"))
    #: how many failures to retain diagnostics for
    FAILURE_LOG_KEEP = int(os.environ.get("AQP_FAILURE_LOG_KEEP", "200"))

    def _archive_outputs(self, calc_id: str, workdir: str, executor=None) -> None:
        """Pack the run folder's logs, inputs and final geometries into one .tar.gz in
        the outputs store and remember its key on the calc. Text is scrubbed of the
        cluster account (see scrub_output_text). Best effort: a storage hiccup must
        never fail a calculation that succeeded."""
        import io
        import tarfile
        rec = self._jobs.get(calc_id)
        if self.outputs is None or rec is None or not os.path.isdir(workdir):
            return
        remote = getattr(executor, "remote", None)
        user = getattr(remote, "user", None)
        host = getattr(remote, "host", None)
        if host and "@" in host:
            user, host = user or host.split("@", 1)[0], host.split("@", 1)[1]
        paths = tuple(p for p in (getattr(executor, "scratch_base", None),
                                  *getattr(executor, "_rundirs", {}).values()) if p)
        buf = io.BytesIO()
        n = 0
        try:
            with tarfile.open(fileobj=buf, mode="w:gz") as tar:
                for root, _dirs, files in os.walk(workdir):
                    for fn in sorted(files):
                        full = os.path.join(root, fn)
                        if not fn.lower().endswith(OUTPUT_SUFFIXES) or fn.startswith("."):
                            continue
                        try:
                            if os.path.getsize(full) > OUTPUT_FILE_MAX:
                                continue
                            with open(full, "rb") as f:
                                data = f.read()
                        except OSError:
                            continue
                        try:
                            data = scrub_output_text(data.decode("utf-8"), user=user, host=host,
                                                     paths=paths).encode("utf-8")
                        except UnicodeDecodeError:
                            pass
                        rel = os.path.relpath(full, workdir)
                        info = tarfile.TarInfo(f"{calc_id}/{rel}")
                        info.size, info.mtime, info.mode = len(data), int(os.path.getmtime(full)), 0o644
                        tar.addfile(info, io.BytesIO(data))
                        n += 1
            if not n:
                return
            blob = buf.getvalue()
            key = self.outputs.put(blob)
            rec.spec.metadata["outputs_blob"] = key
            rec.spec.metadata["outputs_bytes"] = len(blob)
        except Exception as exc:
            rec.detail = ((rec.detail or "") + f" · outputs not archived: {exc}").strip(" ·")

    def calc_outputs(self, calc_id: str) -> bytes | None:
        """The run's archived outputs (.tar.gz bytes), or None if none were kept."""
        rec = self._jobs.get(calc_id)
        key = rec.spec.metadata.get("outputs_blob") if rec is not None else None
        if not key or self.outputs is None:
            return None
        return self.outputs.get(key)

    def _capture_failure(self, calc_id: str, result) -> None:
        """Keep why a job failed.

        The executor already fetches the engine's output back from the cluster, but
        nothing kept it -- so a failed job showed a category ('nonzero_exit') with no
        way to see the engine's own words, even though the failure glossary tells the
        user to read them. The run directory is a temp dir that does not survive a
        container restart, so the excerpt is stored with the app state.
        """
        if result is None:
            return
        import glob as _glob

        parts = []
        try:
            out_dir = getattr(result, "output_dir", None)
            # the engine's own log first -- it names the bad keyword or SCF failure
            paths = []
            if out_dir and os.path.isdir(out_dir):
                for pat in ("*.log", "*.out"):
                    paths += sorted(_glob.glob(os.path.join(out_dir, pat)))
            for attr in ("stderr_path", "stdout_path"):
                p = getattr(result, attr, None)
                if p:
                    paths.append(p)
            # Budget the excerpt ACROSS the logs. This used to take a full-size tail
            # from each file, join them, then truncate the join -- so the last file
            # won and the FIRST one was cut away. For ORCA that meant the NMR job's
            # cascade failure survived and job.out, the main job carrying the real
            # error, was discarded: the one thing needed to diagnose the run.
            keep = [p for p in paths[:4]
                    if os.path.isfile(p) and os.path.getsize(p) > 0]
            budget = max(600, self.FAILURE_LOG_CHARS // max(1, len(keep)))
            for path in keep:
                try:
                    with open(path, errors="ignore") as f:
                        text = f.read()[-budget:]
                    if text.strip():
                        parts.append(f"--- {os.path.basename(path)} (tail) ---\n{text.strip()}")
                except Exception:
                    continue
        except Exception:
            pass
        entry = {"exit_code": getattr(result, "exit_code", None),
                 "detail": (getattr(result, "detail", "") or "")[:500],
                 # already budgeted per file above; do not re-truncate the join or
                 # the earliest (most important) log is dropped again
                 "log": "\n\n".join(parts)}
        if not (entry["log"] or entry["detail"] or entry["exit_code"] is not None):
            return
        self._failure_logs[calc_id] = entry
        while len(self._failure_logs) > self.FAILURE_LOG_KEEP:
            self._failure_logs.pop(next(iter(self._failure_logs)))
        if self.store is not None:
            try:
                self.store.put_state("failure_logs", self._failure_logs)
            except Exception:
                pass

    def failure_diagnostics(self, calc_id: str) -> dict:
        """What the engine actually said, for a failed calculation."""
        rec = self._jobs.get(calc_id)
        if rec is None:
            raise KeyError(calc_id)
        entry = self._failure_logs.get(calc_id) or {}
        return {"calculation": calc_id, "status": rec.status.value,
                "failure_kind": rec.failure_kind, **entry}

    def calculation_energy(self, calc_id: str) -> float | None:
        return self._energy.get(calc_id)

    @staticmethod
    def _extract_descriptors(engine, out_dir: str) -> list:
        """cclib-featurize a finished calc's output into descriptor row dicts.

        Best-effort: engines without a descriptor log (e.g. CREST) or outputs
        cclib can't parse (e.g. ORCA 6.0 vs cclib 1.8) yield an empty list.
        """
        import logging
        import os

        if getattr(engine, "name", None) == "xtb":
            # xtb's output is not a format cclib reads: its own parser takes the
            # stdout (frontier orbitals, gap, dipole, energy) plus the `charges`
            # file. Before, every xtb run came back with an energy and no xtb
            # descriptors at all.
            from ..featurize.xtb_log import descriptors_from_xtb
            try:
                return descriptors_from_xtb(out_dir, geom_name="mol.xyz")
            except Exception:
                return []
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

    @staticmethod
    def _geometric_rows(conformers: list) -> list:
        """Auto geometric descriptors (morféus SASA / %V_bur / pyramidalization)
        from the representative (first) conformer geometry, as descriptor rows."""
        if not conformers:
            return []
        try:
            from ..featurize.geometry import (
                geometric_descriptors,
                xyz_to_symbols_coords,
            )
            sym, coords = xyz_to_symbols_coords(conformers[0]["xyz"])
            if len(sym) < 2:
                return []
            return [{**d.to_row(), "units": d.units} for d in geometric_descriptors(sym, coords)]
        except Exception:
            return []

    def measure_geometry(self, calc_id: str, measurements: list, conformer: int = 0) -> list:
        """Evaluate user-specified geometric measurements on a conformer geometry."""
        from ..featurize.geometry import measure, xyz_to_symbols_coords

        confs = self.get_conformers(calc_id)          # raises KeyError for unknown calc
        if not confs:
            raise ValueError("calculation has no geometry")
        conf = confs[max(0, min(conformer, len(confs) - 1))]
        sym, coords = xyz_to_symbols_coords(conf["xyz"])
        out = []
        for m in measurements:
            out.append(measure(sym, coords, m["kind"], m.get("atoms", []), radius=m.get("radius")))
        return out

    def get_conformers(self, calc_id: str) -> list:
        if self._jobs.get(calc_id) is None:
            raise KeyError(calc_id)
        return self._conformers_for(calc_id)

    #: Hartree -> kcal/mol, for conformer relative energies
    _HARTREE_KCAL = 627.5094740631

    def conformers_with_populations(self, calc_id: str) -> list:
        """Conformers annotated with relative energy (kcal/mol vs the lowest) and
        Boltzmann population, so the carousel can show which conformer dominates.
        Populations are only meaningful with >=2 conformers that all have an
        energy; otherwise the fields are None (single-conformer / legacy)."""
        from ..featurize.aggregate import boltzmann_weights
        confs = self.get_conformers(calc_id)
        energies = [c.get("energy_h") for c in confs]
        have_all = len(confs) > 1 and all(e is not None for e in energies)
        weights = boltzmann_weights(energies) if have_all else None
        # A lone conformer with an energy IS the whole ensemble: its population is
        # 1.0, not unknown. Leaving it blank made a perfectly good single-conformer
        # run look like the empty conformer tables of a job that never ran.
        if weights is None and len(confs) == 1 and energies[0] is not None:
            weights = [1.0]
        emin = min((e for e in energies if e is not None), default=None)
        out = []
        for i, c in enumerate(confs):
            e = c.get("energy_h")
            out.append({
                "index": i, "energy_h": e, "xyz": c["xyz"],
                "rel_energy_kcal": (round((e - emin) * self._HARTREE_KCAL, 2)
                                    if (e is not None and emin is not None) else None),
                "boltzmann_weight": (round(weights[i], 4) if weights else None),
            })
        return out

    def get_descriptors(self, calc_id: str) -> list:
        if self._jobs.get(calc_id) is None:
            raise KeyError(calc_id)
        return self._descriptors_for(calc_id)

    def calc_depiction(self, calc_id: str) -> dict | None:
        """2D depiction of the calc's GEOMETRY (not its SMILES) with per-atom draw
        coordinates. Rendering from the geometry keeps the atom order identical to
        the descriptor rows' ``atom_index``, so the UI can overlay clickable atoms
        that line up with the atomic-descriptor table. Returns None (UI degrades to
        a plain table) if there's no geometry or bonds can't be perceived."""
        confs = self.get_conformers(calc_id)          # raises KeyError for unknown calc
        if not confs or not confs[0].get("xyz"):
            return None
        try:
            from rdkit import Chem
            from rdkit.Chem import rdDepictor
            from rdkit.Chem.Draw import rdMolDraw2D
            mol = Chem.MolFromXYZBlock(confs[0]["xyz"])
            if mol is None:
                return None
            try:
                from rdkit.Chem import rdDetermineBonds
                rdDetermineBonds.DetermineBonds(mol, charge=0)   # perceive; does not reorder atoms
            except Exception:
                pass
            # CoordGen, not the default depictor: this draws EVERY explicit H (their
            # indices are clickable descriptor rows), and the default layout piles the
            # hydrogens of neighbouring methyls onto each other (t-Bu, pinacol, ...).
            try:
                from rdkit.Chem import rdCoordGen
                rdCoordGen.AddCoords(mol)
            except Exception:
                rdDepictor.Compute2DCoords(mol)
            w, h = 320, 240
            drawer = rdMolDraw2D.MolDraw2DSVG(w, h)
            drawer.drawOptions().clearBackground = False
            drawer.DrawMolecule(mol)
            drawer.FinishDrawing()
            atoms = []
            for i in range(mol.GetNumAtoms()):
                pt = drawer.GetDrawCoords(i)
                atoms.append({"idx": i, "element": mol.GetAtomWithIdx(i).GetSymbol(),
                              "x": round(pt.x, 1), "y": round(pt.y, 1)})
            return {"svg": drawer.GetDrawingText(), "width": w, "height": h, "atoms": atoms}
        except Exception:
            return None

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

    def retry_calculation(self, calc_id: str, user: str | None = None) -> dict:
        """Re-queue one failed/incomplete calculation: reset to CREATED, clear the
        failure, bump the attempt count, and run it again on the caller's cluster.
        Returns the refreshed status row. Raises ValueError if not retryable."""
        from datetime import datetime

        from ..execute import JobStatus
        rec = self._jobs.get(calc_id)
        if rec is None:
            raise KeyError(calc_id)
        if rec.status not in (JobStatus.FAILED, JobStatus.INSPECT, JobStatus.INCOMPLETE):
            raise ValueError(f"calculation {calc_id} is {rec.status.value}, not a failed job")
        m = rec.spec.metadata
        inchikey, engine = m.get("inchikey"), m.get("engine")
        rec.status = JobStatus.CREATED
        rec.failure_kind = None
        rec.n_submissions = (rec.n_submissions or 0) + 1
        m["created_at"] = datetime.utcnow().isoformat()
        self._energy[calc_id] = None
        ex = self.executor_for(user)
        if ex and engine in self._engines:
            import threading
            threading.Thread(target=self._run_calc, args=(calc_id, inchikey, engine, ex),
                             daemon=True).start()
        else:
            rec.status = JobStatus.SUBMITTED
        return {"retried": calc_id, "status": rec.status.value,
                "n_submissions": rec.n_submissions}

    # --- provenance: a self-contained, citable record per calculation ----------
    def calculation_manifest(self, calc_id: str) -> dict:
        """Everything needed to reproduce and cite one calculation: software
        version, standardized structure, method, conformer settings, run state,
        and a ready-to-paste methods paragraph."""
        from .. import __version__
        rec = self._jobs.get(calc_id)
        if rec is None:
            raise KeyError(calc_id)
        m = rec.spec.metadata
        inchikey = m.get("inchikey", "")
        try:
            mol = self.get_molecule(inchikey)
        except MoleculeNotFound:
            mol = {}
        opts = m.get("options") or {}
        confs = self._conformers_for(calc_id)
        manifest = {
            "software": {"name": "Auto-QChem+", "version": __version__},
            "calculation": {
                "id": calc_id, "external_id": m.get("external_id"),
                "status": rec.status.value,
                "failure_kind": rec.failure_kind.value if rec.failure_kind else None,
                "n_submissions": rec.n_submissions,
                "executor": rec.executor, "remote_job_id": rec.remote_job_id,
                "energy_h": self._energy.get(calc_id),
            },
            "molecule": {
                "inchikey": inchikey, "inchi": mol.get("inchi"),
                "canonical_smiles": mol.get("canonical_smiles"),
                "formula": mol.get("formula"),
                "charge": mol.get("charge"), "multiplicity": mol.get("multiplicity"),
            },
            "method": {
                "engine": m.get("engine"), "workflow": m.get("workflow"),
                "level_of_theory": m.get("level_of_theory"),
                "conformer_source": m.get("conformer_source"),
                "n_conformers_requested": opts.get("n_conformers"),
                "n_conformers_generated": len(confs),
                "mlip_model": m.get("mlip_model") or opts.get("mlip_model"),
                "options": opts,
            },
        }
        manifest["methods_paragraph"] = self._methods_paragraph(manifest)
        return manifest

    def methods_paragraph(self, calc_id: str) -> str:
        return self.calculation_manifest(calc_id)["methods_paragraph"]

    @staticmethod
    def _methods_paragraph(manifest: dict) -> str:
        """A ready-to-paste methods sentence built honestly from the manifest."""
        mol, meth, sw = manifest["molecule"], manifest["method"], manifest["software"]
        name = mol.get("formula") or mol.get("canonical_smiles") or "the molecule"
        smi = mol.get("canonical_smiles") or ""
        eng = (meth.get("engine") or "").lower()
        lot = meth.get("level_of_theory")
        conf_label = {"crest": "CREST (GFN2-xTB)", "rdkit": "RDKit ETKDG",
                      "openbabel": "OpenBabel"}.get(
            (meth.get("conformer_source") or "").lower(),
            meth.get("conformer_source") or "RDKit ETKDG")
        n_gen = meth.get("n_conformers_generated") or 0
        n_req = meth.get("n_conformers_requested")
        parts = [f"Molecular descriptors for {name}"
                 + (f" ({smi})" if smi else "")
                 + f" were generated with {sw['name']} v{sw['version']}."]
        if n_gen > 1:
            parts.append(f"Conformers were generated with {conf_label} ({n_gen} used"
                         + (f" of {n_req} requested" if n_req else "") + ").")
        else:
            parts.append(f"A single conformer was generated with {conf_label}.")
        if eng in ("gaussian", "orca") and lot:
            prog = "ORCA" if eng == "orca" else "Gaussian"
            parts.append(f"Geometries were optimized and properties computed at the "
                         f"{lot} level of theory using {prog}.")
        elif eng == "xtb" and lot:
            parts.append(f"Geometries were optimized with the {lot} semi-empirical "
                         f"tight-binding method (xTB).")
        elif eng == "mlip":
            model = meth.get("mlip_model") or "a machine-learned interatomic potential"
            parts.append(f"Geometries were optimized using the {model} machine-learned "
                         f"interatomic potential (MLIP).")
        elif lot:
            parts.append(f"Calculations were performed at {lot}"
                         + (f" using {eng}" if eng else "") + ".")
        if n_gen > 1:
            parts.append("Descriptors were Boltzmann-averaged over the conformer ensemble.")
        return " ".join(parts)

    def conformers_sdf(self, calc_id: str) -> str:
        """Conformer geometries as a multi-record SDF (one record per conformer,
        energy as a property). Bonds are perceived from the 3D geometry; if
        perception fails (odd charges/radicals) the atoms are written without
        bonds rather than dropping the record."""
        rec = self._jobs.get(calc_id)
        if rec is None:
            raise KeyError(calc_id)
        confs = self._conformers_for(calc_id)
        if not confs:
            return ""
        from rdkit import Chem
        try:
            from rdkit.Chem import rdDetermineBonds
        except Exception:
            rdDetermineBonds = None
        m = rec.spec.metadata
        name = m.get("inchikey", calc_id)
        charge = 0
        try:
            charge = int(self.get_molecule(m.get("inchikey", "")).get("charge") or 0)
        except Exception:
            pass
        records = []
        for i, c in enumerate(confs):
            xyz = c.get("xyz")
            if not xyz:
                continue
            try:
                mol = Chem.MolFromXYZBlock(xyz)
                if mol is None:
                    continue
                if rdDetermineBonds is not None:
                    try:
                        rdDetermineBonds.DetermineBonds(mol, charge=charge)
                    except Exception:
                        pass                     # keep atoms-only on perception failure
                mol.SetProp("_Name", f"{name}_conf{i}")
                block = Chem.MolToMolBlock(mol)
            except Exception:
                continue
            rec_txt = block
            if c.get("energy_h") is not None:
                rec_txt += f">  <energy_h>\n{c['energy_h']:.8f}\n\n"
            rec_txt += f">  <conformer_index>\n{i}\n\n$$$$\n"
            records.append(rec_txt)
        return "".join(records)

    def get_calculation(self, calc_id: str) -> JobRecord:
        record = self._jobs.get(calc_id)
        if record is None:
            raise KeyError(calc_id)
        return record

    def _calc_row(self, cid: str, rec) -> dict:
        """Serialize one calc record for the job queue / detail."""
        m = rec.spec.metadata
        return {
            "id": cid, "inchikey": str(m.get("inchikey", "")),
            "engine": str(m.get("engine", "")), "workflow": str(m.get("workflow", "")),
            "status": rec.status.value,
            "failure_kind": rec.failure_kind.value if rec.failure_kind else None,
            "energy_h": self._energy.get(cid), "remote_job_id": rec.remote_job_id,
            "rmsd_vs_dft": m.get("rmsd_vs_dft"),
            "level_of_theory": m.get("level_of_theory"),
            "conformer_source": m.get("conformer_source"),
            "mlip_model": m.get("mlip_model") or (m.get("options") or {}).get("mlip_model"),
            "progress": m.get("progress"),        # live {stage,pct,label} while running; None otherwise
            # provenance -- "where did this job come from?" (job queue Source column)
            "submitted_by": m.get("submitted_by"),
            "campaign_id": m.get("campaign_id"),
            "campaign": (self._campaigns.get(m.get("campaign_id"), {}) or {}).get("name"),
            "tags": list((self._molecules.get(m.get("inchikey"), {}) or {}).get("tags") or []),
            "outputs_bytes": m.get("outputs_bytes") if m.get("outputs_blob") else None,
        }

    # --- who may see a calculation -----------------------------------------------
    # The job queue is private: you see your own jobs, an admin sees everyone's.
    # The shared corpus is the Dataset page -- a COMPLETED run on a molecule you can
    # see is data, and its results stay readable by anyone. Everything else (someone
    # else's running, queued or failed job) does not exist as far as you can tell.

    #: fields that identify who ran a job and on which cluster -- stripped from a
    #: row the viewer can read only as corpus data
    _PRIVATE_CALC_FIELDS = ("submitted_by", "remote_job_id", "campaign_id", "campaign", "progress")

    @property
    def anonymous_compute(self) -> bool:
        """Can an anonymous caller run a job here? True on a box with shared compute
        and on the record-only dev instance (no engines); False on a per-user-compute
        deployment. Mirrors app._require_compute."""
        return self.executor is not None or not self.engines

    def viewer_for(self, user: str | None) -> str | None:
        """The visibility principal for a user: '*' (sees everything) for an admin."""
        return "*" if self.is_admin(user) else user

    def calc_owner(self, rec) -> str | None:
        """Who a job belongs to: whoever submitted it, or the owner of its campaign."""
        m = rec.spec.metadata
        if m.get("submitted_by"):
            return m["submitted_by"]
        camp = self._campaigns.get(m.get("campaign_id")) if m.get("campaign_id") else None
        return (camp or {}).get("owner")

    def owns_calc(self, rec, user: str | None) -> bool:
        """The job is the user's own, or the user is an admin. A job nobody owns (an
        anonymous run, or an imported one) belongs to everyone only on a deployment
        with shared compute -- an open single-lab box, where anonymous users submit.
        Where compute is per-user (production), it is an admin's alone."""
        if self.is_admin(user):
            return True
        owner = self.calc_owner(rec)
        if owner is None:
            return self.anonymous_compute
        return owner == user

    def calc_visible(self, calc_id: str, user: str | None) -> bool:
        rec = self._jobs.get(calc_id)
        if rec is None:
            return False
        if self.owns_calc(rec, user):
            return True
        if getattr(rec.status, "value", rec.status) not in self.SUCCESS_STATUSES:
            return False
        m = self._molecules.get(rec.spec.metadata.get("inchikey"))
        return m is not None and self._visible(m, user)

    def require_calc_visible(self, calc_id: str, user: str | None) -> None:
        """KeyError (-> 404) unless the user may see this calculation."""
        if not self.calc_visible(calc_id, user):
            raise KeyError(calc_id)

    def _viewer_row(self, cid: str, rec, user: str | None) -> dict:
        row = self._calc_row(cid, rec)
        row["can_delete"] = self.can_delete_calculation(cid, user)
        if not self.owns_calc(rec, user):
            for k in self._PRIVATE_CALC_FIELDS:
                row[k] = None
        return row

    def list_calculations(self, limit: int | None = None,
                          inchikey: str | None = None,
                          user: str | None = None) -> list[dict]:
        """Calculations, most recent first. Bounded by ``limit`` (the corpus holds
        tens of thousands of legacy calcs, so the job queue must never fetch them
        all -- see calculations_summary for totals).

        Without ``inchikey`` this is the JOB QUEUE: only the user's own jobs (all
        jobs for an admin; none for an anonymous visitor). With ``inchikey`` it is one
        molecule's runs for the detail view: its completed results if the molecule is
        visible, plus any of the user's own runs on it."""
        if inchikey:
            pairs = [(c, self._jobs.get(c)) for c in self._calc_ids_for(inchikey)]
            pairs = [(c, r) for c, r in pairs if r is not None and self.calc_visible(c, user)]
            return [self._viewer_row(c, r, user) for c, r in reversed(pairs)]
        pairs = list(self._jobs.all().items())
        if not self.is_admin(user):
            pairs = [(c, r) for c, r in pairs if self.owns_calc(r, user)]
        if limit:
            pairs = pairs[-limit:]                     # only the most-recent `limit`
        return [{**self._calc_row(c, r), "can_delete": self.can_delete_calculation(c, user)}
                for c, r in reversed(pairs)]

    def calculation_row(self, calc_id: str, user: str | None = None) -> dict:
        """One calc's serialized row (for opening a detail without the full list).
        KeyError if there is no such calc OR the user may not see it."""
        rec = self._jobs.get(calc_id)
        if rec is None or not self.calc_visible(calc_id, user):
            raise KeyError(calc_id)
        return self._viewer_row(calc_id, rec, user)

    def calculations_summary(self, user: str | None = None, scope: str = "mine") -> dict:
        """Cheap totals, counted without serializing every row.

        scope='mine' (the job queue): the user's own jobs, everyone's for an admin.
        scope='corpus' (the dashboard): completed runs on public molecules -- the
        size of the shared dataset, which reveals nothing about anyone's queue."""
        from collections import Counter
        counts: Counter = Counter()
        if scope == "corpus":
            for rec in self._jobs.all().values():
                st = rec.status.value
                if st in self.SUCCESS_STATUSES and self._visible(
                        self._molecules.get(rec.spec.metadata.get("inchikey"), {}), None):
                    counts[st] += 1
        else:
            admin = self.is_admin(user)
            for rec in self._jobs.all().values():
                if admin or self.owns_calc(rec, user):
                    counts[rec.status.value] += 1
        total = sum(counts.values())
        done = counts.get("done", 0) + counts.get("uploaded", 0)
        return {"total": total, "done": done, "counts": dict(counts)}

    def render_smiles_svg(self, smiles: str, highlights: dict | None = None) -> str:
        """2D depiction of an arbitrary (possibly not-yet-saved) SMILES -- powers
        the live structure preview as the user types, and the structural
        difference map (``highlights`` = {atom_index: (r,g,b) 0-1}). Returns a
        neutral placeholder for empty/invalid input rather than erroring."""
        if not (smiles or "").strip():
            return self._SVG_PLACEHOLDER
        return self._render_svg(smiles.strip(), highlights=highlights)

    def molecule_svg(self, inchikey: str) -> str:
        """2D depiction of a molecule as an SVG string (RDKit, no external deps).

        Render-once cached: an SVG is deterministic for an inchikey (its identity),
        so at 58k+ molecules we never re-render the same structure. Paired with the
        immutable HTTP cache header on the route, the browser stops re-fetching too
        (see docs/modernization/scaling.md)."""
        cached = self._svg_cache.get(inchikey)
        if cached is not None:
            return cached
        mol_row = self.get_molecule(inchikey)             # raises MoleculeNotFound
        svg = self._render_svg(mol_row["canonical_smiles"])
        if len(self._svg_cache) > 16384:                  # simple bound; drop and refill
            self._svg_cache.clear()
        self._svg_cache[inchikey] = svg
        return svg

    _SVG_PLACEHOLDER = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="320" height="240" '
        'viewBox="0 0 320 240"><rect width="320" height="240" fill="none"/>'
        '<text x="160" y="120" text-anchor="middle" dominant-baseline="middle" '
        'font-family="sans-serif" font-size="13" fill="#94a3b8">structure unavailable</text></svg>')

    def _render_svg(self, smiles: str, highlights: dict | None = None) -> str:
        """RDKit 2D depiction, or a neutral placeholder if drawing is unavailable.
        rdMolDraw2D links libXrender/libXext at import -- if the host lacks them
        (or the SMILES won't parse) we degrade to a placeholder instead of 500ing
        the whole thumbnail grid. ``highlights`` = {atom_index: (r,g,b) 0-1}
        colours the given atoms (the structural difference map)."""
        try:
            from rdkit import Chem
            from rdkit.Chem.Draw import rdMolDraw2D

            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return self._SVG_PLACEHOLDER
            drawer = rdMolDraw2D.MolDraw2DSVG(320, 240)
            drawer.drawOptions().clearBackground = False
            if highlights:
                colors = {i: c for i, c in highlights.items() if 0 <= i < mol.GetNumAtoms()}
                drawer.DrawMolecule(mol, highlightAtoms=list(colors),
                                    highlightAtomColors=colors)
            else:
                drawer.DrawMolecule(mol)
            drawer.FinishDrawing()
            return drawer.GetDrawingText()
        except Exception:
            return self._SVG_PLACEHOLDER

    def calculation_id(self, record: JobRecord) -> str:
        for k, v in self._jobs.all().items():
            if v is record:
                return k
        raise KeyError("record not in store")

    # --- descriptor-matrix export (preset x conformer aggregation) ---
    def _export_chunk(self, group: list, aggregation: str, preset: str,
                      per_mol: list, cols: set, method: tuple = (None, None),
                      skipped: list | None = None) -> None:
        """Feature rows for one already-prefetched chunk (see export_descriptor_matrix)."""
        from ..featurize.descriptors import Descriptor
        from ..model.features import molecule_features

        skipped = [] if skipped is None else skipped
        for m in group:
            ik = m["inchikey"]
            feat_dicts, energies = [], []
            cids = self.feature_calc_ids(ik, *method)
            if not cids:
                # no completed run at this method: keep the row (the file matches the
                # selection) but with no numbers, and say why in `status`. A failed
                # run's geometry-only rows used to be exported as if they were results.
                recs = [self._jobs.get(c) for c in self._calc_ids_for_method(ik, *method)]
                failed = any(r is not None and not self._is_success(r) for r in recs)
                skipped.append(ik)
                per_mol.append((ik, {}, (None, None), "failed" if failed else "no result"))
                continue
            rec = self._jobs.get(cids[0]) if cids else None
            used = self._method_key(rec) if rec is not None else (None, None)
            for cid in cids:
                rows = self._descriptors_for(cid)
                descs = [Descriptor(r["name"], r["scope"], r["value"],
                                    atom_index=r.get("atom_index"), atom_label=r.get("atom_label"))
                         for r in rows if r.get("value") is not None]
                if descs:
                    feat_dicts.append(molecule_features(descs))
                    energies.append(self._energy.get(cid))
            feats = self._apply_preset(self._aggregate_features(feat_dicts, energies, aggregation),
                                       preset)
            per_mol.append((ik, feats, used, "ok"))
            cols |= set(feats)

    def export_descriptor_matrix(self, molecules: list, preset: str = "min_max",
                                 aggregation: str = "boltzmann", include_substructure: bool = False,
                                 level_of_theory: str | None = None,
                                 conformer_source: str | None = None,
                                 stats: dict | None = None):
        """Assemble a molecules x descriptors matrix for the queried set.

        Every molecule gets a row. One with no completed run (at the method, when
        one is given) has no descriptor values and ``status`` failed / no result;
        pass ``stats`` (a dict) to receive ``{"n_rows", "skipped"}``.

        Reuses model.features.molecule_features (global cols + atomic min/max/mean)
        and featurize.aggregate for Boltzmann weighting. Returns (columns, rows).
        Aggregation combines a molecule's multiple descriptor-bearing calcs; with a
        single calc it's a passthrough (per-conformer DFT descriptors would make it
        a true conformer average).
        """
        cols: set = set()
        per_mol: list = []
        skipped: list = []
        # Warm the descriptor cache a chunk at a time -- one batch of queries per chunk
        # instead of a store round-trip per molecule. Prefetch and consume the SAME
        # chunk before moving on, so a large export cannot evict its own warmed rows.
        chunk = max(1, min(self._corpus_cache_cap // 2, 500))
        ordered = list(molecules)
        for i in range(0, len(ordered), chunk):
            group = ordered[i:i + chunk]
            method = (level_of_theory, conformer_source)
            self.prefetch_descriptors([c for m in group
                                       for c in self.feature_calc_ids(m["inchikey"], *method)])
            self._export_chunk(group, aggregation, preset, per_mol, cols, method, skipped)
        if stats is not None:
            stats.update({"n_rows": len(per_mol), "skipped": skipped})

        columns = sorted(cols)
        # SMILES next to the InChIKey: the key identifies a molecule, the SMILES is
        # what a chemist reads and what downstream cheminformatics tools ingest.
        smiles_of = {m["inchikey"]: m.get("canonical_smiles") for m in molecules}
        # every row says which method its numbers came from -- a mixed selection is
        # visible in the file itself, not only in the app's consistency panel
        rows = [{"molecule": ik, "smiles": smiles_of.get(ik) or "", "status": status,
                 "level_of_theory": lot or "", "conformer_source": conf or "",
                 **{c: feats.get(c) for c in columns}}
                for ik, feats, (lot, conf), status in per_mol]
        if include_substructure:
            sub, _ = self.substructure_feature_columns(molecules)
            if sub:
                subcols = sorted({c for d in sub.values() for c in d})
                for r in rows:
                    per = sub.get(r["molecule"], {})
                    for c in subcols:
                        r[c] = per.get(c)
                columns = columns + subcols
        return columns, rows

    # --- batch structure export -------------------------------------------------
    def _geometries_for(self, calc_ids: list[str]) -> dict[str, list]:
        """Conformer geometries for many calcs: resident ones from memory, the rest in
        batched store queries (lazy corpus) -- NOT through the LRU, so a large export
        can't evict the working set."""
        out, missing = {}, []
        for cid in calc_ids:
            if cid in self._conformers:
                out[cid] = self._conformers[cid]
            else:
                missing.append(cid)
        if missing and self.store is not None and hasattr(self.store, "calc_geometries_batch"):
            try:
                out.update(self.store.calc_geometries_batch(missing))
            except Exception:
                for cid in missing:                    # fall back to per-calc loads
                    out[cid] = self._conformers_for(cid)
        return out

    @staticmethod
    def _xyz_frame(xyz: str, comment: str) -> str | None:
        """One XYZ frame with our provenance on its comment line."""
        lines = (xyz or "").strip("\n").splitlines()
        if len(lines) < 2:
            return None
        try:
            n = int(lines[0].split()[0])
        except (ValueError, IndexError):
            return None
        atoms = lines[2:2 + n]
        if len(atoms) != n:
            return None
        return "\n".join([str(n), comment, *atoms]) + "\n"

    def _export_calcs(self, molecules: list, level_of_theory: str | None = None,
                      conformer_source: str | None = None) -> dict[str, str]:
        """inchikey -> the one run a file export uses for it: the newest completed run
        at one method -- the same run as the molecule's descriptor-CSV row."""
        chosen = {}
        for m in molecules:
            cids = self.feature_calc_ids(m["inchikey"], level_of_theory, conformer_source)
            if not cids:
                # a completed run whose descriptors never landed still has files
                cids = [c for c in self._calc_ids_for_method(m["inchikey"], level_of_theory,
                                                             conformer_source)
                        if self._jobs.get(c) is not None and self._is_success(self._jobs.get(c))]
            if cids:
                chosen[m["inchikey"]] = cids[-1]       # newest (ids are in run order)
        return chosen

    def outputs_plan(self, molecules: list, level_of_theory: str | None = None,
                     conformer_source: str | None = None) -> list[dict]:
        """Per selected molecule: the run a batch outputs export would use, and
        whether (and how big) its outputs are stored."""
        chosen = self._export_calcs(molecules, level_of_theory, conformer_source)
        plan = []
        for m in molecules:
            cid = chosen.get(m["inchikey"])
            md = self._jobs.get(cid).spec.metadata if cid and self._jobs.get(cid) else {}
            plan.append({"molecule": m["inchikey"], "smiles": m.get("canonical_smiles") or "",
                         "calc_id": cid or "", "level_of_theory": md.get("level_of_theory") or "",
                         "outputs_bytes": md.get("outputs_bytes") if md.get("outputs_blob") else None})
        return plan

    def export_outputs(self, plan: list[dict], selection: str = "") -> tuple:
        """A zip of the planned runs' archived outputs -- outputs/<InChIKey>/<calc>.tar.gz
        (stored, not recompressed) plus manifest.csv and a README. Returns (spooled
        file at 0, stats)."""
        import csv
        import io
        import tempfile
        import zipfile
        from datetime import datetime, timezone

        from .. import __version__
        buf = tempfile.SpooledTemporaryFile(max_size=64 * 1024 * 1024)
        manifest = io.StringIO()
        mw = csv.writer(manifest)
        mw.writerow(["molecule", "smiles", "calc_id", "level_of_theory", "status", "bytes", "file"])
        n = 0
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
            for row in plan:
                data = self.calc_outputs(row["calc_id"]) if row["calc_id"] else None
                if not data:
                    why = ("no completed run" if not row["calc_id"]
                           else "not stored (run predates output archiving)")
                    mw.writerow([row["molecule"], row["smiles"], row["calc_id"],
                                 row["level_of_theory"], why, "", ""])
                    continue
                name = f"outputs/{row['molecule']}/{row['calc_id']}.tar.gz"
                zf.writestr(name, data)
                n += 1
                mw.writerow([row["molecule"], row["smiles"], row["calc_id"],
                             row["level_of_theory"], "ok", len(data), name])
            zf.writestr("manifest.csv", manifest.getvalue())
            zf.writestr("README.txt", (
                "Auto-QChem+ engine outputs\n"
                f"version {__version__}, exported {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n"
                f"selection: {selection or '(whole corpus)'}\n\n"
                "outputs/<InChIKey>/<calc id>.tar.gz  one archive per run: every conformer's engine\n"
                "  log / output, input file and final geometry. Binary checkpoints and wavefunction\n"
                "  files are not kept. Cluster usernames, hosts and scratch paths are replaced by\n"
                "  <user>, <cluster> and <scratch>.\n"
                "manifest.csv  every molecule in the selection, and why a molecule has no archive.\n\n"
                "Each molecule's archive is the run behind its descriptor-CSV row and its XYZ file.\n"))
        buf.seek(0)
        return buf, {"n_files": n}

    def export_structures(self, molecules: list, level_of_theory: str | None = None,
                          conformer_source: str | None = None,
                          conformers: str = "all", selection: str = "") -> tuple:
        """A zip of the selection's 3D structures: ``structures/<inchikey>.xyz`` (every
        conformer as a frame, or the lowest-energy one), ``manifest.csv`` and a
        README. Per molecule it uses the same run the descriptor export does -- one
        method, the newest completed run -- so structures and descriptors line up.
        Molecules with no completed run are listed in the manifest, without a file.
        Returns (spooled file positioned at 0, stats)."""
        import csv
        import io
        import tempfile
        import zipfile
        from datetime import datetime, timezone

        from .. import __version__
        lowest = conformers == "lowest"
        chosen = self._export_calcs(molecules, level_of_theory, conformer_source)
        geoms: dict = {}
        ids = list(chosen.values())
        for i in range(0, len(ids), 500):             # bound each batch
            geoms.update(self._geometries_for(ids[i:i + 500]))

        buf = tempfile.SpooledTemporaryFile(max_size=64 * 1024 * 1024)
        manifest = io.StringIO()
        mw = csv.writer(manifest)
        mw.writerow(["molecule", "smiles", "status", "calc_id", "level_of_theory",
                     "conformer_source", "n_conformers", "lowest_energy_h", "file"])
        n_files = n_frames = 0
        without = []
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for m in molecules:
                ik, smi = m["inchikey"], m.get("canonical_smiles") or ""
                cid = chosen.get(ik)
                rec = self._jobs.get(cid) if cid else None
                confs = [c for c in (geoms.get(cid) or []) if c.get("xyz")] if cid else []
                if not confs:
                    recs = [self._jobs.get(c) for c in self._calc_ids_for_method(
                        ik, level_of_theory, conformer_source)]
                    status = ("failed" if any(r is not None and not self._is_success(r) for r in recs)
                              else "no result" if not cid else "no geometry")
                    without.append(ik)
                    mw.writerow([ik, smi, status, cid or "", "", "", 0, "", ""])
                    continue
                energies = [c.get("energy_h") for c in confs]
                known = [e for e in energies if e is not None]
                if lowest and known:
                    confs = [confs[energies.index(min(known))]]
                elif lowest:
                    confs = confs[:1]
                lot, conf_src = self._method_key(rec) if rec is not None else (None, None)
                frames = []
                for i, c in enumerate(confs):
                    e = c.get("energy_h")
                    comment = (f"{ik} {cid} conf={c.get('conf_index', i)}"
                               + (f" E={e:.8f} Eh" if e is not None else "")
                               + (f" | {lot}" if lot else ""))
                    fr = self._xyz_frame(c["xyz"], comment)
                    if fr:
                        frames.append(fr)
                if not frames:
                    without.append(ik)
                    mw.writerow([ik, smi, "no geometry", cid, lot or "", conf_src or "", 0, "", ""])
                    continue
                name = f"structures/{ik}.xyz"
                zf.writestr(name, "".join(frames))
                n_files += 1
                n_frames += len(frames)
                mw.writerow([ik, smi, "ok", cid, lot or "", conf_src or "", len(frames),
                             f"{min(known):.8f}" if known else "", name])
            zf.writestr("manifest.csv", manifest.getvalue())
            zf.writestr("README.txt", (
                "Auto-QChem+ structure export\n"
                f"version {__version__}, exported {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n"
                f"selection: {selection or '(whole corpus)'}\n\n"
                f"{n_files} molecules, {n_frames} conformer geometries "
                f"({'lowest-energy conformer only' if lowest else 'all conformers'}).\n\n"
                "structures/<InChIKey>.xyz  one multi-frame XYZ per molecule, in Angstrom. Each\n"
                "  frame's comment line: <InChIKey> <calc id> conf=<i> E=<energy> Eh | <level of theory>\n"
                "manifest.csv  every molecule in the selection, the run its structures came from,\n"
                "  and why a molecule has no file (status failed / no result / no geometry).\n\n"
                "Each molecule's structures come from one run at one level of theory -- the same\n"
                "run as that molecule's row in the descriptor CSV export.\n"))
        buf.seek(0)
        return buf, {"n_files": n_files, "n_frames": n_frames, "without": without}

    #: cap on core internal coordinates, so a large core cannot explode the matrix
    CORE_GEOM_CAP = int(os.environ.get("AQP_CORE_GEOM_CAP", "60"))

    @staticmethod
    def _core_internal_coordinates(query) -> list[tuple]:
        """The core's own bond distances, angles and dihedrals, as index tuples.

        Derived from the CORE's bond graph, not from any one molecule, so the same
        internal coordinates are defined for every molecule that matches -- which is
        what makes the resulting columns comparable across a dataset.
        """
        nbrs = {a.GetIdx(): [n.GetIdx() for n in a.GetNeighbors()]
                for a in query.GetAtoms()}
        coords: list[tuple] = []
        bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in query.GetBonds()]
        for i, j in bonds:
            coords.append(("distance", (i, j)))
        for j, ns in nbrs.items():                      # angles i-j-k about each atom
            for a in range(len(ns)):
                for b in range(a + 1, len(ns)):
                    coords.append(("angle", (ns[a], j, ns[b])))
        for j, k in bonds:                              # dihedrals i-j-k-l about each bond
            for i in nbrs[j]:
                if i == k:
                    continue
                for l in nbrs[k]:
                    if l in (j, i):
                        continue
                    coords.append(("dihedral", (i, j, k, l)))
        return coords

    def _core_geometry_values(self, query, match, symbols, xyz_coords) -> dict:
        """Values of the core's internal coordinates for one molecule's geometry."""
        from ..featurize.geometry import bond_angle, bond_distance, dihedral

        fn = {"distance": bond_distance, "angle": bond_angle, "dihedral": dihedral}
        units = {"distance": "A", "angle": "deg", "dihedral": "deg"}
        out = {}
        n = len(xyz_coords)
        for kind, idxs in self._core_internal_coordinates(query)[:self.CORE_GEOM_CAP]:
            real = [match[i] for i in idxs]
            if any(r >= n for r in real):
                continue
            try:
                val = fn[kind](xyz_coords, *real)
            except Exception:
                continue
            if val is None:
                continue
            name = "core" + "_".join(str(i) for i in idxs) + "_" + kind
            out[name] = (round(float(val), 4), units[kind])
        return out

    @staticmethod
    def _linear_stats(values) -> tuple:
        import numpy as np
        return round(float(np.mean(values)), 4), round(float(np.std(values)), 4)

    @staticmethod
    def _angular_stats(values_deg) -> tuple:
        """Circular mean and standard deviation, in degrees.

        Dihedrals wrap at +/-180, so the arithmetic mean is wrong: +179 and -179 are
        2 degrees apart but average to 0 with a std of 179. Averaging unit vectors
        instead gives the right centre and a spread that reflects the real scatter.
        """
        import numpy as np

        rad = np.radians(np.asarray(values_deg, dtype=float))
        c, s = float(np.mean(np.cos(rad))), float(np.mean(np.sin(rad)))
        mean = float(np.degrees(np.arctan2(s, c)))
        r = min(1.0, (c * c + s * s) ** 0.5)
        std = float(np.degrees((-2.0 * np.log(r)) ** 0.5)) if r > 1e-12 else 180.0
        return round(mean, 4), round(min(std, 180.0), 4)

    def _core_geometry_for(self, cid: str | None):
        """(symbols, coords) of a calc's first conformer, or None."""
        from ..featurize.geometry import xyz_to_symbols_coords

        confs = self._conformers_for(cid)
        if not confs or not confs[0].get("xyz"):
            return None
        try:
            return xyz_to_symbols_coords(confs[0]["xyz"])
        except Exception:
            return None

    def substructure_feature_columns(self, molecules: list):
        """Per-molecule MCS-core atomic features aligned to shared core positions:
        returns ({inchikey: {col: value}}, smarts). Column names are
        ``core{pos}_{element}_{descriptor}`` so the same core atom lines up across
        molecules (roadmap: fold common-substructure features into the pool)."""
        from rdkit import Chem

        from ..analytics.substructure import find_mcs

        pairs = [(m, self._molecules[m["inchikey"]]["canonical_smiles"])
                 for m in molecules if m["inchikey"] in self._molecules]
        if len(pairs) < 2:
            return {}, None
        smarts = find_mcs([s for _, s in pairs])
        if not smarts:
            return {}, None
        query = Chem.MolFromSmarts(smarts)
        out: dict = {}
        for m, smi in pairs:
            rdmol = Chem.MolFromSmiles(smi)
            if rdmol is None:
                continue
            match = rdmol.GetSubstructMatch(query)
            if not match:
                continue
            by_atom: dict = {}
            for r in self._descriptors_for(m.get("calc_id")):
                if r["scope"] == "atomic" and r.get("atom_index") is not None and r.get("value") is not None:
                    by_atom.setdefault(r["atom_index"], {})[r["name"]] = r["value"]
            cols = {}
            for pos, ai in enumerate(match):
                el = rdmol.GetAtomWithIdx(ai).GetSymbol()
                for name, val in by_atom.get(ai, {}).items():
                    cols[f"core{pos}_{el}_{name}"] = val
            # the core's own geometry: bond distances, angles and dihedrals, defined
            # by the CORE graph so the columns line up across molecules
            geom = self._core_geometry_for(m.get("calc_id"))
            if geom is not None:
                for name, (val, _units) in self._core_geometry_values(
                        query, match, geom[0], geom[1]).items():
                    cols[name] = val
            if cols:
                out[m["inchikey"]] = cols
        return out, smarts

    @staticmethod
    def _aggregate_features(feat_dicts: list, energies: list, aggregation: str) -> dict:
        import numpy as np

        from ..featurize.aggregate import boltzmann_average, boltzmann_weights

        if not feat_dicts:
            return {}
        keys: set = set().union(*(set(f) for f in feat_dicts))
        if aggregation == "lowest":
            # take every value from the lowest-energy calculation rather than
            # combining across calculations
            known = [i for i, e in enumerate(energies) if e is not None]
            idx = min(known, key=lambda i: energies[i]) if known else 0
            return dict(feat_dicts[min(idx, len(feat_dicts) - 1)])
        weights = None
        if aggregation == "boltzmann" and len(feat_dicts) > 1 and all(e is not None for e in energies):
            weights = boltzmann_weights(energies)
        out = {}
        for k in keys:
            vals = [f[k] for f in feat_dicts if k in f]
            if not vals:
                continue
            if len(vals) == 1:
                out[k] = vals[0]
            elif weights and len(weights) == len(vals):
                out[k] = boltzmann_average(vals, weights)
            elif aggregation == "min":
                out[k] = min(vals)
            elif aggregation == "max":
                out[k] = max(vals)
            elif aggregation == "std":
                out[k] = float(np.std(vals))
            else:  # mean (and boltzmann fallback when energies missing)
                out[k] = float(np.mean(vals))
        return out

    @staticmethod
    def _apply_preset(feats: dict, preset: str) -> dict:
        if preset == "global":
            return {k: v for k, v in feats.items() if not k.endswith(("_min", "_max", "_mean"))}
        if preset == "min_max":
            return {k: v for k, v in feats.items() if not k.endswith("_mean")}
        return dict(feats)   # 'all'

    def dataset_methods(self, molecules: list, level_of_theory: str | None = None,
                        conformer_source: str | None = None) -> dict:
        """Distinct (level_of_theory, conformer_source) combinations across the
        selection's calculations -- powers the dataset-completeness indicator.
        A dataset is only sound for cross-molecule feature analysis when every
        molecule was computed at the SAME level of theory + conformer protocol."""
        from collections import Counter
        n_total = len(molecules)
        molecules, cap = self._cap_selection(molecules, 4000)   # bound the scan
        # Count MOLECULES per method, the unit the browser shows when a combo is
        # clicked. This counted calculations, so "1" could open as 2 molecules.
        combos: Counter = Counter()
        calcs_per: Counter = Counter()
        n_calcs = 0
        ok_per: Counter = Counter()          # molecules with a COMPLETED run per method
        n_no_result = 0
        for m in molecules:
            seen, ok = set(), set()
            for cid in self._calc_ids_for_method(m["inchikey"], level_of_theory, conformer_source):
                rec = self._jobs.get(cid)
                if rec is None:
                    continue
                key = self._method_key(rec)
                calcs_per[key] += 1
                n_calcs += 1
                if key not in seen:
                    seen.add(key)
                    combos[key] += 1
                if self._is_success(rec) and key not in ok:
                    ok.add(key)
                    ok_per[key] += 1
            if not ok:
                n_no_result += 1
        # null fields go out as the filter marker, so a click filters to exactly them
        items = [{"level_of_theory": lot, "conformer_source": conf, "n": n,
                  "n_molecules": n, "n_calcs": calcs_per[(lot, conf)],
                  "n_no_result": n - ok_per[(lot, conf)],
                  "filter": {"level_of_theory": lot or METHOD_NONE,
                             "conformer_source": conf or METHOD_NONE}}
                 for (lot, conf), n in sorted(combos.items(), key=lambda kv: -kv[1])]
        lots = sorted({lot for lot, _ in combos if lot})
        confs = sorted({conf for _, conf in combos if conf})
        return {"n_molecules": len(molecules), "n_total": n_total, "sampled": cap is not None,
                "n_calcs": n_calcs, "combos": items,
                # left out of the export: no completed run in the selection
                "n_no_result": n_no_result,
                "levels_of_theory": lots, "conformer_sources": confs,
                "recorded": bool(lots or confs),
                "complete": bool(lots) and len(lots) == 1 and len(confs) <= 1}

    def substructure_features(self, molecules: list, smarts: str | None = None,
                              level_of_theory: str | None = None,
                              conformer_source: str | None = None) -> dict:
        """Common-substructure atomic features (roadmap: MCS core + Get_Properties).

        Finds the dataset's maximum common substructure (or uses an explicit
        ``smarts``), matches it onto every molecule, and aggregates each molecule's
        atomic descriptors at the matched core atoms -> mean/std per core position."""
        from collections import defaultdict

        import numpy as np
        from rdkit import Chem

        from ..analytics.substructure import find_mcs

        # Bound to a small representative sample: the loop does one on-demand
        # descriptor fetch per molecule (a DB round-trip each on the lazy corpus),
        # which dominates the latency -- the MCS + per-position stats are stable
        # well under ~150 molecules.
        molecules, sampled = self._cap_selection(molecules, self._mcs_cap)
        pairs = [(m, self._molecules[m["inchikey"]]["canonical_smiles"])
                 for m in molecules if m["inchikey"] in self._molecules]
        if len(pairs) < 2:
            return {"note": "need >= 2 molecules to find a common substructure"}

        # Cache by the (stable) sampled selection + any explicit SMARTS, so a
        # repeat click returns instantly instead of re-fetching every molecule.
        ckey = repr((tuple(sorted(m["inchikey"] for m, _ in pairs)), smarts or "",
                     level_of_theory or "", conformer_source or ""))
        cached = self._mcs_cache.get(ckey)
        if cached is not None:
            return {**cached, "cached": True}

        if smarts:
            query = Chem.MolFromSmarts(smarts)
            if query is None:
                raise ValueError(f"invalid SMARTS: {smarts}")
            source = "user"
        else:
            smarts = find_mcs([s for _, s in pairs], timeout=5)
            if not smarts:
                return {"note": "no common substructure found across these molecules"}
            query = Chem.MolFromSmarts(smarts)
            source = "mcs"

        n_pos = query.GetNumAtoms()
        per_pos = [defaultdict(list) for _ in range(n_pos)]   # position -> name -> [values]
        elem_ct = [defaultdict(int) for _ in range(n_pos)]
        geom_acc: dict = defaultdict(list)     # core internal coordinate -> values
        geom_units: dict = {}
        matched = 0
        for m, smi in pairs:
            rdmol = Chem.MolFromSmiles(smi)
            if rdmol is None:
                continue
            match = rdmol.GetSubstructMatch(query)
            if not match:
                continue
            matched += 1
            by_atom: dict = defaultdict(dict)
            cid = self.representative_calc(m["inchikey"], level_of_theory, conformer_source)
            for r in self._descriptors_for(cid):
                if r["scope"] == "atomic" and r.get("atom_index") is not None and r.get("value") is not None:
                    by_atom[r["atom_index"]][r["name"]] = r["value"]
            for pos, atom_idx in enumerate(match):
                elem_ct[pos][rdmol.GetAtomWithIdx(atom_idx).GetSymbol()] += 1
                for name, val in by_atom.get(atom_idx, {}).items():
                    per_pos[pos][name].append(val)
            geom = self._core_geometry_for(cid)
            if geom is not None:
                for name, (val, units) in self._core_geometry_values(
                        query, match, geom[0], geom[1]).items():
                    geom_acc[name].append(val)
                    geom_units[name] = units

        positions = []
        for pos in range(n_pos):
            element = max(elem_ct[pos], key=elem_ct[pos].get) if elem_ct[pos] else "?"
            feats = {name: {"mean": round(float(np.mean(v)), 5),
                            "std": round(float(np.std(v)), 5), "n": len(v)}
                     for name, v in per_pos[pos].items() if v}
            positions.append({"position": pos, "element": element, "features": feats})

        geometry = []
        for name, v in sorted(geom_acc.items()):
            if not v:
                continue
            kind = name.rsplit("_", 1)[-1]
            mean, std = self._angular_stats(v) if kind == "dihedral" else self._linear_stats(v)
            geometry.append({"name": name, "kind": kind, "units": geom_units.get(name, ""),
                             "mean": mean, "std": std, "n": len(v)})
        out = {"smarts": smarts, "source": source, "n_atoms": n_pos,
               "n_molecules": len(pairs), "n_matched": matched, "positions": positions,
               "geometry": geometry}
        if sampled:
            out["sampled"] = sampled
        if len(self._mcs_cache) > 64:                    # simple bound; drop and refill
            self._mcs_cache.clear()
        self._mcs_cache[ckey] = out
        return out

    def series_comparison(self, molecules: list, smarts: str | None = None) -> dict:
        """Per-molecule atomic descriptors aligned to the shared MCS core -- the
        data behind the molecular-series difference map.

        Where substructure_features aggregates each core position to mean/std,
        this keeps every molecule's own value at every aligned core atom, for
        every atomic descriptor, so the UI can render a molecules x core-positions
        matrix and colour it as a difference map (Δ from a chosen reference)."""
        from collections import defaultdict

        from rdkit import Chem

        from ..analytics.substructure import find_mcs

        molecules, sampled = self._cap_selection(molecules, self._mcs_cap)
        pairs = [(m, self._molecules[m["inchikey"]]["canonical_smiles"])
                 for m in molecules if m["inchikey"] in self._molecules]
        if len(pairs) < 2:
            return {"note": "need >= 2 molecules to compare a series"}

        ckey = repr(("series", tuple(sorted(m["inchikey"] for m, _ in pairs)), smarts or ""))
        cached = self._mcs_cache.get(ckey)
        if cached is not None:
            return {**cached, "cached": True}

        if smarts:
            query = Chem.MolFromSmarts(smarts)
            if query is None:
                raise ValueError(f"invalid SMARTS: {smarts}")
            source = "user"
        else:
            smarts = find_mcs([s for _, s in pairs], timeout=5)
            if not smarts:
                return {"note": "no common substructure found across these molecules"}
            query = Chem.MolFromSmarts(smarts)
            source = "mcs"

        n_pos = query.GetNumAtoms()
        elem_ct = [defaultdict(int) for _ in range(n_pos)]
        desc_names: set = set()
        rows = []
        for m, smi in pairs:
            rdmol = Chem.MolFromSmiles(smi)
            if rdmol is None:
                continue
            match = rdmol.GetSubstructMatch(query)
            if not match:
                continue
            by_atom: dict = defaultdict(dict)
            for r in self._descriptors_for(m.get("calc_id")):
                if r["scope"] == "atomic" and r.get("atom_index") is not None and r.get("value") is not None:
                    by_atom[r["atom_index"]][r["name"]] = r["value"]
            pos_vals = []
            has_any = False
            for pos, atom_idx in enumerate(match):
                elem_ct[pos][rdmol.GetAtomWithIdx(atom_idx).GetSymbol()] += 1
                d = by_atom.get(atom_idx, {})
                desc_names.update(d.keys())
                pos_vals.append(d)
                has_any = has_any or bool(d)
            if has_any:
                rows.append({"inchikey": m["inchikey"], "smiles": smi,
                             "match": list(match), "pos_vals": pos_vals})

        positions = [{"position": p,
                      "element": (max(elem_ct[p], key=elem_ct[p].get) if elem_ct[p] else "?")}
                     for p in range(n_pos)]
        descriptors = sorted(desc_names)
        if not descriptors or len(rows) < 2:
            return {"note": "the matched core carries no atomic descriptors to compare",
                    "smarts": smarts, "source": source}
        # per molecule: {descriptor: [value per core position]} -- the full cube, so
        # the UI can switch descriptor/reference with no round-trip.
        mol_out = []
        for r in rows:
            values = {d: [r["pos_vals"][p].get(d) if p < len(r["pos_vals"]) else None
                          for p in range(n_pos)] for d in descriptors}
            mol_out.append({"inchikey": r["inchikey"], "smiles": r["smiles"],
                            "match": r["match"], "values": values})

        out = {"smarts": smarts, "source": source, "n_atoms": n_pos,
               "positions": positions, "descriptors": descriptors,
               "n_molecules": len(pairs), "n_matched": len(mol_out), "molecules": mol_out}
        if sampled:
            out["sampled"] = sampled
        if len(self._mcs_cache) > 64:
            self._mcs_cache.clear()
        self._mcs_cache[ckey] = out
        return out

    def substructure_depiction(self, smarts: str) -> dict | None:
        """2D depiction of a core SMARTS with per-atom draw coordinates.

        The atom order of ``MolFromSmarts`` is the core-POSITION order used by
        substructure_features, so clicking atom i in the picture selects core
        position i in the table."""
        try:
            from rdkit import Chem
            from rdkit.Chem import rdDepictor
            from rdkit.Chem.Draw import rdMolDraw2D

            query = Chem.MolFromSmarts(smarts)
            if query is None:
                raise ValueError(f"invalid SMARTS: {smarts}")
            rdDepictor.Compute2DCoords(query)
            w, h = 300, 230
            drawer = rdMolDraw2D.MolDraw2DSVG(w, h)
            drawer.drawOptions().clearBackground = False
            drawer.DrawMolecule(query)
            drawer.FinishDrawing()
            atoms = []
            for i in range(query.GetNumAtoms()):
                pt = drawer.GetDrawCoords(i)
                atoms.append({"idx": i, "element": query.GetAtomWithIdx(i).GetSymbol(),
                              "x": round(pt.x, 2), "y": round(pt.y, 2)})
            return {"svg": drawer.GetDrawingText(), "width": w, "height": h,
                    "atoms": atoms, "smarts": smarts}
        except ValueError:
            raise
        except Exception:
            return None

    def substructure_svg(self, smarts: str) -> str:
        """Render a SMARTS query as an SVG (for the common-substructure panel).
        Invalid SMARTS -> ValueError (400); a drawing failure (e.g. a missing draw
        lib) -> placeholder, never a 500 -- mirrors molecule_svg."""
        from rdkit import Chem

        query = Chem.MolFromSmarts(smarts)
        if query is None:
            raise ValueError(f"invalid SMARTS: {smarts}")
        try:
            from rdkit.Chem.Draw import rdMolDraw2D

            d = rdMolDraw2D.MolDraw2DSVG(320, 200)
            d.drawOptions().clearBackground = False
            rdMolDraw2D.PrepareAndDrawMolecule(d, query)
            d.FinishDrawing()
            return d.GetDrawingText()
        except Exception:
            return self._SVG_PLACEHOLDER

    def analyze_dataset(self, molecules: list, preset: str = "all",
                        aggregation: str = "mean", corr_threshold: float = 0.95,
                        n_neighbors: int | None = None) -> dict:
        """Feature analytics over the queried molecules' descriptor matrix.

        Bounded + cached (scaling.md P3): above AQP_ANALYTICS_CAP molecules a
        deterministic sample is analyzed (reported as ``sampled``), and the result
        is memoized by (selection, params) so a standing dataset -- e.g. a tag on
        the 58k corpus -- is only computed once."""
        import hashlib

        import numpy as np

        from ..analytics import analyze_matrix

        molecules, sampled = self._cap_selection(molecules)
        ckey = hashlib.sha256(repr((
            tuple(sorted(m["inchikey"] for m in molecules)),
            preset, aggregation, corr_threshold, n_neighbors)).encode()).hexdigest()[:16]
        hit = self._analytics_cache.get(ckey)
        if hit is not None:
            return {**hit, "cached": True}

        columns, rows = self.export_descriptor_matrix(molecules, preset=preset,
                                                      aggregation=aggregation, include_substructure=True)
        data_rows = [r for r in rows if any(r.get(c) is not None for c in columns)]
        mol_ids = [r["molecule"] for r in data_rows]
        if not columns or len(data_rows) < 2:
            return {"n_molecules": len(data_rows), "n_features": len(columns),
                    "molecules": mol_ids,
                    "note": "need >= 2 molecules with descriptors for analytics"}

        # pass the RAW matrix (with any NaN/inf) so analyze_matrix can report why
        # each feature is dropped; it imputes internally for correlation/clustering.
        X = np.array([[r.get(c) for c in columns] for r in data_rows], dtype=float)
        result = analyze_matrix(X, columns, corr_threshold=corr_threshold,
                                n_neighbors=n_neighbors, heatmap_cap=self._heatmap_cap)
        result["molecules"] = mol_ids
        # what feature set this is: the distinct levels of theory in the selection
        lots = {(self._jobs.get(m.get("calc_id")).spec.metadata.get("level_of_theory")
                 if self._jobs.get(m.get("calc_id")) else None) for m in molecules}
        result["levels_of_theory"] = sorted(x for x in lots if x)
        if sampled:
            result["sampled"] = sampled
        if len(self._analytics_cache) > 64:              # simple bound; drop and refill
            self._analytics_cache.clear()
        self._analytics_cache[ckey] = result
        return result

    @staticmethod
    def matrix_csv(columns: list, rows: list) -> str:
        import csv
        import io

        buf = io.StringIO()
        head = ["molecule"] + [k for k in ("smiles", "status", "level_of_theory", "conformer_source")
                               if any(k in r for r in rows)]
        writer = csv.DictWriter(buf, fieldnames=head + columns)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in head + columns})
        return buf.getvalue()

    # --- users / auth ---
    def register_user(self, username: str, password: str, accept_terms: bool = False) -> str:
        """Create an account. Accepting the current usage agreement is part of
        creating one -- ValueError otherwise."""
        if not accept_terms:
            raise ValueError("accept the acceptable-use & data-sharing agreement to create an account")
        is_admin = username.strip() in self._admin_users
        token = self._users.register(username, password, is_admin=is_admin)   # -> token
        self._users.accept_terms(username.strip(), TERMS_VERSION)
        self._persist_users()
        return token

    def needs_terms(self, username: str | None) -> bool:
        """A signed-in user who hasn't accepted the CURRENT agreement (an account from
        before it existed, or from before its last revision)."""
        return username is not None and self._users.exists(username) \
            and self._users.terms_version(username) != TERMS_VERSION

    def accept_terms(self, username: str, version: str) -> None:
        if version != TERMS_VERSION:
            raise ValueError(f"the current agreement is version {TERMS_VERSION}; reload and accept that")
        self._users.accept_terms(username, version)
        self._persist_users()

    def terms_status(self, username: str | None) -> dict:
        return {"terms_version": TERMS_VERSION,
                "accepted_terms_version": self._users.terms_version(username),
                "terms_accepted_at": self._users.terms_accepted_at(username),
                "needs_terms": self.needs_terms(username)}

    def _apply_admin_users(self) -> None:
        """AQP_ADMIN_USERS is the source of truth for who is an admin. It used to be
        consulted only at registration, so an account created before the variable was
        set -- or restored from the store -- never became one."""
        for u in self._admin_users:
            self._users.set_admin(u, True)

    def is_admin(self, username: str | None) -> bool:
        """True if the deployment is in admin mode, or the user is a named admin."""
        return self._admin_mode or self._users.is_admin(username)

    def login_user(self, username: str, password: str) -> str:
        token = self._users.authenticate(username, password)
        self._persist_users()
        return token

    def user_for_token(self, token: str | None) -> str | None:
        return self._users.user_for_token(token)

    # --- projects / folders (owner + sharing + public) ---
    def create_project(self, owner: str, name: str, is_public: bool = False) -> dict:
        self._project_counter += 1
        pid = f"proj-{self._project_counter}"
        proj = {"id": pid, "name": name, "owner": owner, "is_public": bool(is_public),
                "shared_with": set(), "molecules": set()}
        self._projects[pid] = proj
        self._persist_projects()
        return self._project_view(proj)

    def _can_access(self, proj: dict, user: str | None) -> bool:
        # an admin sees every project, private ones included (read, not write)
        return proj["is_public"] or (user is not None and (
            user == proj["owner"] or user in proj["shared_with"] or self.is_admin(user)))

    @staticmethod
    def _can_write(proj: dict, user: str | None) -> bool:
        return user is not None and (user == proj["owner"] or user in proj["shared_with"])

    def _project_view(self, proj: dict) -> dict:
        return {"id": proj["id"], "name": proj["name"], "owner": proj["owner"],
                "is_public": proj["is_public"], "shared_with": sorted(proj["shared_with"]),
                "molecules": sorted(proj["molecules"]), "n_molecules": len(proj["molecules"])}

    def list_projects(self, user: str | None) -> list:
        return [self._project_view(p) for p in self._projects.values()
                if self._can_access(p, user)]

    def get_project(self, pid: str, user: str | None) -> dict:
        proj = self._projects.get(pid)
        if proj is None or not self._can_access(proj, user):
            raise ProjectNotFound(pid)            # hide existence of inaccessible projects
        view = self._project_view(proj)
        # A public project must not become a window onto a collaborator's staged
        # molecules: list only what this viewer could see in the Dataset browser.
        viewer = self.viewer_for(user)
        view["molecule_details"] = [self._molecules[ik] for ik in proj["molecules"]
                                    if ik in self._molecules
                                    and self._visible(self._molecules[ik], viewer)]
        return view

    def add_molecules_to_project(self, pid: str, user: str, rows: list[dict]) -> dict:
        """Bulk-load a project from parsed CSV rows ({smiles, name?, tags?}).
        Molecules are created if new. Invalid SMILES are skipped and reported, so
        one bad row never loses the rest of the upload."""
        proj = self._projects.get(pid)
        if proj is None or not self._can_access(proj, user):
            raise ProjectNotFound(pid)
        if proj["owner"] != user and user not in proj["shared_with"]:
            raise Forbidden("only the owner or a shared collaborator can add molecules")
        added, skipped = [], []
        for row in rows:
            smi = (row.get("smiles") or "").strip()
            if not smi:
                continue
            try:
                # A private project's molecules are staged PRIVATE to the person who
                # loaded them, and stay out of the shared corpus until published
                # through Moderation. (They used to go straight into the public corpus,
                # so a "private" project hid only its folder.)
                mol = self.add_molecule({"canonical_smiles": smi,
                                         "tags": list(row.get("tags") or [])},
                                        contributor=None if proj["is_public"] else user)
            except Exception:
                skipped.append(smi)
                continue
            proj["molecules"].add(mol["inchikey"])
            added.append(mol["inchikey"])
        self._persist_projects()
        view = self._project_view(proj)
        view["added"] = added
        view["skipped"] = skipped
        return view

    def project_is_private(self, pid: str) -> bool:
        proj = self._projects.get(pid)
        return bool(proj) and not proj["is_public"]

    def project_campaign_rows(self, pid: str, user: str | None) -> list[dict]:
        """The project's molecules as campaign rows -- this is what makes
        'run a campaign from this project' just a campaign. Raises ProjectNotFound."""
        proj = self._projects.get(pid)
        if proj is None or not self._can_access(proj, user):
            raise ProjectNotFound(pid)
        if not self._can_write(proj, user):
            raise Forbidden("only the owner or a shared collaborator can run this project")
        rows = []
        for ik in sorted(proj["molecules"]):
            m = self._molecules.get(ik)
            if m and m.get("canonical_smiles"):
                rows.append({"smiles": m["canonical_smiles"], "tags": []})
        return rows

    def delete_tag(self, tag: str) -> int:
        """Strip a dataset tag from every molecule. The MOLECULES and their
        calculations are untouched -- this retires a label, it does not delete
        data. Returns how many molecules were touched."""
        n = 0
        for m in self._molecules.values():
            tags = m.get("tags") or []
            if tag in tags:
                m["tags"] = [t for t in tags if t != tag]
                n += 1
        if n:
            self._corpus_version += 1              # invalidates _smarts_cache
        if self.store is not None:
            try:
                # upsert_molecule MERGES tags, so it can never remove one -- the
                # store needs its own detach or the tag returns on the next restart
                self.store.remove_tag(tag)
            except Exception:
                pass                               # store best-effort; memory is authoritative
        return n

    def delete_campaign(self, camp_id: str) -> dict:
        """Remove a campaign AND the calculations it submitted. The molecules stay
        in the corpus -- they may belong to other campaigns and datasets too.
        Raises KeyError if there is no such campaign."""
        camp = self._campaigns.get(camp_id)
        if camp is None:
            raise KeyError(camp_id)
        removed = []
        for cid in list(camp.get("calc_ids") or []):
            try:
                self.delete_calculation(cid)
                removed.append(cid)
            except KeyError:
                pass                               # already gone
        self._campaigns.pop(camp_id, None)
        self._persist_campaigns()
        return {"deleted": camp_id, "name": camp.get("name"), "calculations": removed}

    def can_delete_project(self, pid: str, user: str | None) -> bool:
        """Your own folder is yours to discard; an admin can clear any. Being
        shared with a project (or it being public) does not confer deletion."""
        proj = self._projects.get(pid)
        if proj is None:
            return False
        return self.is_admin(user) or proj["owner"] == user

    def delete_project(self, pid: str) -> None:
        """Drop a project. This removes the FOLDER only -- the molecules it
        collected stay in the corpus, along with their calculations."""
        if pid not in self._projects:
            raise ProjectNotFound(pid)
        self._projects.pop(pid, None)
        self._persist_projects()

    def share_project(self, pid: str, user: str, target_username: str) -> dict:
        proj = self._projects.get(pid)
        if proj is None or not self._can_access(proj, user):
            raise ProjectNotFound(pid)            # hide inaccessible projects
        if user != proj["owner"]:
            raise Forbidden("only the owner can share a project")
        if not self._users.exists(target_username):
            raise ValueError(f"unknown user {target_username!r}")
        proj["shared_with"].add(target_username)
        self._persist_projects()
        return self._project_view(proj)

    def add_molecule_to_project(self, pid: str, user: str, inchikey: str) -> dict:
        proj = self._projects.get(pid)
        if proj is None or not self._can_access(proj, user):
            raise ProjectNotFound(pid)
        if not self._can_write(proj, user):
            raise Forbidden("no write access to this project")
        if inchikey not in self._molecules or not self._visible(
                self._molecules[inchikey], self.viewer_for(user)):
            raise MoleculeNotFound(inchikey)         # someone else's staged molecule
        proj["molecules"].add(inchikey)
        self._persist_projects()
        return self._project_view(proj)

    # --- models / prediction ---
    def register_model(self, target: str, model: BootstrapEnsembleRegressor,
                       feature_names: list[str], record: ModelRecord) -> None:
        self._registry.register(record)
        self._models[target] = _FittedModel(model, list(feature_names), record)

    def predict(self, target: str, features: dict[str, float]) -> tuple[float, float, ModelRecord]:
        fitted = self._models.get(target)
        if fitted is None:
            raise ModelNotFound(target)
        missing = [n for n in fitted.feature_names if n not in features]
        if missing:
            raise MissingFeatures(missing)
        x = [[features[n] for n in fitted.feature_names]]
        mean, std = fitted.model.predict(x)
        return float(mean[0]), float(std[0]), fitted.record

    def list_models(self) -> list:
        """Registered predictors: target, version, feature set, test metrics."""
        out = []
        for target, fitted in self._models.items():
            out.append({"target": target, "version": fitted.record.version,
                        "feature_source": fitted.record.feature_source,
                        "n_features": len(fitted.feature_names),
                        "feature_names": list(fitted.feature_names),
                        "metrics": dict(fitted.record.metrics)})
        return sorted(out, key=lambda m: m["target"])

    # topological/count descriptors that aren't meaningful regression *targets*
    # (they can still be model inputs) -- roadmap item: predict physical properties
    _NON_TARGET = {"num_h_donors", "num_h_acceptors", "num_rot_bonds", "aromatic_rings",
                   "fraction_csp3", "n_imaginary_freq"}

    @classmethod
    def _is_modelable_target(cls, name: str) -> bool:
        base = name
        for suf in ("_min", "_max", "_mean", "_std"):
            if base.endswith(suf):
                base = base[: -len(suf)]
                break
        return name not in cls._NON_TARGET and base not in cls._NON_TARGET

    def dataset_feature_columns(self, molecules: list, preset: str = "all",
                                aggregation: str = "mean") -> dict:
        molecules, sampled = self._cap_selection(molecules, cap=self._feature_cols_cap)
        columns, _ = self.export_descriptor_matrix(molecules, preset=preset,
                                                   aggregation=aggregation, include_substructure=True)
        # Base descriptor names grouped by their TRUE scope (from the raw rows) --
        # the aggregated column names aren't a reliable global/atomic signal since
        # global descriptors also pick up conformer-aggregation suffixes. Sample a
        # few molecules' descriptors (bounded; cached after).
        _agg_suffix = ("_boltz", "_lowe", "_mean", "_min", "_max", "_std")

        def _base(n):    # strip one trailing conformer-aggregation suffix -> the descriptor
            for s in _agg_suffix:
                if n.endswith(s):
                    return n[:-len(s)]
            return n
        base = {"global": set(), "atomic": set()}
        for m in molecules[:40]:
            for r in self._descriptors_for(m.get("calc_id")):
                sc, name = r.get("scope"), r.get("name")
                if sc in base and name:
                    base[sc].add(_base(name))
        groups = {"global": sorted(base["global"]), "atomic": sorted(base["atomic"]),
                  "substructure": sorted(c for c in columns if c.startswith("core"))}
        out = {"columns": columns, "groups": groups,
               "targets": [c for c in columns if self._is_modelable_target(c)]}
        if sampled:
            out["sampled"] = sampled
        return out

    def train_dataset_model(self, molecules: list, *, target: str, preset: str = "all",
                            aggregation: str = "mean", split: str = "scaffold",
                            test_frac: float = 0.25, cv_folds: int = 5, alpha: float = 1.0,
                            n_estimators: int = 25, seed: int = 0,
                            target_values: dict | None = None) -> dict:
        """Train a property model on the dataset descriptor matrix.

        Target is either a descriptor column (learned from the other columns) or a
        user-supplied value per molecule (``target_values`` keyed by inchikey, e.g.
        experimental yield) learned from *all* descriptor columns. Produces a
        scaffold/random held-out split, k-fold out-of-fold predictions, parity
        points, and feature importance, and registers the fitted model."""
        import numpy as np
        from sklearn.model_selection import KFold

        from ..model import BootstrapEnsembleRegressor
        from ..model.evaluate import regression_metrics
        from ..model.registry import ModelRecord
        from ..model.split import scaffold_split
        from ..model.train import dataset_hash

        columns, rows = self.export_descriptor_matrix(molecules, preset=preset,
                                                      aggregation=aggregation, include_substructure=True)
        if target_values:
            # supervised on external values (yield etc.): all columns are features
            feat_cols = list(columns)
            data = [r for r in rows if r["molecule"] in target_values
                    and target_values[r["molecule"]] is not None]
            if len(data) < 6:
                raise ValueError("need >= 6 molecules with a target value to train")
            y = np.array([float(target_values[r["molecule"]]) for r in data], dtype=float)
        else:
            if target not in columns:
                raise ValueError(f"target {target!r} is not a descriptor column in this dataset")
            feat_cols = [c for c in columns if c != target]
            data = [r for r in rows if r.get(target) is not None]
            if len(data) < 6:
                raise ValueError("need >= 6 molecules with the target descriptor to train")
            y = np.array([r.get(target) for r in data], dtype=float)
        if not feat_cols:
            raise ValueError("need at least one feature column")

        # Prune features BEFORE fitting: drop missing/inf/zero-variance/redundant
        # columns. Feeding all (often p >> n, correlated) descriptors makes the
        # standardized ridge extrapolate wildly on out-of-fold points (nonsense R2).
        from ..analytics import feature_diagnostics
        Xraw = np.array([[r.get(c) for c in feat_cols] for r in data], dtype=float)
        diag = feature_diagnostics(Xraw, feat_cols, corr_threshold=0.95)
        feat_cols = diag["kept"]
        X = diag["X_clean"]
        if X.shape[1] == 0:
            raise ValueError("no usable features after pruning (all constant/missing/correlated)")
        col_mean = X.mean(axis=0)
        mols = [r["molecule"] for r in data]
        smiles = [self._molecules.get(ik, {}).get("canonical_smiles", "C") for ik in mols]
        n = len(data)

        # held-out split (scaffold by default; fall back to random if scaffolds fail)
        train_idx: list = []
        test_idx: list = []
        if split == "scaffold":
            try:
                tr, va, te = scaffold_split(smiles, frac_train=1 - test_frac,
                                            frac_val=0.0, frac_test=test_frac)
                train_idx, test_idx = sorted(tr + va), te
            except Exception:
                split = "random"
        if split != "scaffold" or not test_idx:
            split = "random"
            rng = np.random.default_rng(seed)
            perm = rng.permutation(n)
            n_test = max(1, int(round(test_frac * n)))
            test_idx = sorted(perm[:n_test].tolist())
            train_idx = sorted(perm[n_test:].tolist())

        model = BootstrapEnsembleRegressor(n_estimators=n_estimators, alpha=alpha, seed=seed)
        model.fit(X[train_idx], y[train_idx])
        test_metrics, test_parity = {}, []
        if test_idx:
            mean, _ = model.predict(X[test_idx])
            test_metrics = regression_metrics(y[test_idx], mean)
            test_parity = [{"molecule": mols[i], "y_true": float(y[i]), "y_pred": float(m)}
                           for i, m in zip(test_idx, mean)]

        # k-fold out-of-fold predictions for a CV parity plot
        k = max(2, min(cv_folds, n))
        oof = np.full(n, np.nan)
        fold_r2 = []
        for tr_i, va_i in KFold(n_splits=k, shuffle=True, random_state=seed).split(X):
            m = BootstrapEnsembleRegressor(n_estimators=n_estimators, alpha=alpha, seed=seed)
            m.fit(X[tr_i], y[tr_i])
            oof[va_i] = m.predict(X[va_i], return_std=False)
            fm = regression_metrics(y[va_i], oof[va_i])
            if fm["r2"] is not None:
                fold_r2.append(fm["r2"])
        cv_metrics = regression_metrics(y, oof)
        cv_metrics["r2_std"] = float(np.std(fold_r2)) if fold_r2 else None
        cv_metrics["folds"] = k
        cv_parity = [{"molecule": mols[i], "y_true": float(y[i]), "y_pred": float(oof[i])}
                     for i in range(n)]

        # feature importance = |mean standardized ridge coefficient| (0..1)
        w = np.abs(model._weights.mean(axis=0))
        wmax = float(w.max()) or 1.0
        importance = [{"name": nm, "score": float(s / wmax)}
                      for nm, s in sorted(zip(feat_cols, w), key=lambda t: t[1], reverse=True)]

        version = self._registry.next_version(f"{target}:dataset")
        record = ModelRecord(f"{target}:dataset", version, target, "dft", feat_cols,
                             dataset_hash(X, y), split=split, metrics=test_metrics)
        self.register_model(target, model, feat_cols, record)

        return {
            "target": target, "n_molecules": n, "n_features": len(feat_cols),
            "feature_names": feat_cols,
            "feature_means": {c: float(v) for c, v in zip(feat_cols, col_mean)},
            "split": {"method": split, "n_train": len(train_idx), "n_test": len(test_idx)},
            "metrics": {"test": test_metrics, "cv": cv_metrics},
            "parity": {"test": test_parity, "cv": cv_parity},
            "importance": importance, "model_version": version,
        }
