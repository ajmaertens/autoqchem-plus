"""FastAPI application -- one API over the whole platform (roadmap §6).

Design: **public read open, write gated** by an API key. The same interface
serves the web UI, a Python client, and agentic pipelines. Routes are a thin
shell over ``Services`` (services.py), where the real wiring lives.

Run locally:  uvicorn autoqchem_plus.api.app:app --reload
"""
from __future__ import annotations

import os

from fastapi import Body, Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, Response, StreamingResponse

from .. import __version__
from ..build_info import build_info
from .schemas import (
    CalculationIn,
    CalculationOut,
    CampaignIn,
    Credentials,
    GeometryMeasureIn,
    Health,
    MoleculeIn,
    MoleculeOut,
    PredictIn,
    PredictOut,
    ProjectCampaignIn,
    ProjectCsvIn,
    ProjectIn,
    ProjectMoleculeIn,
    ProjectOut,
    RegisterIn,
    ShareIn,
    TokenOut,
    TrainIn,
)
from .services import (
    TERMS_VERSION,
    Forbidden,
    MissingFeatures,
    ModelNotFound,
    MoleculeNotFound,
    ProjectNotFound,
    Services,
    parse_smiles_csv,
)

#: Public GETs run on one worker, so any one of them can hold the whole app.
#: The longest SMILES in the 52k legacy corpus is 278 chars, so 600 is generous
#: while still refusing the pathological input that made /render/svg burn 36s.
MAX_SMILES_LEN = int(os.environ.get("AQP_MAX_SMILES_LEN", "600"))
#: One /calculations page. The route used to treat limit<=0 as "no limit", which
#: returned all 51,891 rows (16.8 MB) -- exactly what its own comment forbade.
MAX_CALC_PAGE = int(os.environ.get("AQP_MAX_CALC_PAGE", "500"))
#: Molecules in one CSV export. An unfiltered export of the 52k corpus took 38s
#: and 16.6 MB; the largest real tag is 4,129 molecules, so this refuses the
#: corpus-wide dump without breaking any dataset-scoped export.
MAX_EXPORT_MOLECULES = int(os.environ.get("AQP_MAX_EXPORT_MOLECULES", "5000"))
#: Bytes in one batch engine-outputs download (the archives stream through the app).
MAX_OUTPUTS_EXPORT_BYTES = int(float(os.environ.get("AQP_MAX_OUTPUTS_EXPORT_GB", "2")) * 1e9)


def _require_api_key_factory(services: Services):
    def require_api_key(x_api_key: str | None = Header(default=None),
                        authorization: str | None = Header(default=None)):
        """Writes need EITHER the deployment API key or a signed-in account.

        The key exists so scripts and pipelines can write. The web app cannot use
        it -- it is a server-side secret -- so gating on the key alone locked every
        signed-in user out of their own calculations: submitting returned
        "invalid or missing API key" on any deployment with AUTOQCHEM_API_KEY set.
        A session is a first-class writer; anonymous callers are still refused.
        """
        if not services.api_key:
            return                                     # dev: writes open
        if x_api_key == services.api_key:
            return                                     # machine client
        token = (authorization.split(" ", 1)[1]
                 if authorization and authorization.lower().startswith("bearer ") else None)
        if services.user_for_token(token):
            return                                     # signed-in user
        raise HTTPException(status_code=401,
                            detail="sign in, or supply the deployment API key, to write")
    return require_api_key


def create_app(services: Services | None = None) -> FastAPI:
    services = services or Services()
    app = FastAPI(title="Auto-QChem+ API", version=__version__)
    require_api_key = _require_api_key_factory(services)

    # bundled static assets (3Dmol.js for the conformer viewer) -- offline-safe
    static_dir = os.path.join(os.path.dirname(__file__), "static")
    if os.path.isdir(static_dir):
        import mimetypes

        from fastapi.staticfiles import StaticFiles

        # Python's type table has no .webp before 3.13, and the Space's image may
        # lack /etc/mime.types, so the hero image went out as application/octet-stream
        mimetypes.add_type("image/webp", ".webp")

        app.mount("/static", StaticFiles(directory=static_dir), name="static")

        @app.get("/favicon.ico", include_in_schema=False)
        def favicon():
            # pages without an icon link (the guide, /docs) still ask for this path
            from fastapi.responses import FileResponse
            return FileResponse(os.path.join(static_dir, "favicon-32.png"), media_type="image/png")

    def _page(filename: str) -> HTMLResponse:
        path = os.path.join(os.path.dirname(__file__), filename)
        if not os.path.isfile(path):
            return HTMLResponse("<h1>Auto-QChem+ API</h1><p>See <a href='/docs'>/docs</a>.</p>")
        with open(path) as f:
            return HTMLResponse(f.read())

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index():
        return _page("react_app.html")           # React + Mol* SPA (Phase D)

    @app.get("/guide", response_class=HTMLResponse, include_in_schema=False)
    def guide():
        """User documentation, built from docs/*.md by scripts/build_guide.py.

        The repo is private so GitHub Pages is unavailable; the public deployment is
        where outside users actually are, so the guide ships with the app."""
        return _page("guide.html")

    @app.get("/legacy", response_class=HTMLResponse, include_in_schema=False)
    def legacy():
        return _page("frontend.html")             # classic vanilla SPA

    def current_user(authorization: str | None = Header(default=None)) -> str | None:
        token = authorization.split(" ", 1)[1] if authorization and authorization.lower().startswith("bearer ") else None
        return services.user_for_token(token)

    def require_user(user: str | None = Depends(current_user)) -> str:
        if user is None:
            raise HTTPException(status_code=401, detail="authentication required")
        return user

    def require_terms(user: str | None = Depends(current_user)) -> str | None:
        """Running work, connecting a cluster and submitting for publication are what
        the usage agreement covers: a signed-in user must have accepted the current
        version first. (Anonymous callers only reach these on an open deployment.)"""
        if services.needs_terms(user):
            raise HTTPException(
                status_code=403,
                detail=(f"accept the current usage agreement (version {TERMS_VERSION}) "
                        "to run calculations, connect a cluster or submit data"))
        return user

    def require_admin(user: str = Depends(require_user)) -> str:
        if not services.is_admin(user):
            raise HTTPException(status_code=403, detail="admin only")
        return user

    analysis_on, predict_on = services.has_feature("analysis"), services.has_feature("predict")

    def _feature_gate(name: str):
        """404 an optional feature area that is not enabled on this deployment.

        Paired with ``include_in_schema``, so a disabled feature is absent from
        /docs too -- nobody can build against an endpoint we may still change."""
        def dep() -> None:
            if not services.has_feature(name):
                raise HTTPException(status_code=404,
                                    detail=f"the {name!r} feature is not enabled on this deployment")
        return dep

    def _require_compute(user: str | None) -> None:
        """Refuse a job this deployment has nowhere to run.

        Without it ``submit_calculation`` records the job and leaves it 'submitted'
        forever (services.py "skeleton mode"), which on a public browse-only
        deployment means the primary action silently no-ops.

        A logged-in user with no cluster is always told to attach one. An anonymous
        caller is refused on a real deployment -- one with engine implementations
        configured -- but not on the record-only dev/test instance, which has no
        engines at all and keeps recording skeleton jobs.
        """
        if services.default_compute_profile(user) is not None or services.executor is not None:
            return
        if user is None and not services.engines:
            return
        raise HTTPException(
            status_code=409,
            detail=("attach a compute cluster in Compute settings to run jobs" if user else
                    "this deployment has no shared compute — log in and attach your own "
                    "cluster in Compute settings to run jobs"))

    def _require_visible_calc(calc_id: str, user: str | None) -> None:
        """404 a calculation the caller may not see: someone else's unfinished job,
        or any run on a molecule staged out of their sight."""
        if not services.calc_visible(calc_id, user):
            raise HTTPException(status_code=404, detail=f"calculation {calc_id} not found")

    @app.get("/health", response_model=Health)
    def health():
        b = build_info()
        return Health(version=__version__, engines=list(services.known_engines),
                      executor=(services.executor.name if services.executor else None),
                      features=sorted(services.features),
                      export_max_molecules=MAX_EXPORT_MOLECULES,
                      commit=b.get("commit"), built_at=b.get("built_at"),
                      dirty=bool(b.get("dirty")))

    # --- auth ---
    @app.post("/auth/register", response_model=TokenOut)
    def register(creds: RegisterIn):
        try:
            token = services.register_user(creds.username, creds.password,
                                           accept_terms=creds.accept_terms)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return TokenOut(token=token, username=creds.username)

    @app.post("/auth/login", response_model=TokenOut)
    def login(creds: Credentials):
        try:
            token = services.login_user(creds.username, creds.password)
        except ValueError:
            raise HTTPException(status_code=401, detail="invalid username or password")
        return TokenOut(token=token, username=creds.username)

    @app.get("/auth/me")
    def me(user: str = Depends(require_user)):
        return {"username": user, "is_admin": services.is_admin(user),
                **services.terms_status(user)}

    @app.get("/terms")
    def terms():
        """The current acceptable-use & data-sharing agreement: its version and where
        to read it."""
        return {"version": TERMS_VERSION, "url": "/guide#terms"}

    @app.post("/auth/accept-terms")
    def accept_terms(body: dict = Body(...), user: str = Depends(require_user)):
        """Accept the current agreement (existing accounts, or after a revision)."""
        try:
            services.accept_terms(user, str(body.get("version") or ""))
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        return services.terms_status(user)

    # --- projects / folders ---
    @app.post("/projects", response_model=ProjectOut, status_code=201)
    def create_project(proj: ProjectIn, user: str = Depends(require_user)):
        return services.create_project(user, proj.name, proj.is_public)

    @app.get("/projects", response_model=list[ProjectOut])
    def list_projects(user: str | None = Depends(current_user)):
        return services.list_projects(user)

    @app.get("/projects/{pid}")
    def get_project(pid: str, user: str | None = Depends(current_user)):
        try:
            return services.get_project(pid, user)
        except ProjectNotFound:
            raise HTTPException(status_code=404, detail=f"project {pid} not found")

    @app.post("/projects/{pid}/molecules/csv")
    def add_project_molecules_csv(pid: str, body: ProjectCsvIn,
                                  user: str = Depends(require_user)):
        """Bulk-load a project from a CSV / newline SMILES list."""
        rows = parse_smiles_csv(body.csv)
        if not rows:
            raise HTTPException(status_code=400, detail="no SMILES rows found in the upload")
        try:
            return services.add_molecules_to_project(pid, user, rows)
        except ProjectNotFound:
            raise HTTPException(status_code=404, detail=f"project {pid} not found")
        except Forbidden as exc:
            raise HTTPException(status_code=403, detail=str(exc))

    @app.post("/projects/{pid}/campaign", status_code=202,
              dependencies=[Depends(require_api_key), Depends(require_terms)])
    def run_project_campaign(pid: str, body: ProjectCampaignIn,
                             user: str = Depends(require_user)):
        """Featurize every molecule in a project. The campaign's name becomes the
        dataset tag, so the finished run is browsable as a dataset."""
        _require_compute(user)
        try:
            rows = services.project_campaign_rows(pid, user)
        except ProjectNotFound:
            raise HTTPException(status_code=404, detail=f"project {pid} not found")
        except Forbidden as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        if not rows:
            raise HTTPException(status_code=400,
                                detail="this project has no molecules to featurize")
        try:
            return services.submit_campaign(body.name or services.get_project(pid, user)["name"],
                                            rows, body.engine, body.workflow,
                                            conformer_source=body.conformer_source,
                                            options=body.options, owner=user,
                                            stage_private=services.project_is_private(pid))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.delete("/projects/{pid}")
    def delete_project(pid: str, user: str = Depends(require_user)):
        # Deletes the FOLDER only -- the molecules it collected stay in the corpus.
        try:
            services.get_project(pid, user)
        except ProjectNotFound:
            raise HTTPException(status_code=404, detail=f"project {pid} not found")
        if not services.can_delete_project(pid, user):
            raise HTTPException(status_code=403, detail="only the owner (or an admin) can delete this project")
        services.delete_project(pid)
        return {"deleted": pid}

    @app.post("/projects/{pid}/share", response_model=ProjectOut)
    def share_project(pid: str, body: ShareIn, user: str = Depends(require_user)):
        try:
            return services.share_project(pid, user, body.username)
        except ProjectNotFound:
            raise HTTPException(status_code=404, detail=f"project {pid} not found")
        except Forbidden as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/projects/{pid}/molecules", response_model=ProjectOut)
    def add_project_molecule(pid: str, body: ProjectMoleculeIn, user: str = Depends(require_user)):
        try:
            return services.add_molecule_to_project(pid, user, body.inchikey)
        except ProjectNotFound:
            raise HTTPException(status_code=404, detail=f"project {pid} not found")
        except Forbidden as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except MoleculeNotFound:
            raise HTTPException(status_code=404, detail=f"molecule {body.inchikey} not found")

    # --- per-user HPC compute profiles (docs/modernization/per-user-hpc.md) ---
    @app.get("/compute/presets")
    def compute_presets():
        return services.list_compute_presets()

    @app.get("/compute/profiles")
    def list_compute_profiles(user: str = Depends(require_user)):
        return services.list_compute_profiles(user)

    @app.post("/compute/profiles", status_code=201, dependencies=[Depends(require_terms)])
    def create_compute_profile(body: dict = Body(...), user: str = Depends(require_user)):
        try:
            return services.create_compute_profile(user, body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.put("/compute/profiles/{pid}")
    def update_compute_profile(pid: str, body: dict = Body(...), user: str = Depends(require_user)):
        try:
            return services.update_compute_profile(pid, user, body)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"profile {pid} not found")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.delete("/compute/profiles/{pid}")
    def delete_compute_profile(pid: str, user: str = Depends(require_user)):
        try:
            services.delete_compute_profile(pid, user)
            return {"deleted": pid}
        except KeyError:
            raise HTTPException(status_code=404, detail=f"profile {pid} not found")

    @app.post("/compute/profiles/{pid}/test")
    def test_compute_profile(pid: str, user: str = Depends(require_user)):
        try:
            return services.test_compute_profile(pid, user)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"profile {pid} not found")

    @app.post("/compute/profiles/{pid}/default")
    def set_default_compute_profile(pid: str, user: str = Depends(require_user)):
        try:
            return services.set_default_compute_profile(pid, user)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"profile {pid} not found")

    # --- moderation: contribution submissions (docs/modernization/moderation.md) ---
    @app.get("/me/staged")
    def my_staged_molecules(user: str = Depends(require_user)):
        return services.my_staged_molecules(user)

    @app.get("/submissions")
    def list_submissions(user: str = Depends(require_user)):
        return services.list_submissions(user)

    @app.post("/submissions", status_code=201, dependencies=[Depends(require_terms)])
    def create_submission(body: dict = Body(...), user: str = Depends(require_user)):
        try:
            return services.create_submission(user, body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.delete("/submissions/{sid}")
    def withdraw_submission(sid: str, user: str = Depends(require_user)):
        try:
            services.withdraw_submission(sid, user)
            return {"withdrawn": sid}
        except KeyError:
            raise HTTPException(status_code=404, detail=f"submission {sid} not found")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # --- moderation: admin review queue (admin only) ---
    @app.get("/admin/submissions")
    def admin_submissions(admin: str = Depends(require_admin)):
        return services.admin_submissions()

    @app.post("/admin/submissions/{sid}/approve")
    def approve_submission(sid: str, body: dict = Body(default={}), admin: str = Depends(require_admin)):
        try:
            return services.approve_submission(sid, admin, tag=body.get("tag"), note=body.get("note"))
        except KeyError:
            raise HTTPException(status_code=404, detail=f"submission {sid} not found")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/admin/submissions/{sid}/reject")
    def reject_submission(sid: str, body: dict = Body(default={}), admin: str = Depends(require_admin)):
        try:
            return services.reject_submission(sid, admin, note=body.get("note"))
        except KeyError:
            raise HTTPException(status_code=404, detail=f"submission {sid} not found")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # --- molecules: read open ---
    @app.get("/molecules", response_model=list[MoleculeOut])
    def list_molecules(user: str | None = Depends(current_user)):
        return services.list_molecules(viewer=services.viewer_for(user))

    @app.get("/molecules/{inchikey}", response_model=MoleculeOut)
    def get_molecule(inchikey: str, user: str | None = Depends(current_user)):
        try:
            return services.get_visible_molecule(inchikey, services.viewer_for(user))
        except MoleculeNotFound:
            raise HTTPException(status_code=404, detail=f"molecule {inchikey} not found")

    # --- molecules: write gated ---
    @app.post("/molecules", response_model=MoleculeOut, status_code=201,
              dependencies=[Depends(require_api_key)])
    def add_molecule(mol: MoleculeIn, user: str | None = Depends(current_user)):
        # a logged-in user's add is staged private (moderation.md); anonymous = public
        try:
            return services.add_molecule(mol.model_dump(), contributor=user)
        except ValueError as exc:
            # a mistyped SMILES is the most common input error there is; it used to
            # escape as a 500 with no message
            raise HTTPException(status_code=400, detail=str(exc))

    @app.delete("/molecules/{inchikey}", dependencies=[Depends(require_api_key)])
    def delete_molecule(inchikey: str, user: str | None = Depends(current_user)):
        # Policy (moderation.md): admin deletes anything; a contributor deletes their
        # own staged (private) molecule; a no-data mistake anyone may clean up; a
        # public molecule with data is admin-only, so the curated corpus is protected.
        try:
            services.get_molecule(inchikey)
        except (KeyError, MoleculeNotFound):
            raise HTTPException(status_code=404, detail=f"molecule {inchikey} not found")
        if not services.can_delete_molecule(inchikey, user):
            raise HTTPException(
                status_code=403,
                detail="this molecule is in the shared corpus — only an admin can delete it")
        # A molecule delete cascades to its calculations, so a single click could
        # destroy completed results. Refuse while any remain -- including for an
        # admin, since admin is exactly who can reach this. Deleting those runs
        # individually first is the deliberate path (DELETE /calculations/{id}).
        done = services.successful_calc_ids(inchikey)
        if done:
            raise HTTPException(
                status_code=409,
                detail=(f"{inchikey} has {len(done)} completed calculation"
                        f"{'' if len(done) == 1 else 's'} ({', '.join(done[:5])}"
                        f"{', …' if len(done) > 5 else ''}). Deleting the molecule would "
                        "destroy them. Delete those runs individually first, then the "
                        "molecule."))
        services.delete_molecule(inchikey)
        return {"deleted": inchikey}

    @app.delete("/calculations/{calc_id}", dependencies=[Depends(require_api_key)])
    def delete_calculation(calc_id: str, user: str | None = Depends(current_user)):
        # Removing one run -- a failure, or a row corrupted by an older bug -- must not
        # cost the good results beside it, which is what DELETE /molecules would do.
        # Same policy as deleting the parent molecule, applied to strictly less.
        try:
            services.get_calculation(calc_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"calculation {calc_id} not found")
        if not services.can_delete_calculation(calc_id, user):
            raise HTTPException(
                status_code=403,
                detail="this calculation is in the shared corpus — only an admin can delete it")
        services.delete_calculation(calc_id)
        return {"deleted": calc_id}

    # --- calculations: submit gated, status open ---
    @app.post("/calculations", response_model=CalculationOut, status_code=202,
              dependencies=[Depends(require_api_key), Depends(require_terms)])
    def submit_calculation(calc: CalculationIn, user: str | None = Depends(current_user)):
        _require_compute(user)
        try:
            record = services.submit_calculation(calc.inchikey, calc.engine, calc.workflow,
                                                 conformer_source=calc.conformer_source,
                                                 options=calc.options, user=user)
        except MoleculeNotFound:
            raise HTTPException(status_code=404, detail=f"molecule {calc.inchikey} not found")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        calc_id = services.calculation_id(record)
        return CalculationOut(
            id=calc_id, inchikey=calc.inchikey,
            engine=calc.engine, workflow=calc.workflow, status=record.status.value,
            remote_job_id=record.remote_job_id,
        )

    @app.get("/calculations", response_model=list[CalculationOut])
    def list_calculations(limit: int = 200, inchikey: str | None = None,
                          user: str | None = Depends(current_user)):
        # Always bounded: the corpus holds tens of thousands of legacy calcs, so an
        # unbounded dump is a multi-MB, multi-second response that the job queue must
        # never fetch (use /calculations/summary for totals). limit<=0 used to mean
        # "no limit" and returned the whole corpus.
        # The queue is the caller's own jobs (everyone's for an admin); see
        # services.list_calculations for the per-molecule rule.
        return services.list_calculations(limit=max(1, min(int(limit), MAX_CALC_PAGE)),
                                          inchikey=inchikey, user=user)

    @app.get("/calculations/summary")
    def calculations_summary(scope: str = "mine", user: str | None = Depends(current_user)):
        """Total count + per-status breakdown, without serializing every row.
        scope=mine -> the caller's job queue; scope=corpus -> completed public runs."""
        return services.calculations_summary(user=user, scope=scope)

    @app.get("/calculations/{calc_id}", response_model=CalculationOut)
    def get_calculation(calc_id: str, user: str | None = Depends(current_user)):
        try:
            return services.calculation_row(calc_id, user=user)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"calculation {calc_id} not found")

    @app.get("/calculations/{calc_id}/diagnostics")
    def calc_diagnostics(calc_id: str, user: str | None = Depends(current_user)):
        """What the engine actually said when a job failed.

        The failure glossary tells the user to read the raw log; without this there
        was nothing to read -- the executor fetched it and the app dropped it.
        Owner/admin only: a raw log carries cluster paths and usernames."""
        try:
            rec = services.get_calculation(calc_id)
            if not services.owns_calc(rec, user):
                raise KeyError(calc_id)
            return services.failure_diagnostics(calc_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"calculation {calc_id} not found")

    @app.get("/methods")
    def method_catalog():
        """Per-engine method pick-lists (functionals, basis sets, solvation models,
        solvents) and the defaults a run uses when nothing is chosen."""
        return services.method_catalog()

    @app.post("/methods/preview")
    def method_preview(body: dict = Body(...)):
        """The level of theory a run with these options would record -- or why the
        options would be refused. No side effects; the forms call it as you type."""
        engine = str(body.get("engine") or "")
        try:
            opts = services.validate_method_options(engine, body.get("options") or {})
        except ValueError as exc:
            return {"level_of_theory": None, "error": str(exc)}
        return {"level_of_theory": services.level_of_theory_for(
                    engine, opts, str(body.get("conformer_source") or "rdkit")),
                "error": None}

    @app.get("/failures/glossary")
    def failures_glossary():
        """Plain-language explanation for every failure kind (title, likely cause,
        recommended action). Fetched once by the UI to translate a failed job."""
        from ..execute import failure_glossary
        return failure_glossary()

    @app.post("/calculations/{calc_id}/retry", dependencies=[Depends(require_api_key), Depends(require_terms)])
    def retry_calculation(calc_id: str, user: str | None = Depends(current_user)):
        _require_compute(user)
        try:
            if not services.owns_calc(services.get_calculation(calc_id), user):
                raise KeyError(calc_id)               # someone else's job: not yours to see
            return services.retry_calculation(calc_id, user=user)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"calculation {calc_id} not found")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # --- campaigns: batch featurization of many molecules (CSV upload) ---
    @app.post("/campaigns", status_code=202, dependencies=[Depends(require_api_key), Depends(require_terms)])
    def create_campaign(body: CampaignIn, user: str | None = Depends(current_user)):
        _require_compute(user)          # a batch with no cluster is the same silent no-op
        rows = parse_smiles_csv(body.csv)
        if not rows:
            raise HTTPException(status_code=400, detail="no SMILES rows found in the upload")
        try:
            return services.submit_campaign(body.name, rows, body.engine, body.workflow,
                                            conformer_source=body.conformer_source,
                                            options=body.options, owner=user)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/campaigns/preflight")
    def campaign_preflight(body: CampaignIn):
        """Validate + summarize a batch before it is submitted (no side effects)."""
        rows = parse_smiles_csv(body.csv)
        if not rows:
            raise HTTPException(status_code=400, detail="no SMILES rows found in the upload")
        try:
            return services.campaign_preflight(rows, body.engine,
                                               conformer_source=body.conformer_source,
                                               options=body.options)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/campaigns")
    def list_campaigns(user: str | None = Depends(current_user)):
        # the caller's own campaigns (all for an admin); summaries -> scales to 1000s
        return services.list_campaigns_for(user)

    @app.delete("/campaigns/{camp_id}", dependencies=[Depends(require_api_key)])
    def delete_campaign(camp_id: str, user: str | None = Depends(current_user)):
        """Remove a campaign AND the calculations it submitted. The molecules stay in
        the corpus -- they may belong to other campaigns and datasets too."""
        try:
            if not services.can_see_campaign(camp_id, user):
                raise KeyError(camp_id)
            camp = services.campaign_summary(camp_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"campaign {camp_id} not found")
        owner = camp.get("owner")
        if not (services.is_admin(user) or (owner is not None and owner == user)):
            raise HTTPException(status_code=403,
                                detail="only the campaign's owner (or an admin) can delete it")
        return services.delete_campaign(camp_id)

    @app.get("/campaigns/live")
    def campaign_live(user: str | None = Depends(current_user)):
        """Live view of a standalone cluster campaign (the dataset-build driver):
        current job-level activity (AQP_CAMPAIGN_LIVE) + per-workflow molecule
        completion (AQP_CAMPAIGN_RESULTS). Lets a long batch show up in the web UI.
        The driver is the operator's and its rows carry SMILES, so on a per-user
        deployment it is admin only (an open shared-compute box shows everyone)."""
        if not (services.is_admin(user) or services.anonymous_compute):
            return {"active": False, "live": None, "workflows": {}}
        import json as _json
        import os as _os
        from collections import Counter

        live = None
        lp = _os.environ.get("AQP_CAMPAIGN_LIVE")
        if lp and _os.path.isfile(lp):
            try:
                live = _json.load(open(lp))
            except Exception:
                live = None
        workflows = {}
        res = {}
        rp = _os.environ.get("AQP_CAMPAIGN_RESULTS")
        if rp and _os.path.isfile(rp):
            try:
                res = _json.load(open(rp))
                done: Counter[str] = Counter()
                total: Counter[str] = Counter()
                for k, v in res.items():
                    wf = k.split("|")[-1]
                    total[wf] += 1
                    if v.get("status") == "done":
                        done[wf] += 1
                workflows = {wf: {"done": done[wf], "seen": total[wf]} for wf in total}
            except Exception:
                workflows = {}

        # Reconcile the live snapshot against the durable results checkpoint. The
        # live file is written mid-run; if the driver exits between its last write
        # and the final per-molecule aggregation, detail rows can stay stuck on
        # 'running'/'failed' for molecules that in fact completed. Results win.
        if live and isinstance(live.get("detail"), list) and res:
            _phase_wf = {"CREST": "orca_crest", "DFT": "orca_crest"}
            fixed = 0
            for row in live["detail"]:
                if row.get("status") == "done":
                    continue
                smi = row.get("smiles")
                wf = _phase_wf.get((row.get("phase") or "").upper())
                keys = ([f"{smi}|{wf}"] if wf else []) + \
                       [k for k in res if k.startswith(f"{smi}|")]
                if any(res.get(k, {}).get("status") == "done" for k in keys):
                    row["status"] = "done"
                    fixed += 1
            if fixed:
                # the run is over and everything reconciled: reflect it in the counters
                live["running"] = sum(1 for r in live["detail"]
                                      if r.get("status") == "running")

        return {"active": bool(live or workflows), "live": live, "workflows": workflows}

    @app.get("/campaigns/{cid}")
    def get_campaign(cid: str, user: str | None = Depends(current_user)):
        try:
            if not services.can_see_campaign(cid, user):
                raise KeyError(cid)
            return services.campaign_summary(cid)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"campaign {cid} not found")

    @app.post("/campaigns/{cid}/retry", dependencies=[Depends(require_api_key), Depends(require_terms)])
    def retry_campaign(cid: str, user: str | None = Depends(current_user)):
        _require_compute(user)
        try:
            if not services.can_see_campaign(cid, user):
                raise KeyError(cid)
            return services.retry_campaign(cid)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"campaign {cid} not found")

    # --- dataset browsing / query / export (Phase C) ---
    @app.get("/tags", response_model=list[str])
    def list_tags(user: str | None = Depends(current_user)):
        # scoped to what this viewer can browse, so the picker never offers a tag
        # whose molecules are all staged out of sight
        return services.list_tags(viewer=user)

    @app.delete("/tags/{tag}", dependencies=[Depends(require_api_key)])
    def delete_tag(tag: str, user: str | None = Depends(current_user)):
        """Retire a dataset label. Molecules and their calculations are untouched --
        this removes the tag, not the data. Admin only: a tag spans the shared corpus."""
        if not services.is_admin(user):
            raise HTTPException(status_code=403, detail="only an admin can retire a dataset tag")
        n = services.delete_tag(tag)
        if not n:
            raise HTTPException(status_code=404, detail=f"no molecules carry the tag {tag!r}")
        return {"deleted": tag, "molecules_untagged": n}

    @app.get("/dataset/molecules")
    def dataset_molecules(tag: str | None = None, substructure: str | None = None,
                          smiles: str | None = None, limit: int = 48,
                          cursor: str | None = None, scope: str = "public",
                          q: str | None = None, level_of_theory: str | None = None,
                          conformer_source: str | None = None,
                          user: str | None = Depends(current_user)):
        # Keyset-paginated: returns {items, next_cursor, total}. Bounded work per
        # request so this scales to the full corpus (docs/modernization/scaling.md).
        # scope=mine -> the caller also sees their own staged (private) molecules.
        viewer = user if scope == "mine" else None
        try:
            return services.browse_molecules_page(tag=tag, substructure=substructure,
                                                  smiles=smiles, limit=limit, cursor=cursor,
                                                  viewer=viewer, q=q,
                                                  level_of_theory=level_of_theory,
                                                  conformer_source=conformer_source)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/dataset/methods")
    def dataset_methods(tag: str | None = None, substructure: str | None = None,
                        smiles: str | None = None, q: str | None = None,
                        level_of_theory: str | None = None,
                        conformer_source: str | None = None, scope: str = "public",
                        user: str | None = Depends(current_user)):
        # same scope rule as /dataset/molecules, so the counts describe the grid
        viewer = user if scope == "mine" else None
        try:
            mols = services.browse_molecules(tag=tag, substructure=substructure, smiles=smiles, q=q,
                                             viewer=viewer,
                                             level_of_theory=level_of_theory,
                                             conformer_source=conformer_source)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return services.dataset_methods(mols, level_of_theory=level_of_theory,
                                        conformer_source=conformer_source)

    @app.get("/analytics/dataset", dependencies=[Depends(_feature_gate("analysis"))],
              include_in_schema=analysis_on)
    def analytics_dataset(tag: str | None = None, substructure: str | None = None,
                          smiles: str | None = None, preset: str = "all",
                          aggregation: str = "mean", corr_threshold: float = 0.95,
                          n_neighbors: int | None = None):
        # Feature analytics is only meaningful within a dataset: molecules share a
        # tag (and, ideally, a level of theory), so a descriptor is comparable
        # across the set. Refuse the whole-corpus case rather than mixing theories.
        if not (tag and tag.strip()):
            raise HTTPException(status_code=400,
                                detail="select a dataset tag -- analysis runs on one dataset, not the whole corpus")
        try:
            mols = services.browse_molecules(tag=tag, substructure=substructure, smiles=smiles)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return services.analyze_dataset(mols, preset=preset, aggregation=aggregation,
                                        corr_threshold=corr_threshold, n_neighbors=n_neighbors)

    @app.get("/analytics/substructure", dependencies=[Depends(_feature_gate("analysis"))],
              include_in_schema=analysis_on)
    def analytics_substructure(tag: str | None = None, smarts: str | None = None):
        if not (tag and tag.strip()):
            raise HTTPException(status_code=400,
                                detail="select a dataset tag -- the common substructure is found within one dataset")
        try:
            mols = services.browse_molecules(tag=tag)
            return services.substructure_features(mols, smarts=smarts)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/analytics/series", dependencies=[Depends(_feature_gate("analysis"))],
              include_in_schema=analysis_on)
    def analytics_series(tag: str | None = None, smarts: str | None = None):
        """Per-molecule atomic descriptors aligned to the shared MCS core -- the
        molecular-series difference map. Dataset-scoped like the other analytics."""
        if not (tag and tag.strip()):
            raise HTTPException(status_code=400,
                                detail="select a dataset tag -- series comparison runs within one dataset")
        try:
            mols = services.browse_molecules(tag=tag)
            return services.series_comparison(mols, smarts=smarts)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/substructure/svg", include_in_schema=False)
    def substructure_svg(smarts: str):
        if len(smarts) > MAX_SMILES_LEN:
            raise HTTPException(status_code=400,
                                detail=f"SMARTS too long ({len(smarts)} chars; limit {MAX_SMILES_LEN})")
        try:
            svg = services.substructure_svg(smarts)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return Response(content=svg, media_type="image/svg+xml")

    @app.get("/dataset/substructure")
    def dataset_substructure(tag: str | None = None, substructure: str | None = None,
                             smiles: str | None = None, q: str | None = None,
                             level_of_theory: str | None = None,
                             conformer_source: str | None = None,
                             smarts: str | None = None):
        """The dataset's common core and its per-core-atom descriptor statistics.

        This is a property OF a dataset -- which core its molecules share and what
        the descriptors do at each core position -- so it lives with the dataset
        rather than in the (currently parked) analysis area."""
        if not (tag or substructure or smiles or q):
            raise HTTPException(status_code=400,
                                detail="select a dataset first — a common core is found within one dataset")
        try:
            mols = services.browse_molecules(tag=tag, substructure=substructure, smiles=smiles, q=q,
                                             level_of_theory=level_of_theory,
                                             conformer_source=conformer_source)
            return services.substructure_features(mols, smarts=smarts,
                                                  level_of_theory=level_of_theory,
                                                  conformer_source=conformer_source)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/substructure/depiction", include_in_schema=False)
    def substructure_depiction(smarts: str):
        """Core depiction + per-atom coords, so the core picture can be clickable."""
        if len(smarts) > MAX_SMILES_LEN:
            raise HTTPException(status_code=400,
                                detail=f"SMARTS too long ({len(smarts)} chars; limit {MAX_SMILES_LEN})")
        try:
            dep = services.substructure_depiction(smarts)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if dep is None:
            raise HTTPException(status_code=404, detail="could not depict this core")
        return dep

    @app.get("/dataset/features")
    def dataset_features(tag: str | None = None, substructure: str | None = None,
                         smiles: str | None = None, preset: str = "all",
                         aggregation: str = "mean"):
        try:
            mols = services.browse_molecules(tag=tag, substructure=substructure, smiles=smiles)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return services.dataset_feature_columns(mols, preset=preset, aggregation=aggregation)

    @app.get("/export/descriptors.csv", include_in_schema=False)
    def export_descriptors(tag: str | None = None, substructure: str | None = None,
                           smiles: str | None = None, preset: str = "min_max",
                           aggregation: str = "boltzmann", q: str | None = None,
                           level_of_theory: str | None = None,
                           conformer_source: str | None = None,
                           include_core: bool = False):
        try:
            # q + method so the CSV is exactly the selection the browser showed
            mols = services.browse_molecules(tag=tag, substructure=substructure, smiles=smiles, q=q,
                                             level_of_theory=level_of_theory,
                                             conformer_source=conformer_source)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if len(mols) > MAX_EXPORT_MOLECULES:
            # Refuse rather than truncate: a silently short descriptor matrix is
            # worse than no matrix at all.
            raise HTTPException(
                status_code=400,
                detail=(f"this selection has {len(mols):,} molecules; one export is limited to "
                        f"{MAX_EXPORT_MOLECULES:,}. Narrow it with a tag or substructure filter."))
        stats: dict = {}
        columns, rows = services.export_descriptor_matrix(
            mols, preset=preset, aggregation=aggregation, include_substructure=include_core,
            level_of_theory=level_of_theory, conformer_source=conformer_source, stats=stats)
        csv_text = services.matrix_csv(columns, rows)
        fname = f"descriptors_{preset}_{aggregation}.csv"
        return Response(content=csv_text, media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{fname}"',
                                 # rows with no values: no completed run
                                 "X-AQP-Molecules-Without-Result": str(len(stats.get("skipped", [])))})

    @app.get("/export/structures.zip")
    def export_structures(tag: str | None = None, substructure: str | None = None,
                          smiles: str | None = None, q: str | None = None,
                          level_of_theory: str | None = None,
                          conformer_source: str | None = None,
                          conformers: str = "all", scope: str = "public",
                          user: str | None = Depends(current_user)):
        """The selection's 3D structures as a zip: one multi-frame XYZ per molecule
        (``conformers=all`` or ``lowest``), a manifest and a README. Same selection
        rules -- and the same run per molecule -- as the descriptor CSV."""
        if conformers not in ("all", "lowest"):
            raise HTTPException(status_code=400, detail="conformers must be 'all' or 'lowest'")
        viewer = user if scope == "mine" else None
        try:
            mols = services.browse_molecules(tag=tag, substructure=substructure, smiles=smiles, q=q,
                                             viewer=viewer, level_of_theory=level_of_theory,
                                             conformer_source=conformer_source)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if len(mols) > MAX_EXPORT_MOLECULES:
            raise HTTPException(
                status_code=400,
                detail=(f"this selection has {len(mols):,} molecules; one export is limited to "
                        f"{MAX_EXPORT_MOLECULES:,}. Narrow it with a tag or substructure filter."))
        sel = ", ".join(f"{k}={v}" for k, v in (("tag", tag), ("substructure", substructure),
                                                ("q", q), ("level_of_theory", level_of_theory),
                                                ("conformer_source", conformer_source)) if v)
        buf, stats = services.export_structures(mols, level_of_theory=level_of_theory,
                                                conformer_source=conformer_source,
                                                conformers=conformers, selection=sel)

        def chunks():
            try:
                while True:
                    block = buf.read(1 << 20)
                    if not block:
                        break
                    yield block
            finally:
                buf.close()
        stem = "_".join(x for x in (tag or "structures", conformers) if x)
        stem = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in stem)
        return StreamingResponse(chunks(), media_type="application/zip", headers={
            "Content-Disposition": f'attachment; filename="{stem}.zip"',
            "X-AQP-Molecules-Without-Result": str(len(stats["without"]))})

    @app.get("/export/outputs.zip")
    def export_outputs(tag: str | None = None, substructure: str | None = None,
                       smiles: str | None = None, q: str | None = None,
                       level_of_theory: str | None = None,
                       conformer_source: str | None = None, scope: str = "public",
                       dry_run: bool = False, user: str | None = Depends(current_user)):
        """The selection's archived engine outputs (logs, inputs, final geometries), one
        .tar.gz per molecule's run, as a zip. ``dry_run=true`` returns how much would be
        downloaded, so the UI can say so before starting."""
        viewer = user if scope == "mine" else None
        try:
            mols = services.browse_molecules(tag=tag, substructure=substructure, smiles=smiles, q=q,
                                             viewer=viewer, level_of_theory=level_of_theory,
                                             conformer_source=conformer_source)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if len(mols) > MAX_EXPORT_MOLECULES:
            raise HTTPException(
                status_code=400,
                detail=(f"this selection has {len(mols):,} molecules; one export is limited to "
                        f"{MAX_EXPORT_MOLECULES:,}. Narrow it with a tag or substructure filter."))
        plan = services.outputs_plan(mols, level_of_theory=level_of_theory,
                                     conformer_source=conformer_source)
        stored = [p for p in plan if p["outputs_bytes"]]
        total = sum(p["outputs_bytes"] for p in stored)
        summary = {"n_molecules": len(plan), "n_stored": len(stored), "bytes": total,
                   "limit_bytes": MAX_OUTPUTS_EXPORT_BYTES}
        if dry_run:
            return summary
        if not stored:
            raise HTTPException(status_code=404,
                                detail="no engine outputs are stored for this selection yet")
        if total > MAX_OUTPUTS_EXPORT_BYTES:
            raise HTTPException(
                status_code=400,
                detail=(f"this selection's outputs are {total / 1e9:.1f} GB; one download is "
                        f"limited to {MAX_OUTPUTS_EXPORT_BYTES / 1e9:.1f} GB. Narrow the selection."))
        sel = ", ".join(f"{k}={v}" for k, v in (("tag", tag), ("substructure", substructure),
                                                ("q", q), ("level_of_theory", level_of_theory),
                                                ("conformer_source", conformer_source)) if v)
        buf, _stats = services.export_outputs(plan, selection=sel)

        def chunks():
            try:
                while True:
                    block = buf.read(1 << 20)
                    if not block:
                        break
                    yield block
            finally:
                buf.close()
        stem = "".join(ch if ch.isalnum() or ch in "-_." else "_"
                       for ch in f"{tag or 'selection'}_outputs")
        return StreamingResponse(chunks(), media_type="application/zip", headers={
            "Content-Disposition": f'attachment; filename="{stem}.zip"',
            "X-AQP-Molecules-Without-Outputs": str(len(plan) - len(stored))})

    @app.get("/calculations/{calc_id}/outputs.tar.gz", include_in_schema=False)
    def get_calc_outputs(calc_id: str, user: str | None = Depends(current_user)):
        """One run's archived engine outputs."""
        _require_visible_calc(calc_id, user)
        data = services.calc_outputs(calc_id)
        if not data:
            raise HTTPException(status_code=404, detail="no engine outputs are stored for this run")
        return Response(content=data, media_type="application/gzip",
                        headers={"Content-Disposition": f'attachment; filename="{calc_id}_outputs.tar.gz"'})

    @app.get("/molecules/{inchikey}/svg", include_in_schema=False)
    def molecule_svg(inchikey: str, user: str | None = Depends(current_user)):
        try:
            mol = services.get_visible_molecule(inchikey, services.viewer_for(user))
            svg = services.molecule_svg(inchikey)
        except MoleculeNotFound:
            raise HTTPException(status_code=404, detail=f"molecule {inchikey} not found")
        # A real depiction is immutable for an inchikey -> cache it forever (fast
        # scroll). But the "structure unavailable" placeholder (a missing draw lib /
        # transient failure) must NOT be cached immutably, or a browser keeps showing
        # it after the render is fixed -> re-fetch it next load instead.
        placeholder = "structure unavailable" in svg
        cache = ("no-store" if placeholder else
                 # a staged molecule's picture must not sit in a shared cache
                 "public, max-age=31536000, immutable" if mol.get("visibility", "public") == "public"
                 else "private, max-age=3600")
        return Response(content=svg, media_type="image/svg+xml",
                        headers={"Cache-Control": cache})

    @app.get("/render/svg", include_in_schema=False)
    def render_svg(smiles: str = "", highlight: str = ""):
        """2D depiction of an arbitrary SMILES -- powers the live preview as the
        user types and the structural difference map. ``highlight`` colours atoms:
        "idx:rrggbb,idx:rrggbb" (hex). Never 500s on bad input."""
        if len(smiles) > MAX_SMILES_LEN:
            raise HTTPException(status_code=400,
                                detail=f"SMILES too long ({len(smiles)} chars; limit {MAX_SMILES_LEN})")
        highlights = None
        if highlight:
            highlights = {}
            for part in highlight.split(","):
                if ":" not in part:
                    continue
                idx, hx = part.split(":", 1)
                hx = hx.strip().lstrip("#")
                try:
                    highlights[int(idx)] = (int(hx[0:2], 16) / 255.0,
                                            int(hx[2:4], 16) / 255.0,
                                            int(hx[4:6], 16) / 255.0)
                except (ValueError, IndexError):
                    continue
        svg = services.render_smiles_svg(smiles, highlights=highlights)
        return Response(content=svg, media_type="image/svg+xml",
                        headers={"Cache-Control": "public, max-age=3600"})

    # NB: GET /calculations/{calc_id} is served earlier (via services.calculation_row,
    # which also returns level_of_theory / conformer_source); no duplicate here.

    @app.get("/calculations/{calc_id}/descriptors", include_in_schema=True)
    def get_descriptors(calc_id: str, user: str | None = Depends(current_user)):
        _require_visible_calc(calc_id, user)
        try:
            rows = services.get_descriptors(calc_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"calculation {calc_id} not found")
        return {
            "calculation": calc_id,
            "global": [r for r in rows if r["scope"] == "global"],
            "atomic": [r for r in rows if r["scope"] == "atomic"],
        }

    @app.get("/calculations/{calc_id}/depiction")
    def calc_depiction(calc_id: str, user: str | None = Depends(current_user)):
        """2D depiction + per-atom coords for the clickable-atom overlay."""
        _require_visible_calc(calc_id, user)
        try:
            dep = services.calc_depiction(calc_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"calculation {calc_id} not found")
        return dep or {"svg": None, "atoms": []}

    @app.get("/calculations/{calc_id}/conformers")
    def get_conformers(calc_id: str, user: str | None = Depends(current_user)):
        _require_visible_calc(calc_id, user)
        try:
            confs = services.conformers_with_populations(calc_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"calculation {calc_id} not found")
        return {"calculation": calc_id, "conformers": confs}

    @app.post("/calculations/{calc_id}/geometry")
    def measure_geometry(calc_id: str, req: GeometryMeasureIn, user: str | None = Depends(current_user)):
        _require_visible_calc(calc_id, user)
        try:
            results = services.measure_geometry(
                calc_id, [m.model_dump() for m in req.measurements], conformer=req.conformer)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"calculation {calc_id} not found")
        except (ValueError, IndexError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"calculation": calc_id, "measurements": results}

    @app.get("/calculations/{calc_id}/descriptors.csv", include_in_schema=False)
    def get_descriptors_csv(calc_id: str, user: str | None = Depends(current_user)):
        _require_visible_calc(calc_id, user)
        try:
            csv_text = services.descriptors_csv(calc_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"calculation {calc_id} not found")
        return Response(content=csv_text, media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{calc_id}_descriptors.csv"'})

    @app.get("/calculations/{calc_id}/manifest.json", include_in_schema=False)
    def get_calc_manifest(calc_id: str, user: str | None = Depends(current_user)):
        _require_visible_calc(calc_id, user)
        try:
            manifest = services.calculation_manifest(calc_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"calculation {calc_id} not found")
        import json
        return Response(content=json.dumps(manifest, indent=2), media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="{calc_id}_manifest.json"'})

    @app.get("/calculations/{calc_id}/conformers.xyz", include_in_schema=False)
    def get_calc_xyz(calc_id: str, user: str | None = Depends(current_user)):
        """Conformer geometries as a multi-frame XYZ -- the format QM tooling reads
        directly, and what the Molecule page offers instead of SDF."""
        _require_visible_calc(calc_id, user)
        try:
            confs = services.conformers_with_populations(calc_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"calculation {calc_id} not found")
        frames = [c["xyz"] for c in confs if c.get("xyz")]
        if not frames:
            raise HTTPException(status_code=404, detail="no conformer geometries for this calculation")
        body = "".join(f if f.endswith("\n") else f + "\n" for f in frames)
        return Response(content=body, media_type="chemical/x-xyz",
                        headers={"Content-Disposition": f'attachment; filename="{calc_id}_conformers.xyz"'})

    @app.get("/calculations/{calc_id}/conformers.sdf", include_in_schema=False)
    def get_calc_sdf(calc_id: str, user: str | None = Depends(current_user)):
        _require_visible_calc(calc_id, user)
        try:
            sdf = services.conformers_sdf(calc_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"calculation {calc_id} not found")
        if not sdf:
            raise HTTPException(status_code=404, detail="no conformer geometries for this calculation")
        return Response(content=sdf, media_type="chemical/x-mdl-sdfile",
                        headers={"Content-Disposition": f'attachment; filename="{calc_id}_conformers.sdf"'})

    # --- property prediction: train + inference ---
    @app.get("/model/targets", dependencies=[Depends(_feature_gate("predict"))],
              include_in_schema=predict_on)
    def model_targets():
        return services.list_models()

    @app.post("/model/train", dependencies=[Depends(_feature_gate("predict"))],
              include_in_schema=predict_on)
    def train_model(req: TrainIn):
        try:
            mols = services.browse_molecules(tag=req.tag, substructure=req.substructure,
                                             smiles=req.smiles)
            return services.train_dataset_model(
                mols, target=req.target, target_values=req.target_values,
                preset=req.preset, aggregation=req.aggregation,
                split=req.split, test_frac=req.test_frac, cv_folds=req.cv_folds, alpha=req.alpha)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/predict", response_model=PredictOut, dependencies=[Depends(_feature_gate("predict"))],
              include_in_schema=predict_on)
    def predict(req: PredictIn):
        try:
            mean, std, record = services.predict(req.target, req.features)
        except ModelNotFound:
            raise HTTPException(status_code=404, detail=f"no model registered for target {req.target!r}")
        except MissingFeatures as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        return PredictOut(target=req.target, mean=mean, std=std,
                          model_version=record.version, feature_source=record.feature_source)

    return app


#: module-level app for `uvicorn autoqchem_plus.api.app:app`
app = create_app()
