"""Beta demo app: the API wired to REAL compute on Hoffman2 (SGE) + a toy model.

Run locally (never touches the live DB; compute goes to Hoffman2 over SSH):

    PYTHONPATH=src python -m uvicorn autoqchem_plus.api.demo:app --port 8000
    # open http://127.0.0.1:8000

Override the cluster via env: AQP_HOFFMAN2_HOST, AQP_HOFFMAN2_SCRATCH.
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


def build_demo_services() -> Services:
    host = os.environ.get("AQP_HOFFMAN2_HOST", "hoffman2")
    scratch = os.environ.get("AQP_HOFFMAN2_SCRATCH", "/u/scratch/m/maertens/aqp_runs")

    # Hoffman2-specific invocation: ORCA must be called by full path; Gaussian
    # runs via the g16 module. Modules loaded per engine on the cluster.
    orca_bin = os.environ.get("AQP_ORCA_BIN", "/u/local/apps/orca/6.0.0/openmpi-4.1.6/orca")
    crest_bin = os.environ.get("AQP_CREST_BIN", "/u/home/m/maertens/bin/crest/crest")
    # crest loads the xtb module (its backend); others load their own module
    module_map = {"xtb": "xtb/6.4.1", "orca": "orca/6.0.0",
                  "gaussian": "gaussian/g16c02_avx", "crest": "xtb/6.4.1"}
    executor = SGEExecutor(SSHRemote(host), scratch, module_map=module_map,
                           walltime="00:30:00", mem="8G")
    engines = {
        "xtb": XTBEngine(),
        "orca": ORCAEngine(binary=orca_bin),
        "gaussian": GaussianEngine(),          # PBE1PBE/6-31G(d) single point
        "crest": CRESTEngine(binary=crest_bin),  # GFN2-xTB conformer search
    }
    services = Services(known_engines=("xtb", "orca", "gaussian", "crest"),
                        executor=executor, engines=engines)

    # a toy property model so the /predict panel is live (mean + uncertainty)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 2))
    y = X @ np.array([1.3, -0.7]) + 0.05 * rng.normal(size=80)
    model = BootstrapEnsembleRegressor(n_estimators=30, alpha=0.1, seed=0).fit(X, y)
    fnames = ["homo_lumo_gap_eV", "dipole"]
    services.register_model(
        "reactivity", model, fnames,
        ModelRecord("reactivity:demo", 1, "reactivity", "dft", fnames, "demo"),
    )
    return services


app = create_app(build_demo_services())
