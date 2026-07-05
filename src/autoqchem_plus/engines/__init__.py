"""QM/MLIP engines as strategy plug-ins.

Each engine builds a job (``build_jobspec``) and parses its output (``parse``);
``run_engine`` submits the job to any ``autoqchem_plus.execute`` executor and
returns a normalized ``EngineOutput``.

    >>> from autoqchem_plus.engines import XTBEngine, run_engine
    >>> from autoqchem_plus.execute import LocalExecutor
    >>> out = run_engine(XTBEngine(), "mol.xyz", "work/", LocalExecutor(), gfn=2)
    >>> out.energy_h
"""
from .base import Engine, EngineOutput, run_engine
from .crest import CRESTEngine
from .gaussian import GaussianEngine, level_of_theory
from .inputs import generate_conformers, parse_xyz_conformers, read_xyz, smiles_to_xyz
from .mlip import MLIPEngine
from .orca import ORCAEngine
from .xtb import XTBEngine

__all__ = [
    "Engine", "EngineOutput", "run_engine",
    "XTBEngine", "ORCAEngine", "CRESTEngine", "GaussianEngine", "MLIPEngine",
    "smiles_to_xyz", "generate_conformers", "read_xyz", "parse_xyz_conformers",
    "level_of_theory",
]
