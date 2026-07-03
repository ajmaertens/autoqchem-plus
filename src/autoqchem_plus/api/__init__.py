"""Auto-QChem+ HTTP API (FastAPI) -- one interface over the whole platform.

    from autoqchem_plus.api import create_app, Services
    app = create_app()            # or create_app(Services(api_key="..."))

Requires the optional web extra: ``pip install fastapi uvicorn``.
"""
from .services import Services

__all__ = ["Services", "create_app"]


def create_app(services=None):
    """Lazy factory so importing this package doesn't hard-require FastAPI."""
    from .app import create_app as _create_app

    return _create_app(services)
