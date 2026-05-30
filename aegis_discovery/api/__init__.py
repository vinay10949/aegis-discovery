"""API package: FastAPI routes and CLI entrypoint.

Re-exports the FastAPI app for convenience::

    from aegis_discovery.api import app
"""

from aegis_discovery.api.app import app

__all__ = ["app"]
