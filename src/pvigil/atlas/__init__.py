"""HTTP client for the PVAtlas evidence service.

PVigil talks to PVAtlas over HTTP only. This client is vendored so that PVigil
has no import-time dependency on the PVAtlas repository; the canonical copy
lives there (the PVAtlas repository). Point it at a running server with
PVATLAS_BASE_URL.
"""

from .client import PVAtlasClient

__all__ = ["PVAtlasClient"]
