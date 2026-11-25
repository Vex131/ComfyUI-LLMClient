"""Compatibility alias for the HTTP API; import once during extension on_load."""
import sys
from .api import routes

sys.modules[__name__] = routes
