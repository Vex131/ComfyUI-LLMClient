"""Compatibility alias for the shared web-search service."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module(__package__.removesuffix("providers") + "services.websearch")
