"""Compatibility alias; asset indexing is a shared service, not a node."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module(__package__.removesuffix("nodes") + "services.assets")
