"""Compatibility alias; credential locations and formats are unchanged."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module(__package__.removesuffix("providers") + "core.security.credstore")
