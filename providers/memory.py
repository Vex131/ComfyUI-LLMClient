"""Compatibility alias preserving existing imports and module state."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module(__package__.removesuffix("providers") + "core.memory")
