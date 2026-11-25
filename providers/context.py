"""Compatibility alias; context management lives in core."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module(__package__.removesuffix("providers") + "core.context")
