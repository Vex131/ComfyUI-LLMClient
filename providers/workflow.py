"""Compatibility alias for read-only workflow graph analysis."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module(__package__.removesuffix("providers") + "core.workflow.workflow")
