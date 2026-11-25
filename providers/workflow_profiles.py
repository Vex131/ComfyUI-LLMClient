"""Compatibility alias; bundled profile resources remain at their original path."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module(__package__.removesuffix("providers") + "core.workflow.profiles")
