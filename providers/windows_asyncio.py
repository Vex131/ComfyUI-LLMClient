"""Compatibility alias for platform-specific initialization."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module(__package__.removesuffix("providers") + "services.platform")
