"""Compatibility alias for the shared document retrieval service."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module(__package__.removesuffix("providers") + "services.documents")
