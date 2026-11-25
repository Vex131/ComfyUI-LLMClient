"""Compatibility alias for the agent execution engine."""
import importlib
import sys

_root = __package__.rpartition(".")[0]
_engine = importlib.import_module((_root + "." if _root else "") + "core.agent.engine")
sys.modules[__name__] = _engine
