"""Completed-inference contracts, distinct from native request counters."""
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class CompletedInputContract:
    version: str
    visual_expansion: bool
    includes_cached: bool
    occupied_field: str
    cached_field: str
    serving_identity: str
    limitations: tuple[str, ...]
    normalize: Callable
