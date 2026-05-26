"""VRTY v1.0 - deterministic LLM output quality scoring.

Public surface:

    >>> from vrty import score
    >>> result = score("What is the capital of France?", "Paris is the capital.")
    >>> result.composite
    0.79...
    >>> result.to_dict()["weights"]
    {'relevance': 0.35, 'coherence': 0.2, 'completeness': 0.3, 'conciseness': 0.15}
"""

from vrty._version import __version__
from vrty.composite import VrtyScore, score

__all__ = ["__version__", "VrtyScore", "score"]
