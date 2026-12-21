"""Lavett: local, source-exact memory and context for AI work.

``from lavett import Lavett`` opens a workspace's memory (see :mod:`lavett.api`).
"""

__version__ = "0.2.0"

__all__ = ["Lavett", "LavettMemory", "__version__"]


def __getattr__(name: str):
    if name in ("Lavett", "LavettMemory"):
        from lavett import api

        return getattr(api, name)
    raise AttributeError(name)
