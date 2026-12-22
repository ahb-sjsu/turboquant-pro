# TurboQuant Pro: Open-source TurboQuant for LLM KV cache compression
# Copyright (c) 2026 Andrew H. Bond
# MIT License

"""Entry points by group on every supported Python.

``importlib.metadata.entry_points(group=...)`` is Python 3.10+. On 3.9 the call
raises TypeError, and the plugin, consumer and read-operator discovery caught it
and found nothing, silently in one case (issue #376). On 3.9 ``entry_points()``
takes no arguments and returns a dict of group to entry points.
"""

from __future__ import annotations

from importlib import metadata


def select(group: str) -> list:
    """The installed entry points in ``group``."""
    try:
        return list(metadata.entry_points(group=group))
    except TypeError:  # Python 3.9
        return list(metadata.entry_points().get(group, ()))
