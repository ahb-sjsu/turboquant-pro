"""CuPy, imported on first use.

``import turboquant_pro`` loaded CuPy wherever it was installed, about 0.8 s of the
1.1 s the import took on a machine with CuPy, torch and transformers (issue #375).
The modules that can run on a GPU take CuPy from here instead: ``cp`` stands for
the ``cupy`` module and imports it the first time one of its attributes is read,
which only a GPU path does.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any

_UNSET: Any = object()
_module: Any = _UNSET


def get() -> Any:
    """The ``cupy`` module, or ``None`` where it cannot be imported."""
    global _module
    if _module is _UNSET:
        try:
            _module = importlib.import_module("cupy")
        except ImportError:
            _module = None
    return _module


def available() -> bool:
    """True when CuPy can be imported (imports it, once)."""
    return get() is not None


def is_array(x: Any) -> bool:
    """True when ``x`` is a CuPy array. Never imports CuPy: without it in
    ``sys.modules`` no CuPy array can exist."""
    cupy = sys.modules.get("cupy")
    return cupy is not None and isinstance(x, cupy.ndarray)


class _LazyCuPy:
    """Stands for the ``cupy`` module; the first attribute read imports it."""

    __slots__ = ()

    def __getattr__(self, name: str) -> Any:
        cupy = get()
        if cupy is None:
            raise ImportError(
                "this path needs CuPy, which is not installed "
                "(pip install 'turboquant-pro[gpu]')"
            )
        return getattr(cupy, name)

    def __repr__(self) -> str:
        return "<CuPy, imported on first use>"


cp: Any = _LazyCuPy()
