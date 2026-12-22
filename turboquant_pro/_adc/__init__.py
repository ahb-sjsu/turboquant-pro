"""Optional AVX2 ADC fast-scan kernel (C++/pybind11).

The kernel is an optional accelerator: if it is not compiled, :class:`ADCIndex`
falls back to a correct (slower) numpy implementation. No wheel ships it yet:
build it with::

    pip install turboquant-pro[fast]   # pybind11, the build's one dependency
    python -m turboquant_pro._adc      # compiles the kernel in place

which compiles ``adc_scan.cpp`` (shipped beside this module) into a
``adc_scan`` extension next to it. Requires g++ (or ``$CXX``) with C++17 and
OpenMP; MSVC and Apple clang are not supported by this build yet.
``-march=native`` enables the AVX2 ``pshufb`` path on the building machine;
otherwise the scalar path is used automatically.

The built file lives in the package directory, outside pip's record, so it can
survive an upgrade. :func:`load` therefore refuses a kernel whose ``VERSION`` is
not this release's :data:`KERNEL_VERSION`, and a search that falls back to numpy
warns once per process and reason (:class:`KernelFallbackWarning`).
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import sysconfig
import warnings

_HERE = os.path.dirname(os.path.abspath(__file__))

#: ``adc_scan.cpp``'s ``m.attr("VERSION")``: bump both together.
KERNEL_VERSION = 4


class KernelFallbackWarning(RuntimeWarning):
    """A search asked for the compiled kernel ran on the numpy reference."""


_load_reason: str | None = None
_warned: set = set()


def load():
    """Return the compiled kernel module, or ``None`` if it is missing, fails to
    import, or was built from another version of the source (see
    :func:`unavailable_reason`)."""
    global _load_reason
    name = f"{__name__}.adc_scan"
    if name not in sys.modules:
        try:
            built = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            built = False
        if not built:
            _load_reason = (
                "no compiled kernel is built (python -m turboquant_pro._adc builds it)"
            )
            return None
    try:
        from . import adc_scan  # type: ignore
    except Exception as e:  # a build for another Python, a broken file
        _load_reason = f"the compiled kernel failed to import ({type(e).__name__}: {e})"
        return None
    version = getattr(adc_scan, "VERSION", None)
    if version != KERNEL_VERSION:
        _load_reason = (
            f"the compiled kernel at {getattr(adc_scan, '__file__', _HERE)} is "
            f"version {version}; this release needs version {KERNEL_VERSION} "
            "(rebuild it with python -m turboquant_pro._adc)"
        )
        return None
    _load_reason = None
    return adc_scan


def unavailable_reason() -> str | None:
    """Why the last :func:`load` returned ``None``; ``None`` if it succeeded."""
    return _load_reason


def warn_fallback(reason: str) -> None:
    """Warn, once per process and ``reason``, that a search ran on numpy."""
    if reason in _warned:
        return
    _warned.add(reason)
    warnings.warn(
        f"turboquant-pro: search used the numpy reference scorer, not the compiled "
        f"kernel: {reason}",
        KernelFallbackWarning,
        stacklevel=3,
    )


def is_available() -> bool:
    return load() is not None


def build(verbose: bool = True) -> str:
    """Compile the kernel into this package directory. Returns the output path."""
    src = os.path.join(_HERE, "adc_scan.cpp")
    if not os.path.exists(src):
        raise FileNotFoundError(f"kernel source not found: {src}")
    ext = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out = os.path.join(_HERE, f"adc_scan{ext}")
    try:
        import pybind11

        inc = [pybind11.get_include()]
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "pybind11 is required to build the kernel: pip install turboquant-pro[fast]"
        ) from e
    py_inc = sysconfig.get_path("include")
    cmd = [
        os.environ.get("CXX", "g++"),
        "-O3",
        "-march=native",
        "-fopenmp",
        "-shared",
        "-fPIC",
        "-std=c++17",
        f"-I{py_inc}",
    ]
    cmd += [f"-I{i}" for i in inc]
    cmd += [src, "-o", out]
    if verbose:
        print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    return out


if __name__ == "__main__":
    path = build()
    print(f"built {path}")
    print(
        "available" if is_available() else "build succeeded but import failed",
        file=sys.stderr,
    )
