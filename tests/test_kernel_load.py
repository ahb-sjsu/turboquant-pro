"""Issue #374: a stale kernel is refused; a numpy fallback warns once."""

from __future__ import annotations

import sys
import types
import warnings

import numpy as np
import pytest

from turboquant_pro import _adc


@pytest.fixture
def fake_kernel(monkeypatch):
    """Put a stand-in ``adc_scan`` module where ``load`` imports it from."""

    def install(version):
        mod = types.ModuleType("turboquant_pro._adc.adc_scan")
        mod.VERSION = version
        mod.__file__ = "/somewhere/adc_scan.so"
        monkeypatch.setitem(sys.modules, "turboquant_pro._adc.adc_scan", mod)
        monkeypatch.setattr(_adc, "adc_scan", mod, raising=False)
        return mod

    return install


def test_a_kernel_from_another_release_is_refused(fake_kernel):
    fake_kernel(_adc.KERNEL_VERSION - 1)
    assert _adc.load() is None
    reason = _adc.unavailable_reason()
    assert f"version {_adc.KERNEL_VERSION - 1}" in reason and "rebuild" in reason


def test_a_missing_kernel_is_called_missing(monkeypatch):
    import importlib.util

    monkeypatch.delitem(sys.modules, "turboquant_pro._adc.adc_scan", raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert _adc.load() is None
    assert _adc.unavailable_reason().startswith("no compiled kernel is built")


def test_the_matching_kernel_loads(fake_kernel):
    mod = fake_kernel(_adc.KERNEL_VERSION)
    assert _adc.load() is mod
    assert _adc.unavailable_reason() is None


def test_the_fallback_warns_once_per_reason(monkeypatch):
    monkeypatch.setattr(_adc, "_warned", set())
    with pytest.warns(_adc.KernelFallbackWarning, match="numpy reference"):
        _adc.warn_fallback("reason A")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _adc.warn_fallback("reason A")  # silent the second time
    with pytest.warns(_adc.KernelFallbackWarning):
        _adc.warn_fallback("reason B")


def test_a_search_without_the_kernel_says_so(monkeypatch):
    from turboquant_pro.index import TQEIndex

    monkeypatch.setattr(_adc, "load", lambda: None)
    monkeypatch.setattr(_adc, "_load_reason", "no compiled kernel is built (test)")
    monkeypatch.setattr(_adc, "_warned", set())
    x = np.random.default_rng(0).standard_normal((200, 32)).astype(np.float32)
    idx = TQEIndex.create(x, bits=4)
    with pytest.warns(_adc.KernelFallbackWarning, match=r"built \(test\)"):
        idx.search(x[:3], k=5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        idx.search(x[:3], k=5, mode="exact")  # asked for the reference: no warning
