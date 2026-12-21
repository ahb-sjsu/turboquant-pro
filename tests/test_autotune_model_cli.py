"""The model-analysis command runs no code shipped with a model unless asked."""

from __future__ import annotations

import sys
import types

import pytest

import turboquant_pro.model_compress  # noqa: F401  (import it before torch is faked)
from turboquant_pro import autotune


class _Stop(Exception):
    pass


def _load_kwargs(monkeypatch, argv):
    seen = {}

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(name, **kw):
            seen.update(kw)
            raise _Stop

    transformers = types.ModuleType("transformers")
    transformers.AutoModelForCausalLM = FakeAutoModel
    torch = types.ModuleType("torch")
    torch.float16 = "float16"
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(sys, "argv", ["turboquant-pro", *argv])
    with pytest.raises(_Stop):
        autotune.main_model()
    return seen


def test_remote_code_is_off_by_default(monkeypatch):
    assert (
        _load_kwargs(monkeypatch, ["--model", "some/model"])["trust_remote_code"]
        is False
    )


def test_remote_code_is_an_explicit_opt_in(monkeypatch):
    kw = _load_kwargs(monkeypatch, ["--model", "some/model", "--trust-remote-code"])
    assert kw["trust_remote_code"] is True
