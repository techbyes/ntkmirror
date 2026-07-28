"""Shared fixtures for the ntkmirror test suite.

The test doubles themselves live in ``tests/_toys.py`` so that test modules can
import the classes directly; this module only wires them up as fixtures.
"""
from __future__ import annotations

import sys
import types

import pytest
import torch
from _toys import (
    FAKE_EMBED_DIM,
    TOY_HIDDEN,
    TOY_LAYERS,
    TOY_VOCAB,
    FakeSentenceTransformer,
    ToyCausalLM,
    ToyTokenizer,
)

from ntkmirror.controller import SignedLogMaskState
from ntkmirror.data import Example

__all__ = ["FAKE_EMBED_DIM", "TOY_HIDDEN", "TOY_LAYERS", "TOY_VOCAB"]


@pytest.fixture
def toy_model() -> ToyCausalLM:
    return ToyCausalLM()


@pytest.fixture
def toy_tokenizer() -> ToyTokenizer:
    return ToyTokenizer()


@pytest.fixture
def toy_examples() -> list[Example]:
    return [
        Example("ab", "cd"),
        Example("ef", "gh"),
        Example("ij", "kl"),
        Example("mn", "op"),
    ]


@pytest.fixture
def make_state():
    """Factory for ``SignedLogMaskState`` sized to the toy model."""

    def _factory(**kwargs):
        base = {
            "layer_path": "model.layers",
            "n_layers": TOY_LAYERS,
            "hidden_size": TOY_HIDDEN,
            "layer_indices": torch.tensor([0, 1], dtype=torch.long),
            "channel_indices": torch.tensor([1, 2], dtype=torch.long),
            "raw": torch.tensor([0.2, -0.3], dtype=torch.float32),
            "max_log_gate": 0.1,
            "model_name": "toy-model",
            "model_revision": "rev-1",
            "tokenizer_name": "toy-tokenizer",
            "tokenizer_revision": "tok-rev-1",
        }
        base.update(kwargs)
        return SignedLogMaskState(**base)

    return _factory


@pytest.fixture
def fake_sentence_transformers(monkeypatch):
    """Install a fake ``sentence_transformers`` module for the test duration."""
    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return module


@pytest.fixture
def no_sentence_transformers(monkeypatch):
    """Force the optional embedding dependency to look absent."""
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
