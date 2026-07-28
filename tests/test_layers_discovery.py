"""Tests for ntkmirror.layers: decoder-stack discovery and layer specs.

``find_decoder_layers`` is what makes the package work across model families,
and ``parse_layers`` is the user-facing ``--layers`` spec. Both are cheap to
test exhaustively and both are load-bearing for every other feature.
"""
from __future__ import annotations

import pytest
from torch import nn

from ntkmirror.layers import find_decoder_layers, infer_hidden_size, parse_layers


def _stack(n=3, width=4):
    return nn.ModuleList([nn.Linear(width, width) for _ in range(n)])


def _wrap(path: str, layers: nn.ModuleList) -> nn.Module:
    """Build a module exposing ``layers`` at a dotted attribute path."""
    root = nn.Module()
    parts = path.split(".")
    cur = root
    for part in parts[:-1]:
        child = nn.Module()
        setattr(cur, part, child)
        cur = child
    setattr(cur, parts[-1], layers)
    return root


# --------------------------------------------------------------------------
# find_decoder_layers
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "model.layers",          # Llama, Mistral, Qwen2/Qwen2.5
        "model.decoder.layers",  # OPT/BART-style
        "transformer.h",         # GPT-2
        "gpt_neox.layers",       # GPT-NeoX/Pythia
        "decoder.layers",        # some encoder-decoder decoders
    ],
)
def test_finds_each_known_architecture_path(path):
    model = _wrap(path, _stack(3))
    found_path, layers = find_decoder_layers(model)
    assert found_path == path
    assert len(layers) == 3


def test_known_paths_take_priority_over_a_larger_stack():
    model = _wrap("model.layers", _stack(2))
    model.other = _stack(9)
    found_path, layers = find_decoder_layers(model)
    assert found_path == "model.layers"
    assert len(layers) == 2


def test_earlier_known_path_wins_over_later_one():
    model = _wrap("model.layers", _stack(2))
    model.transformer = nn.Module()
    model.transformer.h = _stack(5)
    assert find_decoder_layers(model)[0] == "model.layers"


def test_falls_back_to_largest_module_list():
    model = nn.Module()
    model.blocks = _stack(2)
    model.deeper = _stack(6)
    found_path, layers = find_decoder_layers(model)
    assert found_path == "deeper"
    assert len(layers) == 6


def test_empty_module_list_at_known_path_is_skipped():
    model = _wrap("model.layers", nn.ModuleList([]))
    model.blocks = _stack(4)
    found_path, _ = find_decoder_layers(model)
    assert found_path == "blocks"


def test_raises_when_no_stack_exists():
    model = nn.Module()
    model.dense = nn.Linear(4, 4)
    with pytest.raises(ValueError, match="could not locate decoder layers"):
        find_decoder_layers(model)


def test_single_element_fallback_stack_is_rejected():
    # The fallback requires len > 1 to avoid latching onto an unrelated
    # one-element ModuleList.
    model = nn.Module()
    model.blocks = _stack(1)
    with pytest.raises(ValueError, match="could not locate decoder layers"):
        find_decoder_layers(model)


def test_plain_list_at_known_path_is_accepted():
    model = nn.Module()
    model.model = nn.Module()
    object.__setattr__(model.model, "layers", [nn.Linear(4, 4), nn.Linear(4, 4)])
    found_path, layers = find_decoder_layers(model)
    assert found_path == "model.layers"
    assert len(layers) == 2


# --------------------------------------------------------------------------
# infer_hidden_size
# --------------------------------------------------------------------------


class _Cfg:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def _model_with_config(**cfg_kwargs):
    model = nn.Module()
    model.config = _Cfg(**cfg_kwargs)
    model.emb = nn.Embedding(8, 11)
    model.get_input_embeddings = lambda: model.emb
    return model


@pytest.mark.parametrize(
    "field",
    ["hidden_size", "n_embd", "d_model", "word_embed_proj_dim"],
)
def test_infer_hidden_size_from_each_config_field(field):
    model = _model_with_config(**{field: 7})
    assert infer_hidden_size(model) == 7


def test_config_field_priority_prefers_hidden_size():
    model = _model_with_config(hidden_size=5, n_embd=9, d_model=13)
    assert infer_hidden_size(model) == 5


def test_non_positive_config_value_is_skipped():
    model = _model_with_config(hidden_size=0, d_model=6)
    assert infer_hidden_size(model) == 6


def test_falls_back_to_embedding_dim_without_config():
    model = nn.Module()
    model.emb = nn.Embedding(8, 11)
    model.get_input_embeddings = lambda: model.emb
    assert infer_hidden_size(model) == 11


def test_falls_back_to_embedding_dim_when_config_has_no_size():
    model = _model_with_config(unrelated=3)
    assert infer_hidden_size(model) == 11


def test_raises_when_hidden_size_is_undiscoverable():
    model = nn.Module()
    model.get_input_embeddings = lambda: nn.Linear(4, 4)
    with pytest.raises(ValueError, match="could not infer hidden size"):
        infer_hidden_size(model)


# --------------------------------------------------------------------------
# parse_layers
# --------------------------------------------------------------------------


def test_parse_all():
    assert parse_layers("all", 4) == [0, 1, 2, 3]


def test_parse_last():
    assert parse_layers("last", 4) == [3]


def test_parse_last_n():
    assert parse_layers("last:2", 5) == [3, 4]


def test_parse_last_n_larger_than_stack_clamps():
    assert parse_layers("last:99", 3) == [0, 1, 2]


def test_parse_last_n_requires_positive():
    with pytest.raises(ValueError, match="last:N requires N>0"):
        parse_layers("last:0", 4)


def test_parse_explicit_indices():
    assert parse_layers("0,2", 4) == [0, 2]


def test_parse_negative_indices_wrap():
    assert parse_layers("-1,-2", 4) == [2, 3]


def test_parse_deduplicates_and_sorts():
    assert parse_layers("3,1,1,-1", 4) == [1, 3]


def test_parse_is_case_and_whitespace_insensitive():
    assert parse_layers("  ALL  ", 3) == [0, 1, 2]
    assert parse_layers(" 1 , 0 ", 3) == [0, 1]


def test_parse_rejects_out_of_range_index():
    with pytest.raises(ValueError, match=r"outside \[0, 4\)"):
        parse_layers("4", 4)


def test_parse_rejects_negative_index_below_stack():
    with pytest.raises(ValueError, match=r"outside \[0, 3\)"):
        parse_layers("-4", 3)


def test_parse_rejects_non_integer():
    with pytest.raises(ValueError):
        parse_layers("first", 4)


def test_parse_rejects_empty_spec():
    with pytest.raises(ValueError):
        parse_layers("", 4)
