"""Tests for ntkmirror.runtime, the serving-oriented controller wrapper.

PyTorch forward hooks are model-global, so this layer exists to make
per-request controller application safe: validate identity, serialise
application, and always remove hooks in a ``finally`` block. The
highest-severity failure mode it guards against is one request's controller
leaking into another request.
"""
from __future__ import annotations

import dataclasses
import math
import threading
from pathlib import Path

import pytest
import torch
from _toys import TOY_HIDDEN, TOY_LAYERS

from ntkmirror.controller import SignedLogMaskState
from ntkmirror.data import Example
from ntkmirror.runtime import ControllerRuntime, RuntimePolicy


@pytest.fixture
def runtime(toy_model, toy_tokenizer):
    return ControllerRuntime(toy_model, toy_tokenizer)


# --------------------------------------------------------------------------
# policy defaults
# --------------------------------------------------------------------------


def test_policy_defaults():
    p = RuntimePolicy()
    assert p.require_model_identity is True
    assert p.allow_unknown_identity is True
    assert p.max_controllers == 4
    assert p.max_gates is None
    assert p.serialize_requests is True


def test_policy_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        RuntimePolicy().max_controllers = 9


def test_runtime_discovers_geometry_and_identity(runtime):
    assert runtime.layer_path == "model.layers"
    assert len(runtime.decoder_layers) == TOY_LAYERS
    assert runtime.hidden_size == TOY_HIDDEN
    assert runtime.model_name == "toy-model"
    assert runtime.model_revision == "rev-1"
    assert runtime.tokenizer_name == "toy-tokenizer"
    assert runtime.tokenizer_revision == "tok-rev-1"


def test_runtime_without_tokenizer_has_no_tokenizer_identity(toy_model):
    rt = ControllerRuntime(toy_model)
    assert rt.tokenizer_name is None
    assert rt.tokenizer_revision is None


def test_explicit_identity_overrides(toy_model, toy_tokenizer):
    rt = ControllerRuntime(toy_model, toy_tokenizer, model_name="mine", tokenizer_revision="tr9")
    assert rt.model_name == "mine"
    assert rt.tokenizer_revision == "tr9"


# --------------------------------------------------------------------------
# validate_state
# --------------------------------------------------------------------------


def test_validate_accepts_a_matching_state(runtime, make_state):
    runtime.validate_state(make_state())


def test_validate_rejects_layer_path_mismatch(runtime, make_state):
    with pytest.raises(ValueError, match="layer_path"):
        runtime.validate_state(make_state(layer_path="transformer.h"))


def test_validate_rejects_layer_count_mismatch(runtime, make_state):
    with pytest.raises(ValueError, match="layers, runtime has"):
        runtime.validate_state(make_state(n_layers=TOY_LAYERS + 1))


def test_validate_rejects_hidden_size_mismatch(runtime, make_state):
    with pytest.raises(ValueError, match="hidden_size"):
        runtime.validate_state(make_state(hidden_size=TOY_HIDDEN * 2, channel_indices=torch.tensor([1, 2])))


@pytest.mark.parametrize(
    "field,value,pattern",
    [
        ("model_name", "other", "model_name"),
        ("model_revision", "other", "model_revision"),
        ("tokenizer_name", "other", "tokenizer_name"),
        ("tokenizer_revision", "other", "tokenizer_revision"),
    ],
)
def test_validate_rejects_identity_mismatch(runtime, make_state, field, value, pattern):
    with pytest.raises(ValueError, match=pattern):
        runtime.validate_state(make_state(**{field: value}))


def test_unknown_identity_is_allowed_by_default(runtime, make_state):
    runtime.validate_state(make_state(model_revision=None))


def test_unknown_identity_can_be_forbidden(toy_model, toy_tokenizer, make_state):
    rt = ControllerRuntime(
        toy_model,
        toy_tokenizer,
        policy=RuntimePolicy(require_model_identity=True, allow_unknown_identity=False),
    )
    with pytest.raises(ValueError, match="policy requires exact identity"):
        rt.validate_state(make_state(model_revision=None))


def test_identity_checks_can_be_disabled_entirely(toy_model, toy_tokenizer, make_state):
    rt = ControllerRuntime(toy_model, toy_tokenizer, policy=RuntimePolicy(require_model_identity=False))
    rt.validate_state(make_state(model_name="totally-different"))


def test_max_gates_policy_is_enforced(toy_model, toy_tokenizer, make_state):
    rt = ControllerRuntime(toy_model, toy_tokenizer, policy=RuntimePolicy(max_gates=1))
    with pytest.raises(ValueError, match="exceeding max_gates"):
        rt.validate_state(make_state())


# --------------------------------------------------------------------------
# load_state
# --------------------------------------------------------------------------


def test_load_state_accepts_an_in_memory_state(runtime, make_state):
    state = make_state()
    assert runtime.load_state(state) is state


def test_load_state_reads_from_disk(runtime, make_state, tmp_path: Path):
    path = tmp_path / "c.pt"
    make_state().save(path)
    loaded = runtime.load_state(path)
    assert isinstance(loaded, SignedLogMaskState)
    assert loaded.n_gates == 2


def test_load_state_validates_on_read(runtime, make_state, tmp_path: Path):
    path = tmp_path / "c.pt"
    make_state(model_name="wrong").save(path)
    with pytest.raises(ValueError, match="model_name"):
        runtime.load_state(path)


# --------------------------------------------------------------------------
# compose
# --------------------------------------------------------------------------


def test_compose_requires_at_least_one_controller(runtime):
    with pytest.raises(ValueError, match="at least one controller is required"):
        runtime.compose([])


def test_compose_enforces_max_controllers(toy_model, toy_tokenizer, make_state):
    rt = ControllerRuntime(toy_model, toy_tokenizer, policy=RuntimePolicy(max_controllers=1))
    a = make_state(layer_indices=torch.tensor([0]), channel_indices=torch.tensor([0]), raw=torch.tensor([0.1]))
    b = make_state(layer_indices=torch.tensor([1]), channel_indices=torch.tensor([1]), raw=torch.tensor([0.1]))
    with pytest.raises(ValueError, match="at most 1 controllers"):
        rt.compose([a, b])


def test_compose_adds_signed_log_gates(runtime, make_state):
    a = make_state(layer_indices=torch.tensor([0]), channel_indices=torch.tensor([0]), raw=torch.tensor([0.5]))
    b = make_state(layer_indices=torch.tensor([1]), channel_indices=torch.tensor([1]), raw=torch.tensor([0.5]))
    composed = runtime.compose([a, b])
    assert composed.n_gates == 2


def test_compose_forwards_weights_and_budget(runtime, make_state):
    a = make_state(layer_indices=torch.tensor([0]), channel_indices=torch.tensor([0]), raw=torch.tensor([1.0]))
    composed = runtime.compose([a], weights=[0.5], max_log_gate=0.2)
    assert composed.max_log_gate == pytest.approx(0.2)


# --------------------------------------------------------------------------
# apply
# --------------------------------------------------------------------------


def _hook_count(model):
    return sum(
        len(layer._forward_hooks) + len(layer._forward_pre_hooks) for layer in model.model.layers
    )


def test_apply_attaches_and_removes_hooks(runtime, make_state):
    assert _hook_count(runtime.model) == 0
    with runtime.apply(make_state()) as module:
        assert module.is_attached
        assert _hook_count(runtime.model) == 2
    assert _hook_count(runtime.model) == 0


def test_apply_removes_hooks_after_an_exception(runtime, make_state):
    with pytest.raises(RuntimeError, match="boom"), runtime.apply(make_state()):
        raise RuntimeError("boom")
    assert _hook_count(runtime.model) == 0


def test_apply_accepts_a_path(runtime, make_state, tmp_path: Path):
    path = tmp_path / "c.pt"
    make_state().save(path)
    with runtime.apply(path) as module:
        assert module.is_attached
    assert _hook_count(runtime.model) == 0


def test_apply_accepts_a_sequence_and_composes(runtime, make_state):
    a = make_state(layer_indices=torch.tensor([0]), channel_indices=torch.tensor([0]), raw=torch.tensor([0.5]))
    b = make_state(layer_indices=torch.tensor([1]), channel_indices=torch.tensor([1]), raw=torch.tensor([0.5]))
    with runtime.apply([a, b]) as module:
        assert module.raw.numel() == 2
    assert _hook_count(runtime.model) == 0


def test_apply_uses_the_saved_hook_site(runtime, make_state):
    with runtime.apply(make_state(hook_site="layer_input")):
        pre = sum(len(layer._forward_pre_hooks) for layer in runtime.model.model.layers)
        post = sum(len(layer._forward_hooks) for layer in runtime.model.model.layers)
        assert pre == 2
        assert post == 0


def test_apply_changes_the_forward_pass(runtime, make_state):
    batch = torch.tensor([[2, 3, 4]])
    base = runtime.model(input_ids=batch).logits.detach().clone()
    with runtime.apply(make_state(raw=torch.tensor([5.0, -5.0]))):
        gated = runtime.model(input_ids=batch).logits.detach().clone()
    assert not torch.allclose(base, gated)


def test_apply_is_reentrant_safe_across_sequential_requests(runtime, make_state):
    for _ in range(3):
        with runtime.apply(make_state()):
            pass
        assert _hook_count(runtime.model) == 0


def test_serialisation_can_be_disabled(toy_model, toy_tokenizer, make_state):
    rt = ControllerRuntime(toy_model, toy_tokenizer, policy=RuntimePolicy(serialize_requests=False))
    with rt.apply(make_state()):
        assert _hook_count(rt.model) == 2
    assert _hook_count(rt.model) == 0


def test_serialised_requests_do_not_deadlock_across_threads(runtime, make_state):
    errors: list[Exception] = []

    def worker():
        try:
            for _ in range(5):
                with runtime.apply(make_state()):
                    runtime.model(input_ids=torch.tensor([[2, 3]]))
        except Exception as exc:  # noqa: BLE001 - surfaced through the errors list
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in threads)
    assert errors == []
    assert _hook_count(runtime.model) == 0


# --------------------------------------------------------------------------
# generate
# --------------------------------------------------------------------------


def test_generate_requires_a_tokenizer(toy_model, make_state):
    rt = ControllerRuntime(toy_model)
    with pytest.raises(ValueError, match="requires a tokenizer"):
        rt.generate("ab", make_state())


def test_generate_returns_text_and_cleans_up(runtime, make_state):
    out = runtime.generate("ab", make_state(), max_new_tokens=3)
    assert isinstance(out, str)
    assert _hook_count(runtime.model) == 0


def test_generate_new_text_only_is_shorter(runtime, make_state):
    full = runtime.generate("abcd", make_state(), max_new_tokens=3, return_full_text=True)
    new_only = runtime.generate("abcd", make_state(), max_new_tokens=3, return_full_text=False)
    assert len(new_only) < len(full)


def test_generate_accepts_a_controller_sequence(runtime, make_state):
    a = make_state(layer_indices=torch.tensor([0]), channel_indices=torch.tensor([0]), raw=torch.tensor([0.5]))
    b = make_state(layer_indices=torch.tensor([1]), channel_indices=torch.tensor([1]), raw=torch.tensor([0.5]))
    assert isinstance(runtime.generate("ab", [a, b], max_new_tokens=2), str)


# --------------------------------------------------------------------------
# evaluate_nll
# --------------------------------------------------------------------------


def test_evaluate_nll_requires_a_tokenizer(toy_model, make_state):
    rt = ControllerRuntime(toy_model)
    with pytest.raises(ValueError, match="requires a tokenizer"):
        rt.evaluate_nll([Example("ab", "cd")], make_state())


def test_evaluate_nll_reports_finite_metrics(runtime, make_state, toy_examples):
    out = runtime.evaluate_nll(toy_examples, make_state(), batch_size=2, max_length=16)
    assert math.isfinite(out["nll"])
    assert 0.0 <= out["token_acc"] <= 1.0
    assert out["tokens"] == 8.0  # 4 examples x 2 completion tokens


def test_evaluate_nll_reflects_the_controller(runtime, make_state, toy_examples):
    weak = runtime.evaluate_nll(toy_examples, make_state(raw=torch.tensor([0.0, 0.0])), batch_size=2, max_length=16)
    strong = runtime.evaluate_nll(toy_examples, make_state(raw=torch.tensor([5.0, -5.0])), batch_size=2, max_length=16)
    assert weak["nll"] != strong["nll"]


def test_evaluate_nll_cleans_up_hooks(runtime, make_state, toy_examples):
    runtime.evaluate_nll(toy_examples, make_state(), batch_size=2, max_length=16)
    assert _hook_count(runtime.model) == 0


# --------------------------------------------------------------------------
# generate_batch
# --------------------------------------------------------------------------


def test_generate_batch_with_one_shared_controller(runtime, make_state):
    outs = runtime.generate_batch(["ab", "cd"], make_state(), max_new_tokens=2)
    assert len(outs) == 2
    assert all(isinstance(x, str) for x in outs)


def test_generate_batch_accepts_a_single_element_sequence(runtime, make_state):
    outs = runtime.generate_batch(["ab", "cd"], [make_state()], max_new_tokens=2)
    assert len(outs) == 2


def test_generate_batch_refuses_heterogeneous_controllers(runtime, make_state):
    a = make_state(layer_indices=torch.tensor([0]), channel_indices=torch.tensor([0]), raw=torch.tensor([0.1]))
    b = make_state(layer_indices=torch.tensor([1]), channel_indices=torch.tensor([1]), raw=torch.tensor([0.1]))
    with pytest.raises(NotImplementedError, match="heterogeneous per-row controllers"):
        runtime.generate_batch(["ab", "cd"], [a, b])


def test_generate_batch_accepts_a_path(runtime, make_state, tmp_path: Path):
    path = tmp_path / "c.pt"
    make_state().save(path)
    outs = runtime.generate_batch(["ab"], path, max_new_tokens=2)
    assert len(outs) == 1
