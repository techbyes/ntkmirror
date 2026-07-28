"""End-to-end tests for ntkmirror.controller against the toy causal LM.

These cover the deployable path: score a sparse gate basis, optimise it with
AdamW on gate parameters only, persist it, reload it, and generate with it.
The base model must stay frozen throughout.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from _toys import TOY_HIDDEN, TOY_LAYERS, ToyCausalLM, ToyTokenizer
from torch import nn

from ntkmirror.controller import (
    ForwardFineTuner,
    SignedLogMaskState,
    _SignedLogMaskModule,
)
from ntkmirror.data import Example

FIT_KWARGS = {"steps": 2, "batch_size": 2, "score_batches": 1, "max_length": 16, "verbose": False}


@pytest.fixture
def tuner(toy_model, toy_tokenizer):
    return ForwardFineTuner(toy_model, toy_tokenizer, gates=4, max_log_gate=0.1)


# --------------------------------------------------------------------------
# construction
# --------------------------------------------------------------------------


def test_discovers_geometry_and_identity(tuner):
    assert tuner.layer_path == "model.layers"
    assert len(tuner.decoder_layers) == TOY_LAYERS
    assert tuner.hidden_size == TOY_HIDDEN
    assert tuner.model_name == "toy-model"
    assert tuner.model_revision == "rev-1"
    assert tuner.tokenizer_name == "toy-tokenizer"
    assert tuner.tokenizer_revision == "tok-rev-1"


def test_explicit_identity_overrides_inference(toy_model, toy_tokenizer):
    t = ForwardFineTuner(toy_model, toy_tokenizer, gates=2, model_name="override", model_revision="r9")
    assert t.model_name == "override"
    assert t.model_revision == "r9"


def test_base_model_is_frozen_on_construction(tuner):
    assert all(not p.requires_grad for p in tuner.model.parameters())


def test_has_controller_is_false_initially(tuner):
    assert tuner.has_controller is False
    assert tuner.controller is None


def test_layers_spec_restricts_candidates(toy_model, toy_tokenizer):
    t = ForwardFineTuner(toy_model, toy_tokenizer, gates=2, layers="last")
    assert t.layer_ids == [TOY_LAYERS - 1]


@pytest.mark.parametrize("gates", [0, -1])
def test_rejects_non_positive_gates(toy_model, toy_tokenizer, gates):
    with pytest.raises(ValueError, match="gates must be positive"):
        ForwardFineTuner(toy_model, toy_tokenizer, gates=gates)


@pytest.mark.parametrize("bad", [0.0, -0.1, float("nan"), float("inf")])
def test_rejects_bad_max_log_gate(toy_model, toy_tokenizer, bad):
    with pytest.raises(ValueError, match="max_log_gate must be finite and positive"):
        ForwardFineTuner(toy_model, toy_tokenizer, gates=2, max_log_gate=bad)


def test_rejects_unknown_hook_site(toy_model, toy_tokenizer):
    with pytest.raises(ValueError, match="hook_site must be one of"):
        ForwardFineTuner(toy_model, toy_tokenizer, gates=2, hook_site="mlp_output")


# --------------------------------------------------------------------------
# gate selection
# --------------------------------------------------------------------------


def test_initialize_controller_selects_requested_gate_count(tuner, toy_examples):
    stats = tuner.initialize_controller(toy_examples, score_batches=1, batch_size=2, max_length=16)
    assert stats["selected_gates"] == 4.0
    assert stats["hook_site"] == "layer_output"
    assert stats["select_seconds"] >= 0.0
    assert tuner.has_controller


def test_gate_budget_is_clamped_to_available_positions(toy_model, toy_tokenizer, toy_examples):
    total = TOY_LAYERS * TOY_HIDDEN
    t = ForwardFineTuner(toy_model, toy_tokenizer, gates=total + 500, max_log_gate=0.1)
    t.initialize_controller(toy_examples, score_batches=1, batch_size=2, max_length=16)
    assert t.controller.raw.numel() == total


def test_selected_gates_respect_the_layers_spec(toy_model, toy_tokenizer, toy_examples):
    t = ForwardFineTuner(toy_model, toy_tokenizer, gates=3, layers="last", max_log_gate=0.1)
    t.initialize_controller(toy_examples, score_batches=1, batch_size=2, max_length=16)
    assert set(t.controller.layer_indices.tolist()) == {TOY_LAYERS - 1}


def test_gates_start_at_identity(tuner, toy_examples):
    tuner.initialize_controller(toy_examples, score_batches=1, batch_size=2, max_length=16)
    assert torch.allclose(tuner.controller.raw, torch.zeros_like(tuner.controller.raw))
    assert torch.allclose(tuner.controller.s, torch.zeros_like(tuner.controller.s))


def test_reinitialising_replaces_the_previous_controller(tuner, toy_examples):
    tuner.initialize_controller(toy_examples, score_batches=1, batch_size=2, max_length=16)
    first = tuner.controller
    tuner.initialize_controller(toy_examples, score_batches=1, batch_size=2, max_length=16)
    assert tuner.controller is not first
    assert first.is_attached is False


def test_model_is_refrozen_after_scoring(tuner, toy_examples):
    tuner.initialize_controller(toy_examples, score_batches=1, batch_size=2, max_length=16)
    assert all(not p.requires_grad for p in tuner.model.parameters())


def test_scoring_leaves_no_hooks_behind(tuner, toy_examples):
    tuner.initialize_controller(toy_examples, score_batches=1, batch_size=2, max_length=16)
    for layer in tuner.decoder_layers:
        assert len(layer._forward_hooks) == 0
        assert len(layer._forward_pre_hooks) == 0


# --------------------------------------------------------------------------
# fit
# --------------------------------------------------------------------------


def test_fit_returns_expected_statistics(tuner, toy_examples):
    stats = tuner.fit(toy_examples, **FIT_KWARGS)
    assert stats["selected_gates"] == 4.0
    assert stats["steps_completed"] == 2.0
    assert stats["stopped_early"] == 0.0
    assert stats["hook_site"] == "layer_output"
    assert math.isfinite(stats["loss_first"])
    assert math.isfinite(stats["loss_last"])
    assert math.isfinite(stats["task_loss_last"])
    assert stats["train_seconds"] >= 0.0


def test_fit_moves_the_gates_off_identity(tuner, toy_examples):
    tuner.fit(toy_examples, lr=0.5, **FIT_KWARGS)
    assert float(tuner.controller.raw.detach().abs().sum()) > 0.0


def test_fit_only_trains_gate_parameters(tuner, toy_examples):
    before = [p.detach().clone() for p in tuner.model.parameters()]
    tuner.fit(toy_examples, lr=0.5, **FIT_KWARGS)
    after = list(tuner.model.parameters())
    assert all(torch.equal(a, b) for a, b in zip(before, after))


def test_fit_detaches_hooks_when_finished(tuner, toy_examples):
    tuner.fit(toy_examples, **FIT_KWARGS)
    assert tuner.controller.is_attached is False


def test_gates_stay_inside_the_box(tuner, toy_examples):
    tuner.fit(toy_examples, lr=5.0, **FIT_KWARGS)
    assert float(tuner.controller.s.detach().abs().max()) <= tuner.max_log_gate + 1e-6


def test_fit_reduces_loss_on_a_repeated_batch(toy_model, toy_tokenizer):
    # A single repeated example with a generous learning rate should make the
    # support loss non-increasing over a handful of steps.
    t = ForwardFineTuner(toy_model, toy_tokenizer, gates=8, max_log_gate=0.5)
    stats = t.fit([Example("ab", "cd")], steps=12, lr=0.2, batch_size=1, score_batches=1, max_length=16, verbose=False)
    assert stats["task_loss_last"] <= stats["task_loss_first"] + 1e-6


def test_fit_rejects_empty_examples(tuner):
    with pytest.raises(ValueError, match="at least one example"):
        tuner.fit([], **FIT_KWARGS)


@pytest.mark.parametrize("steps", [0, -3])
def test_fit_rejects_non_positive_steps(tuner, toy_examples, steps):
    with pytest.raises(ValueError, match="steps must be positive"):
        tuner.fit(toy_examples, steps=steps, verbose=False)


def test_fit_rejects_non_positive_validation_interval(tuner, toy_examples):
    with pytest.raises(ValueError, match="validation_interval must be positive"):
        tuner.fit(toy_examples, validation_interval=0, **FIT_KWARGS)


def test_fit_rejects_negative_patience(tuner, toy_examples):
    with pytest.raises(ValueError, match="early_stop_patience must be non-negative"):
        tuner.fit(toy_examples, early_stop_patience=-1, **FIT_KWARGS)


def test_fit_rejects_negative_retain_weight(tuner, toy_examples):
    with pytest.raises(ValueError, match="retain_weight must be non-negative"):
        tuner.fit(toy_examples, retain_weight=-1.0, **FIT_KWARGS)


def test_fit_rejects_negative_kl(tuner, toy_examples):
    with pytest.raises(ValueError, match="kl_to_base must be non-negative"):
        tuner.fit(toy_examples, kl_to_base=-1.0, **FIT_KWARGS)


def test_retain_objectives_require_retain_examples(tuner, toy_examples):
    with pytest.raises(ValueError, match="retain_examples are required"):
        tuner.fit(toy_examples, retain_weight=0.2, **FIT_KWARGS)
    with pytest.raises(ValueError, match="retain_examples are required"):
        tuner.fit(toy_examples, kl_to_base=0.2, **FIT_KWARGS)


# --------------------------------------------------------------------------
# validation / early stopping
# --------------------------------------------------------------------------


def test_validation_rows_are_recorded(tuner, toy_examples):
    stats = tuner.fit(
        toy_examples,
        validation_examples=toy_examples[:2],
        validation_interval=1,
        steps=3,
        batch_size=2,
        score_batches=1,
        max_length=16,
        verbose=False,
    )
    rows = stats["validation"]
    assert len(rows) == 3
    assert [r["step"] for r in rows] == [1.0, 2.0, 3.0]
    assert all(math.isfinite(r["nll"]) for r in rows)
    assert stats["validation_best_step"] in {1.0, 2.0, 3.0}
    assert math.isfinite(stats["validation_best_nll"])


def test_validation_runs_on_the_final_step_even_off_interval(tuner, toy_examples):
    stats = tuner.fit(
        toy_examples,
        validation_examples=toy_examples[:2],
        validation_interval=10,
        steps=3,
        batch_size=2,
        score_batches=1,
        max_length=16,
        verbose=False,
    )
    assert [r["step"] for r in stats["validation"]] == [3.0]


def test_early_stopping_can_halt_training(toy_model, toy_tokenizer, toy_examples):
    # lr=0 means validation never improves after the first measurement, so
    # patience must trip well before the step budget is exhausted.
    t = ForwardFineTuner(toy_model, toy_tokenizer, gates=4, max_log_gate=0.1)
    stats = t.fit(
        toy_examples,
        validation_examples=toy_examples[:2],
        validation_interval=1,
        early_stop_patience=1,
        steps=50,
        lr=0.0,
        batch_size=2,
        score_batches=1,
        max_length=16,
        verbose=False,
    )
    assert stats["stopped_early"] == 1.0
    assert stats["steps_completed"] < 50.0


def test_best_checkpoint_selection_restores_best_gates(tuner, toy_examples):
    stats = tuner.fit(
        toy_examples,
        validation_examples=toy_examples[:2],
        validation_interval=1,
        select_best_on_validation=True,
        steps=4,
        lr=0.5,
        batch_size=2,
        score_batches=1,
        max_length=16,
        verbose=False,
    )
    best_nll = stats["validation_best_nll"]
    restored = tuner.evaluate_nll(toy_examples[:2], batch_size=2, max_length=16)["nll"]
    assert restored == pytest.approx(best_nll, rel=1e-5, abs=1e-6)


def test_no_validation_keys_without_validation_examples(tuner, toy_examples):
    stats = tuner.fit(toy_examples, **FIT_KWARGS)
    assert "validation" not in stats
    assert "validation_best_nll" not in stats


# --------------------------------------------------------------------------
# retain / KL objectives
# --------------------------------------------------------------------------


def test_retain_weight_records_retain_loss(tuner, toy_examples):
    stats = tuner.fit(
        toy_examples,
        retain_examples=toy_examples[:2],
        retain_weight=0.5,
        **FIT_KWARGS,
    )
    assert stats["retain_weight"] == 0.5
    assert math.isfinite(stats["retain_loss_last"])


def test_kl_to_base_records_kl_loss(tuner, toy_examples):
    stats = tuner.fit(
        toy_examples,
        retain_examples=toy_examples[:2],
        kl_to_base=0.5,
        **FIT_KWARGS,
    )
    assert stats["kl_to_base"] == 0.5
    assert math.isfinite(stats["kl_loss_last"])
    assert stats["kl_loss_last"] >= -1e-6  # KL is non-negative


def test_retain_and_kl_can_be_combined(tuner, toy_examples):
    stats = tuner.fit(
        toy_examples,
        retain_examples=toy_examples[:2],
        retain_weight=0.3,
        kl_to_base=0.3,
        **FIT_KWARGS,
    )
    assert math.isfinite(stats["retain_loss_last"])
    assert math.isfinite(stats["kl_loss_last"])


def test_kl_restores_hooks_after_the_base_forward(tuner, toy_examples):
    # The KL term temporarily removes the controller to get base logits; the
    # controller must be re-attached for the rest of the step.
    stats = tuner.fit(
        toy_examples,
        retain_examples=toy_examples[:2],
        kl_to_base=0.1,
        **FIT_KWARGS,
    )
    assert stats["steps_completed"] == 2.0
    assert tuner.controller.is_attached is False


# --------------------------------------------------------------------------
# evaluate_nll
# --------------------------------------------------------------------------


def test_evaluate_nll_without_a_controller(tuner, toy_examples):
    out = tuner.evaluate_nll(toy_examples, batch_size=2, max_length=16)
    assert math.isfinite(out["nll"])
    assert 0.0 <= out["token_acc"] <= 1.0
    assert out["tokens"] > 0


def test_evaluate_nll_counts_supervised_tokens_only(tuner):
    out = tuner.evaluate_nll([Example("ab", "cd")], batch_size=1, max_length=16)
    assert out["tokens"] == 2.0


def test_controller_changes_nll(tuner, toy_examples):
    tuner.fit(toy_examples, lr=1.0, **FIT_KWARGS)
    with_ctrl = tuner.evaluate_nll(toy_examples, batch_size=2, max_length=16, use_controller=True)["nll"]
    without = tuner.evaluate_nll(toy_examples, batch_size=2, max_length=16, use_controller=False)["nll"]
    assert with_ctrl != without


def test_evaluate_nll_leaves_no_hooks_attached(tuner, toy_examples):
    tuner.fit(toy_examples, **FIT_KWARGS)
    tuner.evaluate_nll(toy_examples, batch_size=2, max_length=16)
    assert tuner.controller.is_attached is False


# --------------------------------------------------------------------------
# save / load
# --------------------------------------------------------------------------


def test_save_requires_a_controller(tuner, tmp_path: Path):
    with pytest.raises(ValueError, match="no controller has been fitted"):
        tuner.save(tmp_path / "c.pt")


def test_save_load_roundtrip_preserves_gates(tuner, toy_examples, tmp_path: Path):
    tuner.fit(toy_examples, lr=0.5, **FIT_KWARGS)
    path = tmp_path / "c.pt"
    tuner.save(path)

    fresh = ForwardFineTuner(ToyCausalLM(), ToyTokenizer(), gates=4, max_log_gate=0.1)
    fresh.load(path)
    assert torch.allclose(fresh.controller.raw.cpu(), tuner.controller.raw.cpu())
    assert fresh.controller.layer_indices.tolist() == tuner.controller.layer_indices.tolist()
    assert fresh.controller.channel_indices.tolist() == tuner.controller.channel_indices.tolist()


def test_saved_state_records_identity_and_metadata(tuner, toy_examples, tmp_path: Path):
    tuner.fit(toy_examples, **FIT_KWARGS)
    path = tmp_path / "c.pt"
    tuner.save(path, metadata={"eval": {"nll": 1.0}})
    state = SignedLogMaskState.load(path)
    assert state.model_name == "toy-model"
    assert state.model_revision == "rev-1"
    assert state.tokenizer_name == "toy-tokenizer"
    assert state.theory_version == "activation_control"
    assert state.metadata["eval"] == {"nll": 1.0}
    assert state.metadata["controller_format"] == "torch_weights_only_dict_v1"
    assert "saved_at_unix" in state.metadata


def test_load_returns_self_for_chaining(tuner, toy_examples, tmp_path: Path):
    tuner.fit(toy_examples, **FIT_KWARGS)
    path = tmp_path / "c.pt"
    tuner.save(path)
    fresh = ForwardFineTuner(ToyCausalLM(), ToyTokenizer(), gates=4, max_log_gate=0.1)
    assert fresh.load(path) is fresh


def test_load_rejects_model_name_mismatch(tuner, toy_examples, tmp_path: Path):
    tuner.fit(toy_examples, **FIT_KWARGS)
    path = tmp_path / "c.pt"
    tuner.save(path)
    other = ForwardFineTuner(ToyCausalLM(name="different-model"), ToyTokenizer(), gates=4, max_log_gate=0.1)
    with pytest.raises(ValueError, match="controller model_name"):
        other.load(path)


def test_load_rejects_revision_mismatch(tuner, toy_examples, tmp_path: Path):
    tuner.fit(toy_examples, **FIT_KWARGS)
    path = tmp_path / "c.pt"
    tuner.save(path)
    other = ForwardFineTuner(ToyCausalLM(revision="rev-9"), ToyTokenizer(), gates=4, max_log_gate=0.1)
    with pytest.raises(ValueError, match="controller model_revision"):
        other.load(path)


def test_allow_model_mismatch_opts_out_of_identity_checks(tuner, toy_examples, tmp_path: Path):
    tuner.fit(toy_examples, **FIT_KWARGS)
    path = tmp_path / "c.pt"
    tuner.save(path)
    other = ForwardFineTuner(ToyCausalLM(name="different-model"), ToyTokenizer(), gates=4, max_log_gate=0.1)
    other.load(path, allow_model_mismatch=True)
    assert other.has_controller


def test_load_rejects_hidden_size_mismatch(tuner, toy_examples, tmp_path: Path):
    tuner.fit(toy_examples, **FIT_KWARGS)
    path = tmp_path / "c.pt"
    tuner.save(path)
    other = ForwardFineTuner(
        ToyCausalLM(hidden_size=TOY_HIDDEN * 2), ToyTokenizer(), gates=4, max_log_gate=0.1
    )
    with pytest.raises(ValueError, match="does not match model hidden size"):
        other.load(path, allow_model_mismatch=True)


def test_load_rejects_layer_count_mismatch(tuner, toy_examples, tmp_path: Path):
    tuner.fit(toy_examples, **FIT_KWARGS)
    path = tmp_path / "c.pt"
    tuner.save(path)
    other = ForwardFineTuner(ToyCausalLM(n_layers=TOY_LAYERS + 1), ToyTokenizer(), gates=4, max_log_gate=0.1)
    with pytest.raises(ValueError, match="does not match model layer count"):
        other.load(path, allow_model_mismatch=True)


def test_load_adopts_the_saved_hook_site(toy_examples, tmp_path: Path):
    t = ForwardFineTuner(ToyCausalLM(), ToyTokenizer(), gates=4, max_log_gate=0.1, hook_site="layer_input")
    t.fit(toy_examples, **FIT_KWARGS)
    path = tmp_path / "c.pt"
    t.save(path)
    fresh = ForwardFineTuner(ToyCausalLM(), ToyTokenizer(), gates=4, max_log_gate=0.1)
    assert fresh.hook_site == "layer_output"
    fresh.load(path)
    assert fresh.hook_site == "layer_input"
    assert fresh.controller.hook_site == "layer_input"


def test_load_replaces_and_detaches_a_previous_controller(tuner, toy_examples, tmp_path: Path):
    tuner.fit(toy_examples, **FIT_KWARGS)
    path = tmp_path / "c.pt"
    tuner.save(path)
    old = tuner.controller
    old.attach()
    tuner.load(path)
    assert old.is_attached is False
    assert tuner.controller is not old


# --------------------------------------------------------------------------
# generate
# --------------------------------------------------------------------------


def test_generate_requires_a_controller(tuner):
    with pytest.raises(ValueError, match="load or fit a controller before generate"):
        tuner.generate("ab")


def test_generate_returns_text(tuner, toy_examples):
    tuner.fit(toy_examples, **FIT_KWARGS)
    out = tuner.generate("ab", max_new_tokens=3)
    assert isinstance(out, str)


def test_generate_detaches_hooks_afterwards(tuner, toy_examples):
    tuner.fit(toy_examples, **FIT_KWARGS)
    tuner.generate("ab", max_new_tokens=2)
    assert tuner.controller.is_attached is False


def test_generate_new_text_only_is_shorter(tuner, toy_examples):
    tuner.fit(toy_examples, **FIT_KWARGS)
    full = tuner.generate("abcd", max_new_tokens=3, return_full_text=True)
    new_only = tuner.generate("abcd", max_new_tokens=3, return_full_text=False)
    assert len(new_only) < len(full)


# --------------------------------------------------------------------------
# manifest helpers
# --------------------------------------------------------------------------


def test_selected_gates_json_is_empty_without_a_controller(tuner):
    assert tuner.selected_gates_json() == []


def test_selected_gates_json_lists_layer_channel_pairs(tuner, toy_examples):
    tuner.fit(toy_examples, **FIT_KWARGS)
    gates = tuner.selected_gates_json()
    assert len(gates) == 4
    assert all(set(g) == {"layer", "channel"} for g in gates)
    assert all(0 <= g["layer"] < TOY_LAYERS for g in gates)
    assert all(0 <= g["channel"] < TOY_HIDDEN for g in gates)


def test_write_manifest_contents(tuner, toy_examples, tmp_path: Path):
    tuner.fit(toy_examples, **FIT_KWARGS)
    path = tmp_path / "nested" / "manifest.json"
    tuner.write_manifest(path)
    obj = json.loads(path.read_text(encoding="utf-8"))
    assert obj["layer_path"] == "model.layers"
    assert obj["n_layers"] == TOY_LAYERS
    assert obj["hidden_size"] == TOY_HIDDEN
    assert obj["max_log_gate"] == pytest.approx(0.1)
    assert obj["model_name"] == "toy-model"
    assert obj["hook_site"] == "layer_output"
    assert obj["theory_version"] == "activation_control"
    assert len(obj["gates"]) == 4


# --------------------------------------------------------------------------
# hook sites
# --------------------------------------------------------------------------


def test_layer_input_hook_site_fits_and_generates(toy_examples):
    t = ForwardFineTuner(ToyCausalLM(), ToyTokenizer(), gates=4, max_log_gate=0.1, hook_site="layer_input")
    stats = t.fit(toy_examples, **FIT_KWARGS)
    assert stats["hook_site"] == "layer_input"
    assert isinstance(t.generate("ab", max_new_tokens=2), str)


def test_layer_input_hook_registers_pre_hooks(toy_examples):
    t = ForwardFineTuner(ToyCausalLM(), ToyTokenizer(), gates=4, max_log_gate=0.1, hook_site="layer_input")
    t.initialize_controller(toy_examples, score_batches=1, batch_size=2, max_length=16)
    t.controller.attach()
    touched = {int(i) for i in t.controller.layer_indices.tolist()}
    for idx in touched:
        assert len(t.decoder_layers[idx]._forward_pre_hooks) == 1
        assert len(t.decoder_layers[idx]._forward_hooks) == 0
    t.controller.remove()


def test_tuple_returning_blocks_are_supported(toy_examples):
    t = ForwardFineTuner(ToyCausalLM(tuple_outputs=True), ToyTokenizer(), gates=4, max_log_gate=0.1)
    stats = t.fit(toy_examples, **FIT_KWARGS)
    assert math.isfinite(stats["loss_last"])


# --------------------------------------------------------------------------
# _SignedLogMaskModule mechanics
# --------------------------------------------------------------------------


def _module(**kwargs):
    layers = kwargs.pop("layers", nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)]))
    base = {
        "layer_indices": torch.tensor([0, 1]),
        "channel_indices": torch.tensor([1, 2]),
        "hidden_size": 4,
        "max_log_gate": 0.1,
    }
    base.update(kwargs)
    return _SignedLogMaskModule(layers, base.pop("layer_indices"), base.pop("channel_indices"), **base)


def test_attach_is_idempotent():
    mod = _module()
    mod.attach()
    mod.attach()
    assert sum(len(layer._forward_hooks) for layer in mod.layers) == 2
    mod.remove()
    assert mod.is_attached is False


def test_remove_is_safe_when_not_attached():
    mod = _module()
    mod.remove()
    assert mod.is_attached is False


def test_attached_context_restores_prior_state():
    mod = _module()
    with mod.attached():
        assert mod.is_attached
    assert mod.is_attached is False

    mod.attach()
    with mod.attached():
        assert mod.is_attached
    assert mod.is_attached is True  # outer ownership preserved
    mod.remove()


def test_detached_context_restores_prior_state():
    mod = _module()
    mod.attach()
    with mod.detached():
        assert mod.is_attached is False
    assert mod.is_attached is True
    mod.remove()

    with mod.detached():
        assert mod.is_attached is False
    assert mod.is_attached is False


def test_signed_values_follow_bounded_tanh():
    mod = _module(raw_init=torch.tensor([10.0, -10.0]))
    assert float(mod.s.detach()[0]) == pytest.approx(0.1, abs=1e-5)
    assert float(mod.s.detach()[1]) == pytest.approx(-0.1, abs=1e-5)


def test_set_signed_log_values_roundtrips():
    mod = _module()
    mod.set_signed_log_values_(torch.tensor([0.05, -0.02]))
    assert float(mod.s.detach()[0]) == pytest.approx(0.05, abs=1e-5)
    assert float(mod.s.detach()[1]) == pytest.approx(-0.02, abs=1e-5)


def test_set_signed_log_values_clips_to_budget():
    mod = _module()
    mod.set_signed_log_values_(torch.tensor([5.0, -5.0]))
    assert float(mod.s.detach().abs().max()) <= 0.1 + 1e-6


def test_set_signed_log_values_rejects_non_finite():
    mod = _module()
    with pytest.raises(ValueError, match="contain NaN or Inf"):
        mod.set_signed_log_values_(torch.tensor([float("nan"), 0.0]))


def test_add_signed_log_values_accumulates():
    mod = _module()
    mod.set_signed_log_values_(torch.tensor([0.01, 0.01]))
    mod.add_signed_log_values_(torch.tensor([0.02, 0.02]), scale=2.0)
    assert float(mod.s.detach()[0]) == pytest.approx(0.05, abs=1e-5)


def test_raw_from_signed_log_values_requires_positive_budget():
    with pytest.raises(ValueError, match="max_log_gate must be positive"):
        _SignedLogMaskModule.raw_from_signed_log_values(torch.tensor([0.0]), 0.0)


def test_temporary_signed_log_values_is_scoped():
    mod = _module()
    original = mod.s.detach().clone()
    with mod.temporary_signed_log_values(torch.tensor([0.09, 0.09])):
        assert float(mod.s.detach()[0]) == pytest.approx(0.09)
    assert torch.allclose(mod.s.detach(), original)


def test_temporary_signed_log_values_rejects_wrong_length():
    mod = _module()
    with pytest.raises(ValueError, match="one entry per gate"), mod.temporary_signed_log_values(
        torch.tensor([0.01])
    ):
        pass


def test_temporary_signed_log_values_rejects_non_finite():
    mod = _module()
    with pytest.raises(ValueError, match="contain NaN or Inf"), mod.temporary_signed_log_values(
        torch.tensor([float("inf"), 0.0])
    ):
        pass


def test_hidden_size_mismatch_is_reported_at_hook_time():
    layers = nn.ModuleList([nn.Linear(4, 4)])
    mod = _SignedLogMaskModule(
        layers, torch.tensor([0]), torch.tensor([1]), hidden_size=8, max_log_gate=0.1
    )
    mod.attach()
    try:
        with pytest.raises(ValueError, match="does not match hidden_size"):
            layers[0](torch.zeros(1, 2, 4))
    finally:
        mod.remove()


def test_module_rejects_empty_layer_sequence():
    with pytest.raises(ValueError, match="at least one decoder layer"):
        _module(layers=nn.ModuleList([]))


def test_module_rejects_non_positive_hidden_size():
    with pytest.raises(ValueError, match="hidden_size must be positive"):
        _module(hidden_size=0)


def test_module_rejects_bad_max_log_gate():
    with pytest.raises(ValueError, match="max_log_gate must be finite and positive"):
        _module(max_log_gate=0.0)


def test_module_rejects_unknown_hook_site():
    with pytest.raises(ValueError, match="hook_site must be one of"):
        _module(hook_site="nowhere")


def test_module_rejects_empty_gate_set():
    with pytest.raises(ValueError, match="at least one gate"):
        _module(layer_indices=torch.tensor([], dtype=torch.long), channel_indices=torch.tensor([], dtype=torch.long))


def test_module_rejects_index_length_mismatch():
    with pytest.raises(ValueError, match="same length"):
        _module(layer_indices=torch.tensor([0, 1]), channel_indices=torch.tensor([1]))


def test_module_rejects_out_of_range_layer_index():
    with pytest.raises(ValueError, match="outside the decoder layer range"):
        _module(layer_indices=torch.tensor([0, 5]), channel_indices=torch.tensor([1, 2]))


def test_module_rejects_out_of_range_channel_index():
    with pytest.raises(ValueError, match=r"outside \[0, hidden_size\)"):
        _module(layer_indices=torch.tensor([0, 1]), channel_indices=torch.tensor([1, 9]))


def test_module_rejects_duplicate_gates():
    with pytest.raises(ValueError, match="duplicate gate key"):
        _module(layer_indices=torch.tensor([0, 0]), channel_indices=torch.tensor([1, 1]))


def test_module_rejects_raw_init_length_mismatch():
    with pytest.raises(ValueError, match="raw_init must have the same length"):
        _module(raw_init=torch.tensor([0.0]))


def test_module_rejects_non_finite_raw_init():
    with pytest.raises(ValueError, match="raw_init contains NaN or Inf"):
        _module(raw_init=torch.tensor([0.0, float("nan")]))


def test_module_state_export_carries_identity():
    mod = _module()
    state = mod.state(
        layer_path="model.layers",
        n_layers=2,
        model_name="m",
        model_revision="r",
        tokenizer_name="t",
        tokenizer_revision="tr",
        metadata={"k": "v"},
    )
    assert isinstance(state, SignedLogMaskState)
    assert state.model_name == "m"
    assert state.tokenizer_revision == "tr"
    assert state.metadata["k"] == "v"
    assert state.theory_version == "activation_control"
    assert state.created_at is not None
