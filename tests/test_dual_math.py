"""Tests for the matrix-free machinery in ntkmirror.dual.

This is the research path: fix a projection of supervised next-token logits,
then compare the activation-control tangent against the full-weight SGD field.
These tests cover the projection algebra and the CG solver on small tensors,
where the correct answers are known in closed form.
"""
from __future__ import annotations

import math

import pytest
import torch
from _toys import ToyCausalLM, ToyTokenizer

from ntkmirror.controller import ForwardFineTuner, _SignedLogMaskModule
from ntkmirror.dual import (
    CGInfo,
    LogitProjection,
    LogitProjectionSpec,
    _cos,
    _norm,
    _relerr,
    _supervised_shift,
    apply_logit_projection,
    build_logit_projection,
    cg_solve,
    projected_field,
)

VOCAB = 16
SEQ = 4


@pytest.fixture
def logits_and_labels():
    torch.manual_seed(0)
    logits = torch.randn(1, SEQ, VOCAB)
    labels = torch.tensor([[-100, 3, 5, 7]], dtype=torch.long)
    return logits, labels


@pytest.fixture
def batch():
    return {
        "input_ids": torch.tensor([[2, 3, 4, 5]], dtype=torch.long),
        "attention_mask": torch.ones(1, SEQ, dtype=torch.long),
        "labels": torch.tensor([[-100, 3, 4, 5]], dtype=torch.long),
    }


# --------------------------------------------------------------------------
# _supervised_shift
# --------------------------------------------------------------------------


def test_supervised_shift_drops_the_last_position(logits_and_labels):
    logits, labels = logits_and_labels
    shift_logits, shift_labels, mask = _supervised_shift(logits, labels)
    assert shift_logits.shape == (1, SEQ - 1, VOCAB)
    assert shift_labels.shape == (1, SEQ - 1)
    assert mask.sum() == 3


def test_supervised_shift_masks_ignored_labels(logits_and_labels):
    logits, _ = logits_and_labels
    labels = torch.tensor([[-100, 3, -100, 7]], dtype=torch.long)
    _sl, _lab, mask = _supervised_shift(logits, labels)
    assert mask.tolist() == [[True, False, True]]


def test_supervised_shift_rejects_wrong_rank():
    with pytest.raises(ValueError, match=r"expected logits \[batch, seq, vocab\]"):
        _supervised_shift(torch.randn(4, VOCAB), torch.zeros(1, 4, dtype=torch.long))


def test_supervised_shift_rejects_shape_mismatch():
    with pytest.raises(ValueError, match=r"expected logits \[batch, seq, vocab\]"):
        _supervised_shift(torch.randn(1, 4, VOCAB), torch.zeros(1, 5, dtype=torch.long))


def test_supervised_shift_rejects_fully_masked_batch(logits_and_labels):
    logits, _ = logits_and_labels
    with pytest.raises(ValueError, match="no supervised next-token labels"):
        _supervised_shift(logits, torch.full((1, SEQ), -100, dtype=torch.long))


# --------------------------------------------------------------------------
# LogitProjectionSpec
# --------------------------------------------------------------------------


def test_backwards_compatible_alias():
    assert LogitProjection is LogitProjectionSpec


def test_field_dim_for_full_mode():
    spec = LogitProjectionSpec("full", torch.ones(1, 3, dtype=torch.bool), None, 0, True, VOCAB, 3)
    assert spec.field_dim == 3 * VOCAB


def test_field_dim_without_indices_falls_back_to_positions():
    spec = LogitProjectionSpec("target", torch.ones(1, 3, dtype=torch.bool), None, 0, True, VOCAB, 3)
    assert spec.field_dim == 3


def test_field_dim_counts_index_entries():
    idx = torch.zeros(3, 4, dtype=torch.long)
    spec = LogitProjectionSpec("topk", torch.ones(1, 3, dtype=torch.bool), idx, 3, True, VOCAB, 3)
    assert spec.field_dim == 12


def test_spec_to_dict_is_json_friendly(logits_and_labels):
    logits, labels = logits_and_labels
    spec = build_logit_projection(logits, labels, mode="topk", top_k=2)
    obj = spec.to_dict()
    assert obj["mode"] == "topk"
    assert obj["top_k"] == 2
    assert obj["center"] is True
    assert obj["vocab_size"] == VOCAB
    assert obj["n_positions"] == 3
    assert obj["field_dim"] == 9
    assert set(obj) == {"mode", "top_k", "center", "vocab_size", "n_positions", "field_dim"}


# --------------------------------------------------------------------------
# build_logit_projection
# --------------------------------------------------------------------------


def test_target_mode_keeps_one_coordinate_per_token(logits_and_labels):
    logits, labels = logits_and_labels
    spec = build_logit_projection(logits, labels, mode="target")
    assert spec.mode == "target"
    assert spec.indices.shape == (3, 1)
    assert spec.indices.flatten().tolist() == [3, 5, 7]
    assert spec.top_k == 0
    assert spec.field_dim == 3


def test_gold_is_an_alias_for_target(logits_and_labels):
    logits, labels = logits_and_labels
    assert build_logit_projection(logits, labels, mode="gold").mode == "target"


def test_gold_topk_is_an_alias_for_topk(logits_and_labels):
    logits, labels = logits_and_labels
    assert build_logit_projection(logits, labels, mode="gold_topk", top_k=2).mode == "topk"


def test_mode_is_case_and_whitespace_insensitive(logits_and_labels):
    logits, labels = logits_and_labels
    assert build_logit_projection(logits, labels, mode="  TARGET  ").mode == "target"


def test_topk_keeps_the_teacher_token_exactly_once(logits_and_labels):
    logits, labels = logits_and_labels
    spec = build_logit_projection(logits, labels, mode="topk", top_k=3)
    assert spec.indices.shape == (3, 4)  # teacher + 3
    for row, gold in zip(spec.indices.tolist(), [3, 5, 7]):
        assert row[0] == gold
        assert row.count(gold) == 1


def test_topk_is_clamped_to_the_vocabulary(logits_and_labels):
    logits, labels = logits_and_labels
    spec = build_logit_projection(logits, labels, mode="topk", top_k=999)
    assert spec.top_k == VOCAB - 1
    assert spec.indices.shape == (3, VOCAB)


def test_topk_zero_degenerates_to_target(logits_and_labels):
    logits, labels = logits_and_labels
    spec = build_logit_projection(logits, labels, mode="topk", top_k=0)
    assert spec.indices.shape == (3, 1)
    assert spec.top_k == 0


def test_full_mode_has_no_indices(logits_and_labels):
    logits, labels = logits_and_labels
    spec = build_logit_projection(logits, labels, mode="full")
    assert spec.mode == "full"
    assert spec.indices is None
    assert spec.field_dim == 3 * VOCAB


def test_center_flag_is_recorded(logits_and_labels):
    logits, labels = logits_and_labels
    assert build_logit_projection(logits, labels, center=False).center is False


def test_unknown_mode_is_rejected(logits_and_labels):
    logits, labels = logits_and_labels
    with pytest.raises(ValueError, match="projection mode must be one of"):
        build_logit_projection(logits, labels, mode="everything")


def test_max_dim_guard_on_target(logits_and_labels):
    logits, labels = logits_and_labels
    with pytest.raises(ValueError, match="max_dim=2"):
        build_logit_projection(logits, labels, mode="target", max_dim=2)


def test_max_dim_guard_on_full(logits_and_labels):
    logits, labels = logits_and_labels
    with pytest.raises(ValueError, match="full projection would create"):
        build_logit_projection(logits, labels, mode="full", max_dim=10)


def test_max_dim_allows_an_exact_fit(logits_and_labels):
    logits, labels = logits_and_labels
    assert build_logit_projection(logits, labels, mode="target", max_dim=3).field_dim == 3


# --------------------------------------------------------------------------
# apply_logit_projection
# --------------------------------------------------------------------------


def test_uncentered_target_projection_returns_gold_logits(logits_and_labels):
    logits, labels = logits_and_labels
    spec = build_logit_projection(logits, labels, mode="target", center=False)
    out = apply_logit_projection(logits, labels, spec)
    expected = torch.tensor([logits[0, 0, 3], logits[0, 1, 5], logits[0, 2, 7]])
    assert out.shape == (3,)
    assert torch.allclose(out, expected, atol=1e-6)


def test_centered_target_projection_subtracts_the_vocab_mean(logits_and_labels):
    logits, labels = logits_and_labels
    spec = build_logit_projection(logits, labels, mode="target", center=True)
    out = apply_logit_projection(logits, labels, spec)
    means = logits[0, :3, :].mean(dim=-1)
    expected = torch.tensor(
        [logits[0, 0, 3] - means[0], logits[0, 1, 5] - means[1], logits[0, 2, 7] - means[2]]
    )
    assert torch.allclose(out, expected, atol=1e-6)


def test_centered_topk_projection_is_zero_mean_per_position(logits_and_labels):
    logits, labels = logits_and_labels
    spec = build_logit_projection(logits, labels, mode="topk", top_k=3, center=True)
    out = apply_logit_projection(logits, labels, spec).reshape(3, 4)
    assert torch.allclose(out.mean(dim=-1), torch.zeros(3), atol=1e-6)


def test_full_projection_shape_and_centering(logits_and_labels):
    logits, labels = logits_and_labels
    spec = build_logit_projection(logits, labels, mode="full", center=True)
    out = apply_logit_projection(logits, labels, spec)
    assert out.shape == (3 * VOCAB,)
    assert torch.allclose(out.reshape(3, VOCAB).mean(dim=-1), torch.zeros(3), atol=1e-6)


def test_uncentered_full_projection_matches_raw_logits(logits_and_labels):
    logits, labels = logits_and_labels
    spec = build_logit_projection(logits, labels, mode="full", center=False)
    out = apply_logit_projection(logits, labels, spec)
    assert torch.allclose(out, logits[0, :3, :].reshape(-1), atol=1e-6)


def test_projection_is_a_fixed_linear_readout(logits_and_labels):
    # Re-applying the same spec to shifted logits must move the output by the
    # same shift, which is what makes it usable as a fixed field coordinate.
    logits, labels = logits_and_labels
    spec = build_logit_projection(logits, labels, mode="target", center=False)
    a = apply_logit_projection(logits, labels, spec)
    b = apply_logit_projection(logits + 1.0, labels, spec)
    assert torch.allclose(b - a, torch.ones_like(a), atol=1e-6)


def test_apply_rejects_position_count_mismatch(logits_and_labels):
    logits, labels = logits_and_labels
    good = build_logit_projection(logits, labels, mode="target")
    broken = LogitProjectionSpec("target", good.mask, good.indices, 0, True, VOCAB, 99)
    with pytest.raises(ValueError, match="projection expected 99 positions"):
        apply_logit_projection(logits, labels, broken)


def test_apply_rejects_missing_indices(logits_and_labels):
    logits, labels = logits_and_labels
    good = build_logit_projection(logits, labels, mode="target")
    broken = LogitProjectionSpec("target", good.mask, None, 0, True, VOCAB, 3)
    with pytest.raises(ValueError, match="non-full projection requires fixed indices"):
        apply_logit_projection(logits, labels, broken)


# --------------------------------------------------------------------------
# norm / cosine / relative error
# --------------------------------------------------------------------------


def test_norm_matches_l2():
    assert _norm(torch.tensor([3.0, 4.0])) == pytest.approx(5.0)


def test_norm_of_zero_is_zero():
    assert _norm(torch.zeros(4)) == pytest.approx(0.0)


def test_cos_of_identical_vectors_is_one():
    v = torch.tensor([1.0, 2.0, 3.0])
    assert _cos(v, v) == pytest.approx(1.0, abs=1e-6)


def test_cos_of_opposite_vectors_is_minus_one():
    v = torch.tensor([1.0, 2.0])
    assert _cos(v, -v) == pytest.approx(-1.0, abs=1e-6)


def test_cos_of_orthogonal_vectors_is_zero():
    assert _cos(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])) == pytest.approx(0.0)


def test_cos_with_a_zero_vector_is_defined_as_zero():
    assert _cos(torch.zeros(3), torch.tensor([1.0, 2.0, 3.0])) == 0.0


def test_cos_ignores_shape_and_uses_flat_views():
    a = torch.tensor([[1.0, 2.0]])
    b = torch.tensor([1.0, 2.0])
    assert _cos(a, b) == pytest.approx(1.0, abs=1e-6)


def test_relerr_is_zero_for_identical_vectors():
    v = torch.tensor([1.0, -2.0])
    assert _relerr(v, v) == pytest.approx(0.0)


def test_relerr_is_relative_to_the_first_argument():
    a = torch.tensor([2.0, 0.0])
    b = torch.tensor([0.0, 0.0])
    assert _relerr(a, b) == pytest.approx(1.0)


def test_relerr_handles_a_zero_reference():
    assert _relerr(torch.zeros(2), torch.tensor([1.0, 0.0])) > 0.0


# --------------------------------------------------------------------------
# cg_solve
# --------------------------------------------------------------------------


def test_cg_solves_a_symmetric_positive_definite_system():
    A = torch.tensor([[4.0, 1.0], [1.0, 3.0]])
    b = torch.tensor([1.0, 2.0])
    x, info = cg_solve(lambda v: A @ v, b, max_iter=50, tol=1e-10)
    assert torch.allclose(x, torch.linalg.solve(A, b), atol=1e-6)
    assert info.converged is True
    assert info.residual_norm < 1e-6


def test_cg_converges_within_dimension_iterations():
    torch.manual_seed(0)
    M = torch.randn(5, 5)
    A = M @ M.T + 5.0 * torch.eye(5)
    b = torch.randn(5)
    x, info = cg_solve(lambda v: A @ v, b, max_iter=100, tol=1e-12)
    assert torch.allclose(x, torch.linalg.solve(A, b), atol=1e-4)
    assert info.iterations <= 20


def test_cg_identity_system_returns_b():
    b = torch.tensor([1.0, -2.0, 3.0])
    x, info = cg_solve(lambda v: v, b, max_iter=10, tol=1e-12)
    assert torch.allclose(x, b, atol=1e-6)
    assert info.converged is True


def test_cg_records_a_monotone_residual_history():
    A = torch.tensor([[4.0, 1.0], [1.0, 3.0]])
    b = torch.tensor([1.0, 2.0])
    _x, info = cg_solve(lambda v: A @ v, b, max_iter=50, tol=1e-10)
    assert len(info.residual_history) >= 2
    assert info.residual_history[-1] <= info.residual_history[0]
    assert info.residual_history[-1] == pytest.approx(info.residual_norm)


def test_cg_respects_the_iteration_budget():
    torch.manual_seed(1)
    M = torch.randn(30, 30)
    A = M @ M.T + 1e-3 * torch.eye(30)
    b = torch.randn(30)
    _x, info = cg_solve(lambda v: A @ v, b, max_iter=2, tol=1e-14)
    assert info.iterations <= 2
    assert info.converged is False


def test_cg_on_a_zero_right_hand_side():
    x, info = cg_solve(lambda v: v, torch.zeros(3), max_iter=5)
    assert torch.allclose(x, torch.zeros(3))
    assert info.converged is True


def test_cg_breaks_down_gracefully_on_a_singular_operator():
    x, info = cg_solve(lambda v: torch.zeros_like(v), torch.tensor([1.0, 1.0]), max_iter=5)
    assert torch.allclose(x, torch.zeros(2))
    assert info.converged is False


def test_cg_info_to_dict():
    info = CGInfo(3, 0.5, [1.0, 0.5], True)
    assert info.to_dict() == {
        "iterations": 3,
        "residual_norm": 0.5,
        "residual_history": [1.0, 0.5],
        "converged": True,
    }


# --------------------------------------------------------------------------
# projected_field
# --------------------------------------------------------------------------


def _controller(model, raw):
    return _SignedLogMaskModule(
        model.model.layers,
        torch.tensor([0, 1]),
        torch.tensor([1, 2]),
        hidden_size=8,
        max_log_gate=0.5,
        raw_init=torch.tensor(raw),
    )


def test_projected_field_without_a_controller(batch):
    model = ToyCausalLM()
    logits = model(input_ids=batch["input_ids"]).logits
    spec = build_logit_projection(logits, batch["labels"], mode="target")
    field = projected_field(model, batch, spec)
    assert field.shape == (3,)
    assert bool(torch.isfinite(field).all())


def test_projected_field_matches_direct_application(batch):
    model = ToyCausalLM()
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    spec = build_logit_projection(logits, batch["labels"], mode="target")
    direct = apply_logit_projection(logits, batch["labels"], spec)
    assert torch.allclose(projected_field(model, batch, spec), direct, atol=1e-6)


def test_controller_changes_the_projected_field(batch):
    model = ToyCausalLM()
    logits = model(input_ids=batch["input_ids"]).logits
    spec = build_logit_projection(logits, batch["labels"], mode="target")
    base = projected_field(model, batch, spec)
    ctrl = _controller(model, [2.0, -2.0])
    gated = projected_field(model, batch, spec, controller=ctrl)
    assert not torch.allclose(base, gated, atol=1e-6)


def test_projected_field_cleans_up_hooks(batch):
    model = ToyCausalLM()
    logits = model(input_ids=batch["input_ids"]).logits
    spec = build_logit_projection(logits, batch["labels"], mode="target")
    ctrl = _controller(model, [1.0, 1.0])
    projected_field(model, batch, spec, controller=ctrl)
    assert ctrl.is_attached is False
    assert all(len(layer._forward_hooks) == 0 for layer in model.model.layers)


def test_projected_field_respects_temporary_signed_values(batch):
    model = ToyCausalLM()
    logits = model(input_ids=batch["input_ids"]).logits
    spec = build_logit_projection(logits, batch["labels"], mode="target")
    ctrl = _controller(model, [0.0, 0.0])
    identity = projected_field(model, batch, spec, controller=ctrl)
    perturbed = projected_field(
        model, batch, spec, controller=ctrl, signed_values=torch.tensor([0.4, -0.4])
    )
    assert not torch.allclose(identity, perturbed, atol=1e-6)
    # The override must not persist past the call.
    assert torch.allclose(ctrl.s.detach(), torch.zeros(2), atol=1e-9)


def test_projected_field_preserves_outer_attachment(batch):
    model = ToyCausalLM()
    logits = model(input_ids=batch["input_ids"]).logits
    spec = build_logit_projection(logits, batch["labels"], mode="target")
    ctrl = _controller(model, [1.0, 1.0])
    ctrl.attach()
    projected_field(model, batch, spec, controller=ctrl)
    assert ctrl.is_attached is True
    ctrl.remove()


# --------------------------------------------------------------------------
# secant diagnostics smoke test
# --------------------------------------------------------------------------


def test_secant_diagnostics_requires_a_controller():
    tuner = ForwardFineTuner(ToyCausalLM(), ToyTokenizer(), gates=2, max_log_gate=0.1)
    with pytest.raises(ValueError, match="load, fit, or initialize a controller"):
        tuner.secant_diagnostics([])


def test_secant_diagnostics_reports_alphas_and_drift(toy_examples):
    tuner = ForwardFineTuner(ToyCausalLM(), ToyTokenizer(), gates=4, max_log_gate=0.2)
    tuner.fit(toy_examples, steps=2, batch_size=2, score_batches=1, max_length=16, lr=0.5, verbose=False)
    out = tuner.secant_diagnostics(
        toy_examples,
        alphas=(0.5, 1.0),
        drift_alphas=(0.25,),
        batch_size=1,
        max_length=16,
        projection="target",
    )
    assert set(out) == {"projection", "alphas", "tangent_drift"}
    assert len(out["alphas"]) == 2
    assert len(out["tangent_drift"]) == 1
    assert out["projection"]["mode"] == "target"
    assert all(math.isfinite(row["alpha"]) for row in out["alphas"])
