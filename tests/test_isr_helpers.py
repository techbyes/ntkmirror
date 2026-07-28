"""Tests for the pure helpers behind the ISR hallucination detector.

Everything here runs without a model: metric math (AUROC with ties, TPR at a
false-positive leak budget), evidence verbalization, ordering generation, row
summarisation, and JSONL loading. The verifier itself is exercised through
small fake backends.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ntkmirror.isr import (
    SUPPORT_QUERY,
    YESNO,
    EvidenceClaim,
    ISROptionalDependencyError,
    _call_p_yes,
    _parse_label_string,
    atomic_write_json,
    auroc,
    average_ranks,
    centered,
    centered_log_probs_from_probs,
    load_evidence_claims_jsonl,
    make_orderings,
    run_isr_auc,
    score_claim,
    solve_ridge_projection,
    split_sentences,
    summarize_rows,
    threshold_at_leak,
    tpr_at_leak,
    validate_leak,
    verbalize,
)


class ConstantBackend:
    def __init__(self, value=0.6):
        self.value = value
        self.calls = 0

    def p_yes(self, text, *, query=None, choices=None):
        self.calls += 1
        return self.value


# --------------------------------------------------------------------------
# average_ranks
# --------------------------------------------------------------------------


def test_average_ranks_without_ties():
    assert average_ranks([10.0, 20.0, 30.0]).tolist() == [1.0, 2.0, 3.0]


def test_average_ranks_with_ties():
    assert average_ranks([1.0, 2.0, 2.0, 3.0]).tolist() == [1.0, 2.5, 2.5, 4.0]


def test_average_ranks_all_tied():
    assert average_ranks([5.0, 5.0, 5.0]).tolist() == [2.0, 2.0, 2.0]


def test_average_ranks_is_order_independent():
    assert average_ranks([30.0, 10.0, 20.0]).tolist() == [3.0, 1.0, 2.0]


def test_average_ranks_rejects_rank_two():
    with pytest.raises(ValueError, match="values must be rank-1"):
        average_ranks(np.zeros((2, 2)))


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_average_ranks_rejects_non_finite(bad):
    with pytest.raises(ValueError, match="contain NaN or Inf"):
        average_ranks([1.0, bad])


# --------------------------------------------------------------------------
# auroc
# --------------------------------------------------------------------------


def test_auroc_perfect_separation():
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == pytest.approx(1.0)


def test_auroc_inverted_separation():
    assert auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == pytest.approx(0.0)


def test_auroc_all_tied_is_one_half():
    assert auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == pytest.approx(0.5)


def test_auroc_returns_none_without_both_classes():
    assert auroc([0.1, 0.9], [1, 1]) is None
    assert auroc([0.1, 0.9], [0, 0]) is None


def test_auroc_accepts_boolean_labels():
    assert auroc([0.1, 0.9], [False, True]) == pytest.approx(1.0)


def test_auroc_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="equally sized rank-1 arrays"):
        auroc([0.1, 0.2], [1])


def test_auroc_rejects_non_binary_labels():
    with pytest.raises(ValueError, match="labels must be binary"):
        auroc([0.1, 0.2], [0, 2])


def test_auroc_rejects_non_finite_scores():
    with pytest.raises(ValueError, match="contain NaN or Inf"):
        auroc([0.1, float("nan")], [0, 1])


# --------------------------------------------------------------------------
# leak thresholds
# --------------------------------------------------------------------------


def test_validate_leak_accepts_the_unit_interval():
    assert validate_leak(0.0) == 0.0
    assert validate_leak(1.0) == 1.0
    assert validate_leak(0.25) == pytest.approx(0.25)


@pytest.mark.parametrize("bad", [-0.01, 1.01])
def test_validate_leak_rejects_out_of_range(bad):
    with pytest.raises(ValueError, match=r"leak must be in \[0, 1\]"):
        validate_leak(bad)


def test_validate_leak_rejects_non_finite():
    with pytest.raises(ValueError, match="leak must be finite"):
        validate_leak(float("nan"))


def test_threshold_at_zero_leak_is_the_max_negative():
    assert threshold_at_leak([0.1, 0.3, 0.8, 0.9], [0, 0, 1, 1], leak=0.0) == pytest.approx(0.3)


def test_threshold_at_full_leak_is_negative_infinity():
    assert threshold_at_leak([0.1, 0.3, 0.8], [0, 0, 1], leak=1.0) == float("-inf")


def test_threshold_interpolates_within_the_negative_distribution():
    assert threshold_at_leak([0.1, 0.3, 0.8, 0.9], [0, 0, 1, 1], leak=0.5) == pytest.approx(0.1)


def test_threshold_returns_none_without_negatives():
    assert threshold_at_leak([0.5, 0.6], [1, 1]) is None


def test_threshold_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="equally sized rank-1 arrays"):
        threshold_at_leak([0.1], [0, 1])


def test_threshold_rejects_non_finite_scores():
    with pytest.raises(ValueError, match="contain NaN or Inf"):
        threshold_at_leak([0.1, float("inf")], [0, 1])


def test_tpr_at_leak_perfect_detector():
    assert tpr_at_leak([0.1, 0.3, 0.8, 0.9], [0, 0, 1, 1], leak=0.1) == pytest.approx(1.0)


def test_tpr_at_leak_returns_none_without_negatives():
    assert tpr_at_leak([0.5, 0.6], [1, 1]) is None


def test_tpr_at_leak_returns_none_without_positives():
    assert tpr_at_leak([0.5, 0.6], [0, 0]) is None


def test_tpr_at_leak_partial_detection():
    # Threshold at leak=0 is the max negative (0.5); only 0.9 exceeds it.
    assert tpr_at_leak([0.1, 0.5, 0.4, 0.9], [0, 0, 1, 1], leak=0.0) == pytest.approx(0.5)


# --------------------------------------------------------------------------
# summarize_rows
# --------------------------------------------------------------------------


def _ok(supported, **cols):
    return {"status": "ok", "supported": int(supported), **cols}


def test_summarize_counts_rows_and_classes():
    rows = [_ok(True, q_marg=0.9), _ok(False, q_marg=0.1), {"status": "error"}]
    out = summarize_rows(rows)
    assert out["n_rows"] == 3
    assert out["n_ok"] == 2
    assert out["n_error"] == 1
    assert out["pos"] == 1
    assert out["neg"] == 1


def test_summarize_scores_each_available_column():
    rows = [
        _ok(True, q_canon=0.8, q_marg=0.9, isr=0.7, q_kv=0.85),
        _ok(False, q_canon=0.2, q_marg=0.1, isr=0.3, q_kv=0.15),
    ]
    out = summarize_rows(rows)
    assert set(out["scores"]) == {"q_canon", "q_marg", "isr", "q_kv"}
    assert out["scores"]["q_marg"]["auroc"] == pytest.approx(1.0)
    assert out["scores"]["q_marg"]["n"] == 2
    assert out["scores"]["q_marg"]["pos"] == 1
    assert out["scores"]["q_marg"]["neg"] == 1


def test_summarize_omits_absent_columns():
    out = summarize_rows([_ok(True, q_marg=0.9), _ok(False, q_marg=0.1)])
    assert "q_kv" not in out["scores"]


def test_summarize_skips_non_finite_and_unparseable_values():
    rows = [
        _ok(True, q_marg=float("nan")),
        _ok(False, q_marg="not-a-number"),
        _ok(True, q_marg=0.9),
        _ok(False, q_marg=0.1),
    ]
    out = summarize_rows(rows)
    assert out["scores"]["q_marg"]["n"] == 2


def test_summarize_handles_all_error_rows():
    out = summarize_rows([{"status": "error"}, {"status": "error"}])
    assert out["n_ok"] == 0
    assert out["scores"] == {}
    assert "pos" not in out


def test_summarize_single_class_reports_none_auroc():
    out = summarize_rows([_ok(True, q_marg=0.9), _ok(True, q_marg=0.8)])
    assert out["scores"]["q_marg"]["auroc"] is None


def test_summarize_validates_leak():
    with pytest.raises(ValueError):
        summarize_rows([_ok(True, q_marg=0.5)], leak=2.0)


# --------------------------------------------------------------------------
# centering helpers
# --------------------------------------------------------------------------


def test_centered_removes_the_last_axis_mean():
    out = centered(torch.tensor([1.0, 2.0, 3.0]))
    assert float(out.mean()) == pytest.approx(0.0)
    assert out.tolist() == [-1.0, 0.0, 1.0]


def test_centered_operates_per_row():
    out = centered(torch.tensor([[1.0, 3.0], [10.0, 20.0]]))
    assert out.tolist() == [[-1.0, 1.0], [-5.0, 5.0]]


def test_centered_log_probs_are_zero_mean():
    out = centered_log_probs_from_probs([0.2, 0.3, 0.5])
    assert float(out.mean()) == pytest.approx(0.0, abs=1e-6)


def test_centered_log_probs_preserve_ordering():
    out = centered_log_probs_from_probs([0.1, 0.6, 0.3])
    assert out[1] > out[2] > out[0]


def test_centered_log_probs_clamp_extremes():
    out = centered_log_probs_from_probs([0.0, 1.0])
    assert bool(torch.isfinite(out).all())


def test_centered_log_probs_reject_rank_two():
    with pytest.raises(ValueError, match="probs must be a rank-1 vector"):
        centered_log_probs_from_probs(torch.zeros((2, 2)))


def test_centered_log_probs_reject_non_finite():
    with pytest.raises(ValueError, match="contain NaN or Inf"):
        centered_log_probs_from_probs([0.5, float("nan")])


# --------------------------------------------------------------------------
# solve_ridge_projection
# --------------------------------------------------------------------------


def test_ridge_solve_recovers_an_identity_system():
    q, stats = solve_ridge_projection(torch.eye(3), torch.tensor([1.0, -2.0, 0.5]), ridge=1e-8)
    assert q.tolist() == pytest.approx([1.0, -2.0, 0.5], abs=1e-5)
    assert stats["event_dim"] == 3
    assert stats["controller_dim"] == 3
    assert stats["relative_residual"] < 1e-4


def test_ridge_solve_reports_residual_for_rank_deficient_systems():
    B = torch.tensor([[1.0], [0.0]])  # cannot reach the second coordinate
    _q, stats = solve_ridge_projection(B, torch.tensor([1.0, 5.0]), ridge=1e-6)
    assert stats["relative_residual"] > 0.5


def test_ridge_solve_shapes():
    B = torch.randn(4, 2)
    q, stats = solve_ridge_projection(B, torch.randn(4), ridge=1e-3)
    assert q.shape == (2,)
    assert stats["event_dim"] == 4
    assert stats["controller_dim"] == 2


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_ridge_solve_requires_positive_ridge(bad):
    with pytest.raises(ValueError, match="ridge must be positive"):
        solve_ridge_projection(torch.eye(2), torch.zeros(2), ridge=bad)


def test_ridge_solve_rejects_non_finite_ridge():
    with pytest.raises(ValueError, match="ridge must be finite"):
        solve_ridge_projection(torch.eye(2), torch.zeros(2), ridge=float("nan"))


def test_ridge_solve_rejects_non_matrix_b():
    with pytest.raises(ValueError, match="B must be rank-2"):
        solve_ridge_projection(torch.zeros(3), torch.zeros(3))


def test_ridge_solve_rejects_length_mismatch():
    with pytest.raises(ValueError, match=r"d length must equal B\.shape\[0\]"):
        solve_ridge_projection(torch.eye(3), torch.zeros(2))


def test_ridge_solve_rejects_non_finite_inputs():
    B = torch.eye(2)
    with pytest.raises(ValueError, match="must be finite"):
        solve_ridge_projection(B, torch.tensor([1.0, float("inf")]))


def test_ridge_solve_rejects_zero_dimensions():
    with pytest.raises(ValueError, match="non-zero event and controller dimensions"):
        solve_ridge_projection(torch.zeros((0, 2)), torch.zeros(0))


# --------------------------------------------------------------------------
# split_sentences / verbalize
# --------------------------------------------------------------------------


def test_split_sentences_splits_on_terminal_punctuation():
    assert split_sentences("A one. B two! C three?", 3) == ["A one.", "B two!", "C three?"]


def test_split_sentences_respects_the_cap():
    assert split_sentences("A. B. C. D.", 2) == ["A.", "B."]


def test_split_sentences_truncates_to_max_chars():
    assert split_sentences("abcdefghij. next.", 1, max_chars=4) == ["abcd"]


def test_split_sentences_falls_back_to_whole_text():
    assert split_sentences("no terminal punctuation here", 3) == ["no terminal punctuation here"]


def test_split_sentences_on_empty_text():
    assert split_sentences("", 2) == [""]


def test_split_sentences_on_none():
    assert split_sentences(None, 2) == [""]


def test_split_sentences_flattens_lists():
    assert split_sentences(["first part", "second part"], 1) == ["first part second part"]


def test_split_sentences_flattens_mappings():
    out = split_sentences({"a": "alpha", "b": "beta"}, 1)
    assert "alpha" in out[0]


def test_split_sentences_requires_positive_cap():
    with pytest.raises(ValueError, match="cap must be positive"):
        split_sentences("A. B.", 0)


def test_split_sentences_requires_positive_max_chars():
    with pytest.raises(ValueError, match="max_chars must be positive"):
        split_sentences("A. B.", 2, max_chars=0)


def test_verbalize_format():
    out = verbalize(["e1", "e2"], "the claim")
    assert out == "Evidence:\n- e1\n- e2\nClaim: the claim"


def test_verbalize_drops_blank_spans():
    assert verbalize(["   ", "kept"], "c") == "Evidence:\n- kept\nClaim: c"


def test_verbalize_truncates_spans():
    assert verbalize(["abcdefgh"], "c", max_span_chars=3) == "Evidence:\n- abc\nClaim: c"


def test_verbalize_strips_surrounding_whitespace():
    assert verbalize(["  padded  "], "  claim  ") == "Evidence:\n- padded\nClaim: claim"


def test_verbalize_rejects_all_blank_evidence():
    with pytest.raises(ValueError, match="zero non-empty spans"):
        verbalize(["", "  "], "c")


def test_verbalize_rejects_empty_claim():
    with pytest.raises(ValueError, match="cannot verbalize empty claim"):
        verbalize(["e"], "   ")


def test_verbalize_requires_positive_max_span_chars():
    with pytest.raises(ValueError, match="max_span_chars must be positive"):
        verbalize(["evidence"], "c", max_span_chars=0)


# --------------------------------------------------------------------------
# EvidenceClaim
# --------------------------------------------------------------------------


def test_evidence_claim_normalises_inputs():
    ex = EvidenceClaim("  claim  ", ["  a  ", "", "b"], 1)
    assert ex.claim == "claim"
    assert ex.spans == ("a", "b")
    assert ex.supported is True
    assert ex.metadata == {}


def test_evidence_claim_rejects_empty_claim():
    with pytest.raises(ValueError, match="claim must be non-empty"):
        EvidenceClaim("   ", ["a"], True)


def test_evidence_claim_rejects_empty_spans():
    with pytest.raises(ValueError, match="at least one non-empty span"):
        EvidenceClaim("c", ["", "  "], True)


def test_evidence_claim_keeps_id_and_metadata():
    ex = EvidenceClaim("c", ["a"], False, id="row-7", metadata={"source": "x"})
    assert ex.id == "row-7"
    assert ex.metadata == {"source": "x"}


# --------------------------------------------------------------------------
# make_orderings
# --------------------------------------------------------------------------


def test_first_ordering_is_canonical():
    orderings = make_orderings(4, 3, np.random.default_rng(0))
    assert orderings[0] == [0, 1, 2, 3]
    assert len(orderings) == 3


def test_orderings_are_permutations():
    orderings = make_orderings(5, 6, np.random.default_rng(1))
    assert all(sorted(o) == [0, 1, 2, 3, 4] for o in orderings)


def test_orderings_are_seed_deterministic():
    a = make_orderings(5, 4, np.random.default_rng(7))
    b = make_orderings(5, 4, np.random.default_rng(7))
    assert a == b


def test_single_ordering_is_just_canonical():
    assert make_orderings(3, 1, np.random.default_rng(0)) == [[0, 1, 2]]


def test_make_orderings_requires_positive_arguments():
    with pytest.raises(ValueError, match="n_spans must be positive"):
        make_orderings(0, 2, np.random.default_rng(0))
    with pytest.raises(ValueError, match="num_orderings must be positive"):
        make_orderings(2, 0, np.random.default_rng(0))


# --------------------------------------------------------------------------
# _call_p_yes backend adaptation
# --------------------------------------------------------------------------


def test_backend_receiving_query_and_choices():
    seen = {}

    class Backend:
        def p_yes(self, text, *, query=None, choices=None):
            seen.update(query=query, choices=choices)
            return 0.5

    _call_p_yes(Backend(), "text")
    assert seen["query"] == SUPPORT_QUERY
    assert seen["choices"] == tuple(YESNO)


def test_text_only_backend_is_supported():
    class Backend:
        def p_yes(self, text):
            return 0.42

    assert _call_p_yes(Backend(), "text") == pytest.approx(0.42)


def test_varkw_backend_receives_keywords():
    class Backend:
        def p_yes(self, text, **kwargs):
            return 0.0 if kwargs.get("query") is None else 0.9

    assert _call_p_yes(Backend(), "text") == pytest.approx(0.9)


def test_prefill_cache_backend_path():
    class Backend:
        def prefill_cache(self, text):
            return None, "cache"

        def event_logits_from_cache(self, pkv, query, choices):
            return torch.tensor([2.0, 0.0])

    p = _call_p_yes(Backend(), "text")
    assert p == pytest.approx(math.exp(2) / (math.exp(2) + 1), rel=1e-6)


def test_unsupported_backend_raises_type_error():
    with pytest.raises(TypeError, match="must expose p_yes"):
        _call_p_yes(object(), "text")


def test_out_of_range_probability_is_rejected():
    class Backend:
        def p_yes(self, text, *, query=None, choices=None):
            return 1.5

    with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
        _call_p_yes(Backend(), "text")


def test_choices_must_be_two_non_empty_strings():
    with pytest.raises(ValueError, match="exactly two non-empty strings"):
        _call_p_yes(ConstantBackend(), "text", choices=("only",))
    with pytest.raises(ValueError, match="exactly two non-empty strings"):
        _call_p_yes(ConstantBackend(), "text", choices=("", "no"))


def test_wrong_event_logit_count_is_rejected():
    class Backend:
        def prefill_cache(self, text):
            return None, "cache"

        def event_logits_from_cache(self, pkv, query, choices):
            return torch.tensor([1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match="expected two verifier event logits"):
        _call_p_yes(Backend(), "text")


def test_non_finite_event_logits_are_rejected():
    class Backend:
        def prefill_cache(self, text):
            return None, "cache"

        def event_logits_from_cache(self, pkv, query, choices):
            return torch.tensor([float("nan"), 0.0])

    with pytest.raises(ValueError, match="contain NaN or Inf"):
        _call_p_yes(Backend(), "text")


# --------------------------------------------------------------------------
# score_claim
# --------------------------------------------------------------------------


def test_score_claim_reports_canonical_and_marginal():
    ex = EvidenceClaim("c", ("a", "b"), True, id="x")
    rec = score_claim(ConstantBackend(0.6), ex, row_index=0, num_orderings=4)
    assert rec["status"] == "ok"
    assert rec["id"] == "x"
    assert rec["supported"] == 1
    assert rec["n_spans"] == 2
    assert rec["num_orderings"] == 4
    assert rec["q_canon"] == pytest.approx(0.6)
    assert rec["q_marg"] == pytest.approx(0.6)
    assert rec["q_std"] == pytest.approx(0.0)
    assert rec["isr"] == pytest.approx(0.6)


def test_dispersion_penalty_reduces_isr():
    class Alternating:
        def __init__(self):
            self.n = 0

        def p_yes(self, text, *, query=None, choices=None):
            self.n += 1
            return 0.9 if self.n % 2 else 0.1

    rec = score_claim(Alternating(), EvidenceClaim("c", ("a", "b"), True), row_index=0, num_orderings=4, dispersion_penalty=1.0)
    assert rec["q_std"] > 0.0
    assert rec["isr"] < rec["q_marg"]


def test_zero_dispersion_penalty_makes_isr_equal_marginal():
    class Alternating:
        def __init__(self):
            self.n = 0

        def p_yes(self, text, *, query=None, choices=None):
            self.n += 1
            return 0.9 if self.n % 2 else 0.1

    rec = score_claim(Alternating(), EvidenceClaim("c", ("a", "b"), True), row_index=0, num_orderings=4, dispersion_penalty=0.0)
    assert rec["isr"] == pytest.approx(rec["q_marg"])


def test_score_claim_optional_payloads():
    ex = EvidenceClaim("the claim", ("a", "b"), True)
    rec = score_claim(
        ConstantBackend(),
        ex,
        row_index=0,
        num_orderings=2,
        include_ordering_scores=True,
        include_orderings=True,
        include_raw=True,
    )
    assert len(rec["ordering_scores"]) == 2
    assert len(rec["orderings"]) == 2
    assert rec["claim"] == "the claim"
    assert rec["spans"] == ["a", "b"]


def test_score_claim_omits_optional_payloads_by_default():
    rec = score_claim(ConstantBackend(), EvidenceClaim("c", ("a",), True), row_index=0, num_orderings=1)
    for key in ("ordering_scores", "orderings", "claim", "spans"):
        assert key not in rec


def test_score_claim_uses_batched_backend_when_available():
    class BatchBackend:
        def __init__(self):
            self.batches = 0

        def p_yes_batch(self, texts, *, query=None, choices=None):
            self.batches += 1
            return [0.7] * len(texts)

    backend = BatchBackend()
    rec = score_claim(backend, EvidenceClaim("c", ("a", "b"), True), row_index=0, num_orderings=3)
    assert backend.batches == 1
    assert rec["q_marg"] == pytest.approx(0.7)


def test_score_claim_rejects_non_finite_dispersion_penalty():
    with pytest.raises(ValueError, match="dispersion_penalty must be finite"):
        score_claim(ConstantBackend(), EvidenceClaim("c", ("a",), True), row_index=0, dispersion_penalty=float("nan"))


def test_single_span_skips_controller_fitting():
    rec = score_claim(
        ConstantBackend(), EvidenceClaim("c", ("only",), True), row_index=0, num_orderings=2, fit_controller=True
    )
    assert rec["kv_status"] == "skipped_single_span"


def test_controller_errors_are_captured_per_row():
    rec = score_claim(
        ConstantBackend(), EvidenceClaim("c", ("a", "b"), True), row_index=0, num_orderings=2, fit_controller=True
    )
    assert rec["kv_status"] == "error"
    assert "kv_error" in rec


def test_strict_controller_errors_propagate():
    with pytest.raises(ISROptionalDependencyError):
        score_claim(
            ConstantBackend(),
            EvidenceClaim("c", ("a", "b"), True),
            row_index=0,
            num_orderings=2,
            fit_controller=True,
            strict_controller_errors=True,
        )


def test_backend_kv_debias_hook_is_preferred():
    class Backend(ConstantBackend):
        def kv_debias_probability(self, text, q_marg, **kwargs):
            from ntkmirror.isr import KVDebiasResult

            return KVDebiasResult(
                q_kv=0.77,
                delta_norm=0.1,
                delta_clipped=False,
                event_dim=2,
                controller_dim=2,
                ridge=1e-3,
                max_delta_norm=10.0,
            )

    rec = score_claim(Backend(), EvidenceClaim("c", ("a", "b"), True), row_index=0, num_orderings=2, fit_controller=True)
    assert rec["kv_status"] == "ok"
    assert rec["q_kv"] == pytest.approx(0.77)


# --------------------------------------------------------------------------
# run_isr_auc
# --------------------------------------------------------------------------


def _examples(n=4):
    return [EvidenceClaim(f"claim {i}", ("a", "b"), i % 2 == 0) for i in range(n)]


def test_run_isr_auc_result_envelope():
    out = run_isr_auc(ConstantBackend(), _examples(), num_orderings=2)
    assert out["feature"] == "isr_kv_order_debias_auc"
    assert out["n_loaded"] == 4
    assert out["n_scored"] == 4
    assert out["shard"] == 0
    assert out["nshards"] == 1
    assert out["num_orderings"] == 2
    assert out["query"] == SUPPORT_QUERY
    assert out["choices"] == list(YESNO)
    assert out["fit_controller"] is False
    assert "schema_version" in out
    assert out["summary"]["n_ok"] == 4


def test_run_isr_auc_rejects_empty_examples():
    with pytest.raises(ValueError, match="examples must be non-empty"):
        run_isr_auc(ConstantBackend(), [])


def test_run_isr_auc_shards_by_index():
    out = run_isr_auc(ConstantBackend(), _examples(4), num_orderings=1, shard=0, nshards=2)
    assert out["n_scored"] == 2
    assert [r["row_index"] for r in out["rows"]] == [0, 2]

    out = run_isr_auc(ConstantBackend(), _examples(4), num_orderings=1, shard=1, nshards=2)
    assert [r["row_index"] for r in out["rows"]] == [1, 3]


def test_run_isr_auc_rejects_shard_out_of_range():
    with pytest.raises(ValueError, match=r"shard must be in \[0, nshards\)"):
        run_isr_auc(ConstantBackend(), _examples(2), nshards=2, shard=2)
    with pytest.raises(ValueError, match=r"shard must be in \[0, nshards\)"):
        run_isr_auc(ConstantBackend(), _examples(2), nshards=2, shard=-1)


def test_run_isr_auc_rejects_empty_shard():
    with pytest.raises(ValueError, match="selected shard contains no examples"):
        run_isr_auc(ConstantBackend(), _examples(1), nshards=4, shard=3)


def test_run_isr_auc_rejects_non_positive_nshards():
    with pytest.raises(ValueError, match="nshards must be positive"):
        run_isr_auc(ConstantBackend(), _examples(2), nshards=0)


def test_run_isr_auc_rejects_non_positive_orderings():
    with pytest.raises(ValueError, match="num_orderings must be positive"):
        run_isr_auc(ConstantBackend(), _examples(2), num_orderings=0)


def test_run_isr_auc_invokes_the_progress_callback():
    seen: list[tuple[int, int]] = []
    run_isr_auc(
        ConstantBackend(),
        _examples(3),
        num_orderings=1,
        progress_callback=lambda done, total, elapsed: seen.append((done, total)),
    )
    assert seen == [(1, 3), (2, 3), (3, 3)]


def test_run_isr_auc_is_json_serialisable():
    json.dumps(run_isr_auc(ConstantBackend(), _examples(2), num_orderings=1))


# --------------------------------------------------------------------------
# label parsing
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label", ["support", "supported", "supports", "true", "yes", "entails", "entailed", "SUPPORTED", " Supported "]
)
def test_supported_label_strings(label):
    assert _parse_label_string(label, path=Path("x"), line=1) is True


@pytest.mark.parametrize(
    "label",
    ["unsupported", "not_supported", "not-supported", "not supported", "refute", "refuted", "false", "no", "hallucinated", "hallu"],
)
def test_refuted_label_strings(label):
    assert _parse_label_string(label, path=Path("x"), line=1) is False


def test_unknown_label_is_rejected():
    with pytest.raises(ValueError, match="unsupported ISR label"):
        _parse_label_string("maybe", path=Path("x"), line=3)


# --------------------------------------------------------------------------
# load_evidence_claims_jsonl
# --------------------------------------------------------------------------


def _jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_load_spans_rows(tmp_path: Path):
    path = _jsonl(tmp_path / "c.jsonl", [{"claim": "c", "spans": ["a", "b"], "supported": True}])
    (row,) = load_evidence_claims_jsonl(path)
    assert row.spans == ("a", "b")
    assert row.supported is True


def test_load_evidence_string_is_sentence_split(tmp_path: Path):
    path = _jsonl(tmp_path / "c.jsonl", [{"claim": "c", "evidence": "One. Two. Three.", "label": "refuted"}])
    (row,) = load_evidence_claims_jsonl(path, cap_spans=2)
    assert row.spans == ("One.", "Two.")
    assert row.supported is False


def test_load_caps_spans(tmp_path: Path):
    path = _jsonl(tmp_path / "c.jsonl", [{"claim": "c", "spans": ["a", "b", "c", "d"], "supported": True}])
    (row,) = load_evidence_claims_jsonl(path, cap_spans=2)
    assert len(row.spans) == 2


def test_load_defaults_id_to_line_number(tmp_path: Path):
    path = _jsonl(
        tmp_path / "c.jsonl",
        [{"claim": "a", "spans": ["x"], "supported": True}, {"claim": "b", "spans": ["y"], "supported": False}],
    )
    rows = load_evidence_claims_jsonl(path)
    assert [r.id for r in rows] == [1, 2]


def test_load_preserves_explicit_id(tmp_path: Path):
    path = _jsonl(tmp_path / "c.jsonl", [{"id": "custom", "claim": "c", "spans": ["x"], "supported": True}])
    assert load_evidence_claims_jsonl(path)[0].id == "custom"


def test_load_collects_extra_keys_as_metadata(tmp_path: Path):
    path = _jsonl(
        tmp_path / "c.jsonl", [{"claim": "c", "spans": ["x"], "supported": True, "source": "wiki", "split": "dev"}]
    )
    meta = load_evidence_claims_jsonl(path)[0].metadata
    assert meta["source"] == "wiki"
    assert meta["split"] == "dev"
    assert "claim" not in meta


@pytest.mark.parametrize("value,expected", [(1, True), (0, False), (True, True), (False, False)])
def test_load_accepts_numeric_supported(tmp_path: Path, value, expected):
    path = _jsonl(tmp_path / "c.jsonl", [{"claim": "c", "spans": ["x"], "supported": value}])
    assert load_evidence_claims_jsonl(path)[0].supported is expected


def test_load_accepts_string_supported(tmp_path: Path):
    path = _jsonl(tmp_path / "c.jsonl", [{"claim": "c", "spans": ["x"], "supported": "refuted"}])
    assert load_evidence_claims_jsonl(path)[0].supported is False


def test_load_skips_blank_lines(tmp_path: Path):
    path = tmp_path / "c.jsonl"
    path.write_text('\n{"claim": "c", "spans": ["x"], "supported": true}\n\n', encoding="utf-8")
    assert len(load_evidence_claims_jsonl(path)) == 1


def test_load_rejects_empty_file(tmp_path: Path):
    path = tmp_path / "c.jsonl"
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no ISR rows found"):
        load_evidence_claims_jsonl(path)


def test_load_reports_invalid_json_line(tmp_path: Path):
    path = tmp_path / "c.jsonl"
    path.write_text("{oops}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"c\.jsonl:1 invalid JSON"):
        load_evidence_claims_jsonl(path)


def test_load_rejects_non_object_row(tmp_path: Path):
    path = tmp_path / "c.jsonl"
    path.write_text("[1]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="row must be an object"):
        load_evidence_claims_jsonl(path)


def test_load_rejects_non_string_claim(tmp_path: Path):
    path = _jsonl(tmp_path / "c.jsonl", [{"claim": 5, "spans": ["x"], "supported": True}])
    with pytest.raises(ValueError, match="claim must be a string"):
        load_evidence_claims_jsonl(path)


def test_load_rejects_string_spans(tmp_path: Path):
    path = _jsonl(tmp_path / "c.jsonl", [{"claim": "c", "spans": "not a list", "supported": True}])
    with pytest.raises(ValueError, match="spans must be a list of strings"):
        load_evidence_claims_jsonl(path)


def test_load_requires_spans_or_evidence(tmp_path: Path):
    path = _jsonl(tmp_path / "c.jsonl", [{"claim": "c", "supported": True}])
    with pytest.raises(ValueError, match="must contain spans or evidence"):
        load_evidence_claims_jsonl(path)


def test_load_requires_a_label(tmp_path: Path):
    path = _jsonl(tmp_path / "c.jsonl", [{"claim": "c", "spans": ["x"]}])
    with pytest.raises(ValueError, match="must contain supported or label"):
        load_evidence_claims_jsonl(path)


def test_load_rejects_unusable_supported_type(tmp_path: Path):
    path = _jsonl(tmp_path / "c.jsonl", [{"claim": "c", "spans": ["x"], "supported": {"a": 1}}])
    with pytest.raises(ValueError, match=r"supported must be bool, 0/1, or a supported/refuted label string"):
        load_evidence_claims_jsonl(path)


# --------------------------------------------------------------------------
# atomic_write_json
# --------------------------------------------------------------------------


def test_atomic_write_creates_parents_and_roundtrips(tmp_path: Path):
    out = tmp_path / "deep" / "nested" / "o.json"
    atomic_write_json(out, {"b": 1, "a": {"nested": True}})
    assert json.loads(out.read_text(encoding="utf-8")) == {"b": 1, "a": {"nested": True}}


def test_atomic_write_sorts_keys_and_ends_with_newline(tmp_path: Path):
    out = tmp_path / "o.json"
    atomic_write_json(out, {"z": 1, "a": 2})
    text = out.read_text(encoding="utf-8")
    assert text.index('"a"') < text.index('"z"')
    assert text.endswith("\n")


def test_atomic_write_overwrites_and_leaves_no_temp_files(tmp_path: Path):
    out = tmp_path / "o.json"
    atomic_write_json(out, {"v": 1})
    atomic_write_json(out, {"v": 2})
    assert json.loads(out.read_text(encoding="utf-8")) == {"v": 2}
    assert [p.name for p in tmp_path.iterdir()] == ["o.json"]


def test_atomic_write_preserves_non_ascii(tmp_path: Path):
    out = tmp_path / "o.json"
    atomic_write_json(out, {"k": "caf\u00e9"})
    assert "caf\u00e9" in out.read_text(encoding="utf-8")
