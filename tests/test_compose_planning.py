"""Tests for ntkmirror.compose beyond basic gate addition.

Composition is the activation-space analogue of adding task vectors: because
the intervention is ``h' = exp(s) h``, adding signed log-gates multiplies the
underlying channel scales. The planning helpers exist to surface mechanical
risk (box clipping, opposing-sign overlap, negative gate cosine) before a
composed controller is ever attached.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from ntkmirror.compose import (
    assert_compatible,
    compose_states,
    composition_plan,
    composition_report,
    dense_gate_vector,
    gate_values,
    pair_report,
    save_report,
    state_from_values,
)
from ntkmirror.controller import SignedLogMaskState

MAX_LOG_GATE = 0.1


def _raw_for(signed: float, max_log_gate: float = MAX_LOG_GATE) -> float:
    """Inverse of ``max_log_gate * tanh(raw)``."""
    return math.atanh(max(-0.999999, min(0.999999, signed / max_log_gate)))


def _state(pairs: dict[tuple[int, int], float], *, max_log_gate: float = MAX_LOG_GATE, **kwargs):
    keys = sorted(pairs)
    base = {
        "layer_path": "model.layers",
        "n_layers": 2,
        "hidden_size": 4,
        "layer_indices": torch.tensor([k[0] for k in keys], dtype=torch.long),
        "channel_indices": torch.tensor([k[1] for k in keys], dtype=torch.long),
        "raw": torch.tensor([_raw_for(pairs[k], max_log_gate) for k in keys], dtype=torch.float32),
        "max_log_gate": max_log_gate,
    }
    base.update(kwargs)
    return SignedLogMaskState(**base)


# --------------------------------------------------------------------------
# gate_values
# --------------------------------------------------------------------------


def test_gate_values_applies_bounded_tanh_parameterisation():
    st = _state({(0, 1): 0.05})
    assert gate_values(st)[(0, 1)] == pytest.approx(0.05, abs=1e-6)


def test_gate_values_keys_are_layer_channel_pairs():
    st = _state({(0, 1): 0.02, (1, 3): -0.03})
    assert set(gate_values(st)) == {(0, 1), (1, 3)}


def test_gate_values_are_bounded_by_max_log_gate():
    st = _state({(0, 1): 999.0})
    assert abs(gate_values(st)[(0, 1)]) <= MAX_LOG_GATE + 1e-9


# --------------------------------------------------------------------------
# state_from_values
# --------------------------------------------------------------------------


def test_state_from_values_roundtrips_through_atanh():
    template = _state({(0, 1): 0.01})
    st = state_from_values({(0, 1): 0.04, (1, 2): -0.06}, template=template, max_log_gate=MAX_LOG_GATE)
    vals = gate_values(st)
    assert vals[(0, 1)] == pytest.approx(0.04, abs=1e-5)
    assert vals[(1, 2)] == pytest.approx(-0.06, abs=1e-5)


def test_state_from_values_clips_to_budget():
    template = _state({(0, 1): 0.01})
    st = state_from_values({(0, 1): 5.0}, template=template, max_log_gate=MAX_LOG_GATE)
    assert gate_values(st)[(0, 1)] == pytest.approx(MAX_LOG_GATE, abs=1e-4)


def test_state_from_values_inherits_template_geometry():
    template = _state({(0, 1): 0.01}, hook_site="layer_input")
    st = state_from_values({(0, 1): 0.02}, template=template, max_log_gate=MAX_LOG_GATE)
    assert st.layer_path == template.layer_path
    assert st.n_layers == template.n_layers
    assert st.hidden_size == template.hidden_size
    assert st.hook_site == "layer_input"


def test_state_from_values_merges_metadata():
    template = _state({(0, 1): 0.01}, metadata={"a": 1})
    st = state_from_values(
        {(0, 1): 0.02}, template=template, max_log_gate=MAX_LOG_GATE, metadata={"b": 2}
    )
    assert st.metadata["a"] == 1
    assert st.metadata["b"] == 2


def test_state_from_values_sets_created_at():
    template = _state({(0, 1): 0.01})
    st = state_from_values({(0, 1): 0.02}, template=template, max_log_gate=MAX_LOG_GATE)
    assert st.created_at is not None


def test_state_from_values_rejects_empty_mapping():
    template = _state({(0, 1): 0.01})
    with pytest.raises(ValueError, match="zero gate values"):
        state_from_values({}, template=template, max_log_gate=MAX_LOG_GATE)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("inf"), float("nan")])
def test_state_from_values_rejects_bad_budget(bad):
    template = _state({(0, 1): 0.01})
    with pytest.raises(ValueError, match="max_log_gate must be finite and positive"):
        state_from_values({(0, 1): 0.02}, template=template, max_log_gate=bad)


# --------------------------------------------------------------------------
# assert_compatible
# --------------------------------------------------------------------------


def test_assert_compatible_rejects_empty_sequence():
    with pytest.raises(ValueError, match="no controller states provided"):
        assert_compatible([])


def test_assert_compatible_accepts_single_state():
    assert_compatible([_state({(0, 1): 0.01})])


def test_assert_compatible_rejects_hidden_size_mismatch():
    a = _state({(0, 1): 0.01})
    b = _state({(0, 1): 0.01}, hidden_size=8)
    with pytest.raises(ValueError, match="hidden_size"):
        assert_compatible([a, b])


def test_assert_compatible_rejects_layer_count_mismatch():
    a = _state({(0, 1): 0.01})
    b = _state({(0, 1): 0.01}, n_layers=5)
    with pytest.raises(ValueError, match="n_layers"):
        assert_compatible([a, b])


def test_assert_compatible_rejects_layer_path_mismatch():
    a = _state({(0, 1): 0.01})
    b = _state({(0, 1): 0.01}, layer_path="transformer.h")
    with pytest.raises(ValueError, match="layer_path"):
        assert_compatible([a, b])


def test_assert_compatible_rejects_identity_conflict():
    a = _state({(0, 1): 0.01}, model_name="m1")
    b = _state({(0, 1): 0.01}, model_name="m2")
    with pytest.raises(ValueError, match="model_name"):
        assert_compatible([a, b])


def test_assert_compatible_rejects_partial_identity():
    a = _state({(0, 1): 0.01}, model_revision=None)
    b = _state({(0, 1): 0.01}, model_revision="abc")
    with pytest.raises(ValueError, match="partial model_revision identity"):
        assert_compatible([a, b])


def test_assert_compatible_allows_uniformly_absent_identity():
    a = _state({(0, 1): 0.01})
    b = _state({(0, 2): 0.01})
    assert_compatible([a, b])


# --------------------------------------------------------------------------
# compose_states
# --------------------------------------------------------------------------


def test_compose_defaults_to_largest_input_budget():
    a = _state({(0, 1): 0.01}, max_log_gate=0.1)
    b = _state({(0, 2): 0.01}, max_log_gate=0.3)
    assert compose_states([a, b]).max_log_gate == pytest.approx(0.3)


def test_compose_applies_weights():
    a = _state({(0, 1): 0.02})
    b = _state({(0, 1): 0.02})
    composed = compose_states([a, b], weights=[0.5, 0.5], max_log_gate=MAX_LOG_GATE)
    assert gate_values(composed)[(0, 1)] == pytest.approx(0.02, abs=1e-5)


def test_compose_negative_weight_subtracts():
    a = _state({(0, 1): 0.03})
    b = _state({(0, 1): 0.03})
    composed = compose_states([a, b], weights=[1.0, -1.0], max_log_gate=MAX_LOG_GATE)
    assert gate_values(composed)[(0, 1)] == pytest.approx(0.0, abs=1e-5)


def test_compose_unions_disjoint_gates():
    a = _state({(0, 1): 0.01})
    b = _state({(1, 3): 0.01})
    assert set(gate_values(compose_states([a, b]))) == {(0, 1), (1, 3)}


def test_compose_clips_to_budget():
    a = _state({(0, 1): 0.09})
    b = _state({(0, 1): 0.09})
    composed = compose_states([a, b], max_log_gate=MAX_LOG_GATE)
    assert gate_values(composed)[(0, 1)] == pytest.approx(MAX_LOG_GATE, abs=1e-4)


def test_compose_records_provenance_metadata():
    a = _state({(0, 1): 0.01})
    b = _state({(0, 2): 0.01, (1, 3): 0.01})
    composed = compose_states([a, b], weights=[1.0, 2.0])
    meta = composed.metadata["composition"]
    assert meta["n_inputs"] == 2
    assert meta["weights"] == [1.0, 2.0]
    assert meta["input_gate_counts"] == [1, 2]


def test_compose_rejects_weight_count_mismatch():
    a = _state({(0, 1): 0.01})
    b = _state({(0, 2): 0.01})
    with pytest.raises(ValueError, match="number of weights must match"):
        compose_states([a, b], weights=[1.0])


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_compose_rejects_non_finite_weights(bad):
    a = _state({(0, 1): 0.01})
    with pytest.raises(ValueError, match="weights must be finite"):
        compose_states([a], weights=[bad])


def test_compose_rejects_bad_explicit_budget():
    a = _state({(0, 1): 0.01})
    with pytest.raises(ValueError, match="max_log_gate must be finite and positive"):
        compose_states([a], max_log_gate=0.0)


# --------------------------------------------------------------------------
# dense_gate_vector / pair_report
# --------------------------------------------------------------------------


def test_dense_gate_vector_shape_and_placement():
    st = _state({(1, 3): 0.05})
    v = dense_gate_vector(st)
    assert v.shape == (2 * 4,)
    assert v[1 * 4 + 3] == pytest.approx(0.05, abs=1e-6)
    assert float(v.abs().sum()) == pytest.approx(0.05, abs=1e-6)


def test_pair_report_identical_states_have_unit_cosine():
    a = _state({(0, 1): 0.05, (1, 2): -0.02})
    r = pair_report(a, a)
    assert r["gate_cosine"] == pytest.approx(1.0, abs=1e-6)
    assert r["jaccard"] == pytest.approx(1.0)
    assert r["opposing_overlap_gates"] == 0.0


def test_pair_report_opposite_states_have_negative_cosine():
    a = _state({(0, 1): 0.05})
    b = _state({(0, 1): -0.05})
    r = pair_report(a, b)
    assert r["gate_cosine"] == pytest.approx(-1.0, abs=1e-6)
    assert r["opposing_overlap_gates"] == 1.0
    assert r["opposing_overlap_fraction"] == pytest.approx(1.0)


def test_pair_report_disjoint_states_are_orthogonal():
    a = _state({(0, 1): 0.05})
    b = _state({(1, 2): 0.05})
    r = pair_report(a, b)
    assert r["gate_cosine"] == pytest.approx(0.0)
    assert r["overlap_gates"] == 0.0
    assert r["union_gates"] == 2.0
    assert r["jaccard"] == pytest.approx(0.0)
    assert r["opposing_overlap_fraction"] == pytest.approx(0.0)


def test_pair_report_partial_overlap_jaccard():
    a = _state({(0, 1): 0.05, (0, 2): 0.05})
    b = _state({(0, 2): 0.05, (1, 3): 0.05})
    r = pair_report(a, b)
    assert r["overlap_gates"] == 1.0
    assert r["union_gates"] == 3.0
    assert r["jaccard"] == pytest.approx(1 / 3)


# --------------------------------------------------------------------------
# composition_report
# --------------------------------------------------------------------------


def test_composition_report_lists_controllers_and_pairs():
    a = _state({(0, 1): 0.05})
    b = _state({(1, 2): 0.05})
    c = _state({(0, 3): 0.05})
    report = composition_report(["a.pt", "b.pt", "c.pt"], [a, b, c])
    assert [row["path"] for row in report["controllers"]] == ["a.pt", "b.pt", "c.pt"]
    assert all(row["n_gates"] == 1 for row in report["controllers"])
    assert len(report["pairs"]) == 3  # 3 choose 2
    assert {(p["i"], p["j"]) for p in report["pairs"]} == {(0, 1), (0, 2), (1, 2)}


def test_composition_report_records_l2_and_identity():
    a = _state({(0, 1): 0.05}, model_name="m", model_revision="r")
    row = composition_report(["a.pt"], [a])["controllers"][0]
    assert row["l2"] == pytest.approx(0.05, abs=1e-6)
    assert row["model_name"] == "m"
    assert row["model_revision"] == "r"
    assert row["hook_site"] == "layer_output"
    assert row["theory_version"] == "activation_control"


# --------------------------------------------------------------------------
# composition_plan
# --------------------------------------------------------------------------


def test_plan_is_ok_for_disjoint_small_controllers():
    a = _state({(0, 1): 0.01})
    b = _state({(1, 2): 0.01})
    plan = composition_plan(["a.pt", "b.pt"], [a, b])["composition_plan"]
    assert plan["ok"] is True
    assert plan["warnings"] == []
    assert plan["union_gates"] == 2
    assert plan["preclip_exceeding_gates"] == 0
    assert plan["preclip_saturation_fraction"] == pytest.approx(0.0)


def test_plan_warns_on_clipping_without_sign_conflict():
    a = _state({(0, 1): 0.09})
    b = _state({(0, 1): 0.09})
    plan = composition_plan(["a.pt", "b.pt"], [a, b], max_log_gate=MAX_LOG_GATE)["composition_plan"]
    codes = {w["code"] for w in plan["warnings"]}
    assert codes == {"composition-clips"}
    assert plan["ok"] is False
    assert plan["preclip_exceeding_gates"] == 1
    assert plan["preclip_saturation_fraction"] == pytest.approx(1.0)


def test_plan_warns_on_opposing_overlap_and_negative_cosine():
    a = _state({(0, 1): 0.05})
    b = _state({(0, 1): -0.05})
    plan = composition_plan(["a.pt", "b.pt"], [a, b])["composition_plan"]
    codes = {w["code"] for w in plan["warnings"]}
    assert "opposing-overlap" in codes
    assert "negative-gate-cosine" in codes
    assert plan["ok"] is False


def test_plan_thresholds_are_tunable():
    a = _state({(0, 1): 0.05})
    b = _state({(0, 1): -0.05})
    plan = composition_plan(
        ["a.pt", "b.pt"],
        [a, b],
        opposing_overlap_warn_fraction=1.5,
        cosine_warn_below=-2.0,
    )["composition_plan"]
    assert plan["warnings"] == []
    assert plan["ok"] is True


def test_plan_saturation_threshold_is_tunable():
    a = _state({(0, 1): 0.09})
    b = _state({(0, 1): 0.09})
    plan = composition_plan(
        ["a.pt", "b.pt"], [a, b], max_log_gate=MAX_LOG_GATE, saturation_warn_fraction=1.0
    )["composition_plan"]
    assert plan["warnings"] == []


def test_plan_records_weights_and_budget():
    a = _state({(0, 1): 0.01})
    b = _state({(1, 2): 0.01})
    plan = composition_plan(["a.pt", "b.pt"], [a, b], weights=[0.5, 2.0])["composition_plan"]
    assert plan["weights"] == [0.5, 2.0]
    assert plan["max_log_gate"] == pytest.approx(MAX_LOG_GATE)


def test_plan_embeds_the_full_composition_report():
    a = _state({(0, 1): 0.01})
    b = _state({(1, 2): 0.01})
    report = composition_plan(["a.pt", "b.pt"], [a, b])
    assert "controllers" in report
    assert "pairs" in report
    assert "composition_plan" in report


def test_plan_rejects_path_state_length_mismatch():
    a = _state({(0, 1): 0.01})
    b = _state({(1, 2): 0.01})
    with pytest.raises(ValueError, match="same length"):
        composition_plan(["only-one.pt"], [a, b])


def test_plan_rejects_weight_count_mismatch():
    a = _state({(0, 1): 0.01})
    b = _state({(1, 2): 0.01})
    with pytest.raises(ValueError, match="number of weights must match"):
        composition_plan(["a.pt", "b.pt"], [a, b], weights=[1.0])


def test_plan_rejects_non_finite_weights():
    a = _state({(0, 1): 0.01})
    with pytest.raises(ValueError, match="weights must be finite"):
        composition_plan(["a.pt"], [a], weights=[float("nan")])


def test_plan_weights_can_trigger_clipping():
    a = _state({(0, 1): 0.05})
    plan = composition_plan(["a.pt"], [a], weights=[10.0], max_log_gate=MAX_LOG_GATE)["composition_plan"]
    assert plan["preclip_exceeding_gates"] == 1
    assert {w["code"] for w in plan["warnings"]} == {"composition-clips"}


# --------------------------------------------------------------------------
# save_report
# --------------------------------------------------------------------------


def test_save_report_writes_sorted_json_and_creates_parents(tmp_path: Path):
    out = tmp_path / "nested" / "report.json"
    save_report(out, {"b": 1, "a": 2})
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert json.loads(text) == {"b": 1, "a": 2}
    assert text.index('"a"') < text.index('"b"')  # sort_keys=True


def test_save_report_roundtrips_a_real_plan(tmp_path: Path):
    a = _state({(0, 1): 0.01})
    b = _state({(1, 2): 0.01})
    out = tmp_path / "plan.json"
    save_report(out, composition_plan(["a.pt", "b.pt"], [a, b]))
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["composition_plan"]["ok"] is True
