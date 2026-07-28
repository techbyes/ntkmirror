"""Tests for ntkmirror.artifacts: summaries, linting, cards, and the doctor.

The linter is the admission gate for controllers entering a memory store or a
deployment registry, so the severity of each finding is part of its contract:
``error`` fails admission, ``warning``/``info`` do not.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from _toys import ToyCausalLM, ToyTokenizer
from torch import nn

from ntkmirror.artifacts import (
    LintIssue,
    controller_summary,
    doctor_model,
    lint_controller,
    lint_state,
    write_controller_card,
)
from ntkmirror.controller import SignedLogMaskState


def _state(**kwargs):
    base = {
        "layer_path": "model.layers",
        "n_layers": 3,
        "hidden_size": 8,
        "layer_indices": torch.tensor([0, 1], dtype=torch.long),
        "channel_indices": torch.tensor([1, 2], dtype=torch.long),
        "raw": torch.tensor([0.5, -0.5], dtype=torch.float32),
        "max_log_gate": 0.1,
        "model_name": "toy-model",
        "model_revision": "rev-1",
        "tokenizer_name": "toy-tokenizer",
        "tokenizer_revision": "tok-rev-1",
    }
    base.update(kwargs)
    return SignedLogMaskState(**base)


def _codes(issues) -> set[str]:
    return {i.code if isinstance(i, LintIssue) else i["code"] for i in issues}


def _severity(issues, code) -> str:
    for i in issues:
        obj = i.to_dict() if isinstance(i, LintIssue) else i
        if obj["code"] == code:
            return obj["severity"]
    raise AssertionError(f"no issue with code {code}")


# --------------------------------------------------------------------------
# LintIssue
# --------------------------------------------------------------------------


def test_lint_issue_to_dict():
    issue = LintIssue("warning", "some-code", "message", "path.pt")
    assert issue.to_dict() == {
        "severity": "warning",
        "code": "some-code",
        "message": "message",
        "path": "path.pt",
    }


def test_lint_issue_path_defaults_to_none():
    assert LintIssue("info", "c", "m").to_dict()["path"] is None


# --------------------------------------------------------------------------
# controller_summary
# --------------------------------------------------------------------------


def test_summary_reports_schema_and_geometry():
    s = controller_summary(_state())
    assert s["schema_version"] == 2
    assert s["n_gates"] == 2
    assert s["layer_path"] == "model.layers"
    assert s["n_layers"] == 3
    assert s["hidden_size"] == 8
    assert s["hook_site"] == "layer_output"
    assert s["theory_version"] == "activation_control"
    assert s["max_log_gate"] == pytest.approx(0.1)


def test_summary_reports_identity():
    s = controller_summary(_state())
    assert s["model_name"] == "toy-model"
    assert s["model_revision"] == "rev-1"
    assert s["tokenizer_name"] == "toy-tokenizer"
    assert s["tokenizer_revision"] == "tok-rev-1"


def test_summary_gate_statistics_signs():
    s = controller_summary(_state(raw=torch.tensor([1.0, -1.0])))["signed_log_gate"]
    assert s["positive"] == 1
    assert s["negative"] == 1
    assert s["zero"] == 0


def test_summary_counts_zero_gates():
    s = controller_summary(_state(raw=torch.tensor([0.0, 0.0])))["signed_log_gate"]
    assert s["zero"] == 2
    assert s["l1"] == pytest.approx(0.0)
    assert s["l2"] == pytest.approx(0.0)


def test_summary_norms_and_extremes():
    s = controller_summary(_state(raw=torch.tensor([10.0, -10.0]), max_log_gate=0.1))["signed_log_gate"]
    assert s["max_abs"] == pytest.approx(0.1, abs=1e-5)
    assert s["mean_abs"] == pytest.approx(0.1, abs=1e-5)
    assert s["l1"] == pytest.approx(0.2, abs=1e-5)
    assert s["l2"] == pytest.approx(math.sqrt(2) * 0.1, abs=1e-5)


def test_summary_saturation_fraction():
    saturated = controller_summary(_state(raw=torch.tensor([10.0, 10.0])))["signed_log_gate"]
    assert saturated["saturation_fraction_98pct"] == pytest.approx(1.0)
    relaxed = controller_summary(_state(raw=torch.tensor([0.01, 0.01])))["signed_log_gate"]
    assert relaxed["saturation_fraction_98pct"] == pytest.approx(0.0)


def test_summary_layer_histogram_uses_string_keys():
    s = controller_summary(
        _state(
            layer_indices=torch.tensor([0, 0, 2]),
            channel_indices=torch.tensor([1, 2, 3]),
            raw=torch.tensor([0.1, 0.1, 0.1]),
        )
    )
    assert s["layer_histogram"] == {"0": 2, "2": 1}


def test_summary_is_json_serialisable():
    json.dumps(controller_summary(_state()))


# --------------------------------------------------------------------------
# lint_state
# --------------------------------------------------------------------------


def test_lint_clean_controller_only_reports_info():
    issues = lint_state(
        _state(raw=torch.tensor([0.01, -0.01]), metadata={"eval": {}, "safety": {}})
    )
    assert _codes(issues) == set()


def test_lint_flags_missing_revisions_as_warnings_by_default():
    issues = lint_state(_state(model_revision=None, tokenizer_revision=None))
    assert "missing-model-revision" in _codes(issues)
    assert "missing-tokenizer-revision" in _codes(issues)
    assert _severity(issues, "missing-model-revision") == "warning"


def test_require_revision_escalates_to_error():
    issues = lint_state(_state(model_revision=None), require_revision=True)
    assert _severity(issues, "missing-model-revision") == "error"


def test_empty_string_revision_counts_as_missing():
    issues = lint_state(_state(model_revision=""))
    assert "missing-model-revision" in _codes(issues)


def test_lint_flags_missing_names():
    issues = lint_state(_state(model_name=None, tokenizer_name=None))
    assert "missing-model-name" in _codes(issues)
    assert "missing-tokenizer-name" in _codes(issues)


def test_lint_flags_high_saturation():
    issues = lint_state(_state(raw=torch.tensor([10.0, 10.0])))
    assert "high-saturation" in _codes(issues)
    assert _severity(issues, "high-saturation") == "warning"


def test_saturation_threshold_is_tunable():
    issues = lint_state(_state(raw=torch.tensor([10.0, 10.0])), max_saturation_fraction=1.0)
    assert "high-saturation" not in _codes(issues)


def test_lint_flags_layer_concentration():
    issues = lint_state(
        _state(
            layer_indices=torch.tensor([0, 0, 0, 1]),
            channel_indices=torch.tensor([1, 2, 3, 4]),
            raw=torch.tensor([0.01, 0.01, 0.01, 0.01]),
        ),
        max_layer_fraction=0.5,
    )
    assert "layer-concentrated" in _codes(issues)
    assert _severity(issues, "layer-concentrated") == "info"


def test_single_gate_controller_is_not_flagged_as_concentrated():
    issues = lint_state(
        _state(
            layer_indices=torch.tensor([0]),
            channel_indices=torch.tensor([1]),
            raw=torch.tensor([0.01]),
        )
    )
    assert "layer-concentrated" not in _codes(issues)


def test_lint_flags_missing_eval_and_safety_metadata():
    issues = lint_state(_state(raw=torch.tensor([0.01, 0.01])))
    assert "missing-eval-report" in _codes(issues)
    assert "missing-safety-report" in _codes(issues)
    assert _severity(issues, "missing-eval-report") == "info"


@pytest.mark.parametrize("key", ["eval", "eval_report"])
def test_either_eval_metadata_key_satisfies_the_check(key):
    issues = lint_state(_state(raw=torch.tensor([0.01, 0.01]), metadata={key: {}}))
    assert "missing-eval-report" not in _codes(issues)


@pytest.mark.parametrize("key", ["safety", "safety_report"])
def test_either_safety_metadata_key_satisfies_the_check(key):
    issues = lint_state(_state(raw=torch.tensor([0.01, 0.01]), metadata={key: {}}))
    assert "missing-safety-report" not in _codes(issues)


def test_lint_records_the_path_on_every_issue():
    issues = lint_state(_state(model_revision=None), path="some/controller.pt")
    assert all(i.to_dict()["path"] == "some/controller.pt" for i in issues)


# --------------------------------------------------------------------------
# lint_controller
# --------------------------------------------------------------------------


def test_lint_controller_passes_on_a_valid_artifact(tmp_path: Path):
    path = tmp_path / "c.pt"
    _state(raw=torch.tensor([0.01, 0.01])).save(path)
    report = lint_controller(path)
    assert report["status"] == "pass"
    assert report["path"] == str(path)
    assert report["summary"]["n_gates"] == 2


def test_lint_controller_fails_closed_on_a_missing_file(tmp_path: Path):
    report = lint_controller(tmp_path / "nope.pt")
    assert report["status"] == "fail"
    assert report["summary"] is None
    assert _codes(report["issues"]) == {"load-failed"}


def test_lint_controller_fails_on_a_corrupt_payload(tmp_path: Path):
    path = tmp_path / "bad.pt"
    torch.save({"schema_version": 999}, path)
    report = lint_controller(path)
    assert report["status"] == "fail"
    assert _codes(report["issues"]) == {"load-failed"}


def test_lint_controller_fails_on_a_non_torch_file(tmp_path: Path):
    path = tmp_path / "notes.txt"
    path.write_text("not a controller", encoding="utf-8")
    assert lint_controller(path)["status"] == "fail"


def test_lint_controller_require_revision_can_fail_admission(tmp_path: Path):
    path = tmp_path / "c.pt"
    _state(model_revision=None, raw=torch.tensor([0.01, 0.01])).save(path)
    assert lint_controller(path)["status"] == "pass"
    assert lint_controller(path, require_revision=True)["status"] == "fail"


def test_lint_controller_enforces_max_gates(tmp_path: Path):
    path = tmp_path / "c.pt"
    _state(raw=torch.tensor([0.01, 0.01])).save(path)
    report = lint_controller(path, max_gates=1)
    assert report["status"] == "fail"
    assert _codes(report["issues"]) == {"load-failed"}


def test_lint_controller_report_is_json_serialisable(tmp_path: Path):
    path = tmp_path / "c.pt"
    _state().save(path)
    json.dumps(lint_controller(path))


# --------------------------------------------------------------------------
# write_controller_card
# --------------------------------------------------------------------------


def test_card_contains_core_sections(tmp_path: Path):
    ctrl = tmp_path / "c.pt"
    _state().save(ctrl)
    out = tmp_path / "card.md"
    result = write_controller_card(ctrl, out)
    assert result["card"] == str(out)
    text = out.read_text(encoding="utf-8")
    for heading in (
        "# ntkmirror controller card",
        "## Intended use",
        "## Limitations and trust boundary",
        "## Gate statistics",
        "## Layer histogram",
        "## Lint findings",
    ):
        assert heading in text


def test_card_records_identity_and_gate_count(tmp_path: Path):
    ctrl = tmp_path / "c.pt"
    _state().save(ctrl)
    out = tmp_path / "card.md"
    write_controller_card(ctrl, out)
    text = out.read_text(encoding="utf-8")
    assert "toy-model" in text
    assert "rev-1" in text
    assert "toy-tokenizer" in text
    assert "`layer_output`" in text
    assert "- Gates: `2`" in text


def test_card_uses_default_disclaimers(tmp_path: Path):
    ctrl = tmp_path / "c.pt"
    _state().save(ctrl)
    out = tmp_path / "card.md"
    write_controller_card(ctrl, out)
    text = out.read_text(encoding="utf-8")
    assert "Not specified" in text
    assert "do not provide factual provenance" in text


def test_card_accepts_custom_prose(tmp_path: Path):
    ctrl = tmp_path / "c.pt"
    _state().save(ctrl)
    out = tmp_path / "card.md"
    write_controller_card(ctrl, out, intended_use="arithmetic help", limitations="toy only")
    text = out.read_text(encoding="utf-8")
    assert "arithmetic help" in text
    assert "toy only" in text


def test_card_embeds_eval_and_safety_reports(tmp_path: Path):
    ctrl = tmp_path / "c.pt"
    _state().save(ctrl)
    out = tmp_path / "card.md"
    write_controller_card(ctrl, out, eval_report={"nll": 1.25}, safety_report={"retain_nll": 2.5})
    text = out.read_text(encoding="utf-8")
    assert "## Evaluation report" in text
    assert "1.25" in text
    assert "## Safety / retention report" in text
    assert "2.5" in text


def test_card_omits_optional_report_sections_when_absent(tmp_path: Path):
    ctrl = tmp_path / "c.pt"
    _state().save(ctrl)
    out = tmp_path / "card.md"
    write_controller_card(ctrl, out)
    text = out.read_text(encoding="utf-8")
    assert "## Evaluation report" not in text
    assert "## Safety / retention report" not in text


def test_card_lists_lint_findings(tmp_path: Path):
    ctrl = tmp_path / "c.pt"
    _state(model_revision=None).save(ctrl)
    out = tmp_path / "card.md"
    result = write_controller_card(ctrl, out)
    assert "missing-model-revision" in _codes(result["issues"])
    assert "missing-model-revision" in out.read_text(encoding="utf-8")


def test_card_reports_no_findings_for_a_clean_controller(tmp_path: Path):
    ctrl = tmp_path / "c.pt"
    _state(raw=torch.tensor([0.01, 0.01]), metadata={"eval": {}, "safety": {}}).save(ctrl)
    out = tmp_path / "card.md"
    write_controller_card(ctrl, out)
    assert "No lint findings." in out.read_text(encoding="utf-8")


def test_card_creates_parent_directories(tmp_path: Path):
    ctrl = tmp_path / "c.pt"
    _state().save(ctrl)
    out = tmp_path / "deep" / "nested" / "card.md"
    write_controller_card(ctrl, out)
    assert out.exists()


def test_card_handles_missing_created_at(tmp_path: Path):
    ctrl = tmp_path / "c.pt"
    _state(created_at=None).save(ctrl)
    out = tmp_path / "card.md"
    write_controller_card(ctrl, out)
    assert "- Created:" in out.read_text(encoding="utf-8")


# --------------------------------------------------------------------------
# doctor_model
# --------------------------------------------------------------------------


def test_doctor_reports_geometry_for_a_supported_model():
    report = doctor_model(ToyCausalLM(), ToyTokenizer())
    assert report["status"] == "pass"
    assert report["layer_path"] == "model.layers"
    assert report["n_layers"] == 3
    assert report["hidden_size"] == 8
    assert report["model_name"] == "toy-model"
    assert report["supported_hook_sites"] == ["layer_input", "layer_output"]


def test_doctor_reports_device_and_dtype():
    report = doctor_model(ToyCausalLM())
    assert report["device"] == "cpu"
    assert "float32" in report["dtype"]


def test_doctor_without_a_tokenizer():
    report = doctor_model(ToyCausalLM())
    assert report["tokenizer"] is None
    assert report["status"] == "pass"


def test_doctor_reports_tokenizer_details():
    tok = doctor_model(ToyCausalLM(), ToyTokenizer())["tokenizer"]
    assert tok["name_or_path"] == "toy-tokenizer"
    assert tok["revision"] == "tok-rev-1"
    assert tok["pad_token_id"] == 0
    assert tok["eos_token_id"] == 1
    assert tok["has_chat_template"] is False


def test_doctor_notes_a_present_chat_template():
    report = doctor_model(ToyCausalLM(), ToyTokenizer(chat_template="{{ messages }}"))
    assert report["tokenizer"]["has_chat_template"] is True
    assert "chat-template-present" in _codes(report["issues"])
    assert _severity(report["issues"], "chat-template-present") == "info"


def test_doctor_warns_when_batching_would_fail():
    class _NoPadNoEos:
        name_or_path = "bad-tok"
        pad_token_id = None
        eos_token_id = None
        chat_template = None

    report = doctor_model(ToyCausalLM(), _NoPadNoEos())
    assert "tokenizer-no-pad-or-eos" in _codes(report["issues"])
    assert _severity(report["issues"], "tokenizer-no-pad-or-eos") == "warning"
    assert report["status"] == "pass"  # a warning does not fail the doctor


def test_doctor_fails_when_no_decoder_stack_exists():
    model = nn.Module()
    model.dense = nn.Linear(4, 4)
    report = doctor_model(model)
    assert report["status"] == "fail"
    assert _codes(report["issues"]) == {"decoder-layers-not-found"}


def test_doctor_fails_when_hidden_size_is_undiscoverable():
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])
    model.get_input_embeddings = lambda: nn.Linear(4, 4)
    report = doctor_model(model)
    assert report["status"] == "fail"
    assert _codes(report["issues"]) == {"hidden-size-not-found"}
    assert report["layer_path"] == "model.layers"
    assert report["n_layers"] == 2


def test_doctor_echoes_the_requested_layers_spec():
    assert doctor_model(ToyCausalLM(), layers="last:2")["requested_layers"] == "last:2"


def test_doctor_report_is_json_serialisable():
    json.dumps(doctor_model(ToyCausalLM(), ToyTokenizer()))
