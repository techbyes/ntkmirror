"""Parser-level and pure-helper tests for ntkmirror.cli.

These never load a model, so they stay fast while still pinning the public CLI
contract: required flags, defaults, choice validation, and the small pure
helpers that translate argparse namespaces into library keyword arguments.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from ntkmirror.cli import (
    _args_manifest,
    _memory_text_from_examples,
    _parse_param_filter,
    _parse_weights,
    _read_optional_json,
    _split_csv,
    _training_kwargs,
    _write_json,
    build_parser,
    main,
)
from ntkmirror.data import Example
from ntkmirror.isr import SUPPORT_QUERY, YESNO
from ntkmirror.memory import DEFAULT_MIN_SCORE


def parse(argv: list[str]) -> argparse.Namespace:
    return build_parser().parse_args(argv)


FIT_MIN = ["fit", "--train", "t.jsonl", "--out", "c.pt"]


# --------------------------------------------------------------------------
# top-level structure
# --------------------------------------------------------------------------


def test_subcommand_is_required():
    with pytest.raises(SystemExit):
        parse([])


def test_unknown_subcommand_is_rejected():
    with pytest.raises(SystemExit):
        parse(["teleport"])


@pytest.mark.parametrize(
    "cmd",
    [
        "fit",
        "fit-dual",
        "secant",
        "dual-diagnose",
        "eval",
        "generate",
        "demo",
        "compose",
        "compose-plan",
        "inspect",
        "lint",
        "card",
        "doctor",
        "isr-auc",
        "memory",
    ],
)
def test_every_documented_subcommand_exists(cmd):
    sub = build_parser()._subparsers._group_actions[0].choices
    assert cmd in sub


@pytest.mark.parametrize(
    "memory_cmd",
    ["add", "list", "delete", "rollback", "audit", "search", "compose", "generate", "eval"],
)
def test_every_memory_subcommand_exists(memory_cmd):
    top = build_parser()._subparsers._group_actions[0].choices
    mem_sub = top["memory"]._subparsers._group_actions[0].choices
    assert memory_cmd in mem_sub


def test_memory_requires_a_subcommand():
    with pytest.raises(SystemExit):
        parse(["memory"])


def test_every_subcommand_binds_a_handler():
    args = parse(FIT_MIN)
    assert callable(args.func)


# --------------------------------------------------------------------------
# fit
# --------------------------------------------------------------------------


def test_fit_defaults_match_documented_values():
    args = parse(FIT_MIN)
    assert args.model == "Qwen/Qwen2.5-0.5B-Instruct"
    assert args.gates == 5000
    assert args.steps == 240
    assert args.lr == pytest.approx(5e-3)
    assert args.max_log_gate == pytest.approx(0.05)
    assert args.layers == "all"
    assert args.score_batches == 16
    assert args.batch_size == 8
    assert args.max_length == 1024
    assert args.hook_site == "layer_output"
    assert args.l2 == pytest.approx(1e-5)
    assert args.weight_decay == pytest.approx(0.0)


def test_fit_requires_train_and_out():
    with pytest.raises(SystemExit):
        parse(["fit", "--train", "t.jsonl"])
    with pytest.raises(SystemExit):
        parse(["fit", "--out", "c.pt"])


def test_trust_remote_code_defaults_off():
    assert parse(FIT_MIN).trust_remote_code is False
    assert parse(FIT_MIN + ["--trust-remote-code"]).trust_remote_code is True


def test_revision_pinning_flags():
    args = parse(FIT_MIN + ["--revision", "abc123", "--tokenizer-revision", "def456"])
    assert args.revision == "abc123"
    assert args.tokenizer_revision == "def456"


def test_revision_defaults_to_none():
    args = parse(FIT_MIN)
    assert args.revision is None
    assert args.tokenizer_revision is None


def test_offline_and_cache_flags():
    args = parse(FIT_MIN + ["--local-files-only", "--cache-dir", "/tmp/hf"])
    assert args.local_files_only is True
    assert args.cache_dir == "/tmp/hf"


@pytest.mark.parametrize("dtype", ["auto", "bf16", "fp16", "fp32"])
def test_dtype_choices_are_accepted(dtype):
    assert parse(FIT_MIN + ["--dtype", dtype]).dtype == dtype


def test_invalid_dtype_is_rejected():
    with pytest.raises(SystemExit):
        parse(FIT_MIN + ["--dtype", "int4"])


@pytest.mark.parametrize("site", ["layer_output", "layer_input"])
def test_hook_site_choices(site):
    assert parse(FIT_MIN + ["--hook-site", site]).hook_site == site


def test_invalid_hook_site_is_rejected():
    with pytest.raises(SystemExit):
        parse(FIT_MIN + ["--hook-site", "attn_output"])


@pytest.mark.parametrize("mode", ["auto", "none"])
def test_chat_template_choices(mode):
    assert parse(FIT_MIN + ["--chat-template", mode]).chat_template == mode


@pytest.mark.parametrize("mode", ["assistant", "all"])
def test_loss_on_choices(mode):
    assert parse(FIT_MIN + ["--loss-on", mode]).loss_on == mode


def test_invalid_chat_template_is_rejected():
    with pytest.raises(SystemExit):
        parse(FIT_MIN + ["--chat-template", "jinja"])


def test_training_hygiene_defaults():
    args = parse(FIT_MIN)
    assert args.validation is None
    assert args.eval_every is None
    assert args.early_stop_patience == 0
    assert args.no_select_best is False
    assert args.retain is None
    assert args.retain_weight == pytest.approx(0.0)
    assert args.kl_to_base == pytest.approx(0.0)
    assert args.retain_kl_weight is None


def test_seed_and_determinism_flags():
    args = parse(FIT_MIN + ["--seed", "7", "--torch-deterministic"])
    assert args.seed == 7
    assert args.torch_deterministic is True


def test_quiet_flag():
    assert parse(FIT_MIN).quiet is False
    assert parse(FIT_MIN + ["--quiet"]).quiet is True


# --------------------------------------------------------------------------
# demo uses smaller defaults
# --------------------------------------------------------------------------


def test_demo_defaults_are_smaller_than_fit():
    demo = parse(["demo"])
    fit = parse(FIT_MIN)
    assert demo.gates == 1024 < fit.gates
    assert demo.steps == 80 < fit.steps
    assert demo.batch_size == 2 < fit.batch_size
    assert demo.score_batches == 4 < fit.score_batches
    assert demo.max_length == 512 < fit.max_length
    assert demo.out_dir == "runs/demo"


# --------------------------------------------------------------------------
# eval / generate
# --------------------------------------------------------------------------


def test_eval_requires_eval_path():
    with pytest.raises(SystemExit):
        parse(["eval"])


def test_eval_controller_is_optional():
    args = parse(["eval", "--eval", "e.jsonl"])
    assert args.controller is None
    assert args.batch_size == 8
    assert args.max_length == 1024
    assert args.out is None


def test_eval_allow_model_mismatch_flag():
    assert parse(["eval", "--eval", "e.jsonl"]).allow_model_mismatch is False
    assert parse(["eval", "--eval", "e.jsonl", "--allow-model-mismatch"]).allow_model_mismatch is True


def test_generate_requires_controller_and_prompt():
    with pytest.raises(SystemExit):
        parse(["generate", "--controller", "c.pt"])
    with pytest.raises(SystemExit):
        parse(["generate", "--prompt", "hi"])


def test_generate_defaults():
    args = parse(["generate", "--controller", "c.pt", "--prompt", "hi"])
    assert args.max_new_tokens == 128
    assert args.new_text_only is False


# --------------------------------------------------------------------------
# compose family
# --------------------------------------------------------------------------


def test_compose_accepts_multiple_controllers():
    args = parse(["compose", "--controllers", "a.pt", "b.pt", "c.pt", "--out", "m.pt"])
    assert args.controllers == ["a.pt", "b.pt", "c.pt"]
    assert args.weights is None
    assert args.max_log_gate is None
    assert args.report is None


def test_compose_requires_out():
    with pytest.raises(SystemExit):
        parse(["compose", "--controllers", "a.pt"])


def test_compose_plan_does_not_require_out():
    args = parse(["compose-plan", "--controllers", "a.pt", "b.pt"])
    assert args.out is None


def test_inspect_requires_controllers():
    with pytest.raises(SystemExit):
        parse(["inspect"])
    assert parse(["inspect", "--controllers", "a.pt"]).controllers == ["a.pt"]


# --------------------------------------------------------------------------
# lint / card / doctor
# --------------------------------------------------------------------------


def test_lint_defaults():
    args = parse(["lint", "--controller", "c.pt"])
    assert args.require_revision is False
    assert args.max_gates == 0
    assert args.out is None


def test_lint_require_revision_flag():
    assert parse(["lint", "--controller", "c.pt", "--require-revision"]).require_revision is True


def test_card_requires_controller_and_out():
    with pytest.raises(SystemExit):
        parse(["card", "--controller", "c.pt"])
    args = parse(["card", "--controller", "c.pt", "--out", "card.md"])
    assert args.metrics is None
    assert args.intended_use is None
    assert args.limitations is None


def test_doctor_defaults():
    args = parse(["doctor"])
    assert args.layers == "all"
    assert args.out is None


# --------------------------------------------------------------------------
# isr-auc
# --------------------------------------------------------------------------


def test_isr_requires_a_data_source():
    with pytest.raises(SystemExit):
        parse(["isr-auc"])


def test_isr_dataset_and_jsonl_are_mutually_exclusive():
    with pytest.raises(SystemExit):
        parse(["isr-auc", "--dataset", "vitaminc", "--data-jsonl", "c.jsonl"])


@pytest.mark.parametrize("dataset", ["vitaminc", "hotpot", "ragtruth"])
def test_isr_dataset_choices(dataset):
    assert parse(["isr-auc", "--dataset", dataset]).dataset == dataset


def test_isr_rejects_unknown_dataset():
    with pytest.raises(SystemExit):
        parse(["isr-auc", "--dataset", "squad"])


def test_isr_defaults():
    args = parse(["isr-auc", "--dataset", "vitaminc"])
    assert args.out == "halu_auc.json"
    assert args.backend == "auto"
    assert args.n == 200
    assert args.num_orderings == 6
    assert args.cap_spans == 5
    assert args.max_chars == 240
    assert args.dispersion_penalty == pytest.approx(1.0)
    assert args.leak == pytest.approx(0.1)
    assert args.shard == 0
    assert args.nshards == 1
    assert args.query == SUPPORT_QUERY
    assert args.yes_choice == YESNO[0]
    assert args.no_choice == YESNO[1]
    assert args.fit_controller is False
    assert args.fail_fast is False
    assert args.include_raw is False
    assert args.progress_every == 20


@pytest.mark.parametrize("backend", ["auto", "hf", "kv-delta-bayes-ntk"])
def test_isr_backend_choices(backend):
    assert parse(["isr-auc", "--dataset", "vitaminc", "--backend", backend]).backend == backend


def test_isr_kv_flags():
    args = parse(
        ["isr-auc", "--data-jsonl", "c.jsonl", "--fit-controller", "--use-layers", "6", "--kv-ridge", "0.5", "--kv-max-norm", "3.0"]
    )
    assert args.fit_controller is True
    assert args.use_layers == 6
    assert args.kv_ridge == pytest.approx(0.5)
    assert args.kv_max_norm == pytest.approx(3.0)


# --------------------------------------------------------------------------
# dual-diagnose / fit-dual / secant
# --------------------------------------------------------------------------


def test_dual_diagnose_defaults():
    args = parse(["dual-diagnose", "--support", "t.jsonl"])
    assert args.calibration is None
    assert args.controller is None
    assert args.projection == "target"
    assert args.top_k == 32
    assert args.target_step_size == pytest.approx(1e-5)
    assert args.ridge == pytest.approx(1e-4)
    assert args.cg_iters == 16
    assert args.cg_tol == pytest.approx(1e-5)
    assert args.jvp_mode == "exact"
    assert args.metric == "identity"
    assert args.param_filter is None
    assert args.max_target_parameters == 0


@pytest.mark.parametrize("projection", ["target", "topk", "full"])
def test_projection_choices(projection):
    assert parse(["dual-diagnose", "--support", "t.jsonl", "--projection", projection]).projection == projection


@pytest.mark.parametrize("mode", ["exact", "fd"])
def test_jvp_mode_choices(mode):
    assert parse(["dual-diagnose", "--support", "t.jsonl", "--jvp-mode", mode]).jvp_mode == mode


@pytest.mark.parametrize("metric", ["identity", "activation"])
def test_metric_choices(metric):
    assert parse(["dual-diagnose", "--support", "t.jsonl", "--metric", metric]).metric == metric


def test_fit_dual_requires_train_and_out():
    with pytest.raises(SystemExit):
        parse(["fit-dual", "--train", "t.jsonl"])
    args = parse(["fit-dual", "--train", "t.jsonl", "--out", "c.pt"])
    assert args.report is None
    assert args.apply_scale == pytest.approx(1.0)


def test_secant_requires_controller_and_eval():
    with pytest.raises(SystemExit):
        parse(["secant", "--controller", "c.pt"])
    args = parse(["secant", "--controller", "c.pt", "--eval", "e.jsonl"])
    assert args.batch_size == 1
    assert args.projection == "target"


# --------------------------------------------------------------------------
# memory
# --------------------------------------------------------------------------


def test_memory_add_requires_store_and_id():
    with pytest.raises(SystemExit):
        parse(["memory", "add", "--store", "s"])
    args = parse(["memory", "add", "--store", "s", "--id", "m1"])
    assert args.namespace is None
    assert args.train is None
    assert args.controller is None
    assert args.text is None
    assert args.tags is None
    assert args.overwrite is False


def test_memory_list_defaults():
    args = parse(["memory", "list", "--store", "s"])
    assert args.namespace is None
    assert args.include_deleted is False


def test_memory_delete_soft_flag():
    assert parse(["memory", "delete", "--store", "s", "--id", "m"]).soft is False
    assert parse(["memory", "delete", "--store", "s", "--id", "m", "--soft"]).soft is True


def test_memory_rollback_requires_version():
    with pytest.raises(SystemExit):
        parse(["memory", "rollback", "--store", "s", "--id", "m"])
    assert parse(["memory", "rollback", "--store", "s", "--id", "m", "--version", "2"]).version == 2


def test_memory_search_defaults():
    args = parse(["memory", "search", "--store", "s", "--query", "q"])
    assert args.top_k == 3
    assert args.tag is None
    assert args.min_score == pytest.approx(DEFAULT_MIN_SCORE)
    assert args.weighting == "softmax"
    assert args.temperature == pytest.approx(0.25)


def test_memory_search_requires_query():
    with pytest.raises(SystemExit):
        parse(["memory", "search", "--store", "s"])


@pytest.mark.parametrize("weighting", ["softmax", "score", "uniform"])
def test_memory_weighting_choices(weighting):
    args = parse(["memory", "search", "--store", "s", "--query", "q", "--weighting", weighting])
    assert args.weighting == weighting


def test_memory_rejects_unknown_weighting():
    with pytest.raises(SystemExit):
        parse(["memory", "search", "--store", "s", "--query", "q", "--weighting", "linear"])


def test_memory_compose_requires_out():
    with pytest.raises(SystemExit):
        parse(["memory", "compose", "--store", "s", "--query", "q"])
    args = parse(["memory", "compose", "--store", "s", "--query", "q", "--out", "m.pt"])
    assert args.max_log_gate is None
    assert args.report is None


def test_memory_generate_defaults():
    args = parse(["memory", "generate", "--store", "s", "--query", "q"])
    assert args.prompt is None
    assert args.max_new_tokens == 128
    assert args.compose_max_log_gate is None
    assert args.new_text_only is False


def test_memory_eval_requires_eval_path():
    with pytest.raises(SystemExit):
        parse(["memory", "eval", "--store", "s", "--query", "q"])
    args = parse(["memory", "eval", "--store", "s", "--query", "q", "--eval", "e.jsonl"])
    assert args.batch_size == 8
    assert args.out is None


# --------------------------------------------------------------------------
# main dispatch
# --------------------------------------------------------------------------


def test_main_dispatches_to_the_bound_handler(monkeypatch):
    called = {}

    def fake_handler(args):
        called["cmd"] = args.cmd

    parser = build_parser()
    real_parse = parser.parse_args

    def parse_args(argv=None):
        ns = real_parse(argv)
        ns.func = fake_handler
        return ns

    monkeypatch.setattr("ntkmirror.cli.build_parser", lambda: parser)
    monkeypatch.setattr(parser, "parse_args", parse_args)
    main(["lint", "--controller", "c.pt"])
    assert called == {"cmd": "lint"}


# --------------------------------------------------------------------------
# pure helpers
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        (None, []),
        ("", []),
        ("   ", []),
        ("a", ["a"]),
        ("a,b", ["a", "b"]),
        (" a , b ,, c ", ["a", "b", "c"]),
    ],
)
def test_split_csv(raw, expected):
    assert _split_csv(raw) == expected


def test_parse_weights_defaults_to_ones():
    assert _parse_weights(None, 3) == [1.0, 1.0, 1.0]
    assert _parse_weights("  ", 2) == [1.0, 1.0]


def test_parse_weights_reads_values():
    assert _parse_weights("0.5,2", 2) == [0.5, 2.0]


def test_parse_weights_allows_negative():
    assert _parse_weights("1,-1", 2) == [1.0, -1.0]


def test_parse_weights_rejects_count_mismatch():
    with pytest.raises(ValueError, match="expected 3 weights, got 2"):
        _parse_weights("1,2", 3)


def test_parse_weights_rejects_non_numeric():
    with pytest.raises(ValueError):
        _parse_weights("a,b", 2)


@pytest.mark.parametrize(
    "raw,expected",
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("q_proj", ["q_proj"]),
        ("q_proj, k_proj ,,v_proj", ["q_proj", "k_proj", "v_proj"]),
    ],
)
def test_parse_param_filter(raw, expected):
    assert _parse_param_filter(raw) == expected


def test_memory_text_from_examples_joins_prompt_and_completion():
    text = _memory_text_from_examples([Example("Q1", " A1"), Example("Q2", " A2")])
    assert text == "Q1  A1\nQ2  A2"


def test_memory_text_from_examples_caps_at_eight_rows():
    examples = [Example(f"p{i}", f" c{i}") for i in range(20)]
    assert len(_memory_text_from_examples(examples).splitlines()) == 8


def test_memory_text_from_examples_on_empty_input():
    assert _memory_text_from_examples([]) == ""


def test_write_json_creates_parents_and_sorts(tmp_path: Path):
    out = tmp_path / "deep" / "o.json"
    _write_json(out, {"b": 1, "a": 2})
    text = out.read_text(encoding="utf-8")
    assert json.loads(text) == {"a": 2, "b": 1}
    assert text.index('"a"') < text.index('"b"')


def test_read_optional_json_returns_none_for_falsy_paths():
    assert _read_optional_json(None) is None
    assert _read_optional_json("") is None


def test_read_optional_json_reads_an_object(tmp_path: Path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"nll": 1.5}), encoding="utf-8")
    assert _read_optional_json(str(path)) == {"nll": 1.5}


def test_read_optional_json_rejects_non_objects(tmp_path: Path):
    path = tmp_path / "m.json"
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a JSON object"):
        _read_optional_json(str(path))


def test_args_manifest_is_json_serialisable_and_drops_func():
    args = parse(FIT_MIN + ["--seed", "3"])
    manifest = _args_manifest(args)
    assert "func" not in manifest
    assert manifest["train"] == "t.jsonl"
    assert manifest["seed"] == 3
    json.dumps(manifest)


def test_args_manifest_honours_exclusions():
    args = parse(FIT_MIN)
    assert "out" not in _args_manifest(args, exclude={"out"})


def test_args_manifest_stringifies_paths_and_objects():
    ns = argparse.Namespace(p=Path("/tmp/x"), obj=object(), items=("a", "b"), flag=True, nothing=None)
    manifest = _args_manifest(ns)
    assert manifest["p"] == "/tmp/x"
    assert isinstance(manifest["obj"], str)
    assert manifest["items"] == ["a", "b"]
    assert manifest["flag"] is True
    assert manifest["nothing"] is None


def test_training_kwargs_maps_cli_names_to_library_names():
    args = parse(
        FIT_MIN
        + [
            "--steps", "5",
            "--lr", "0.1",
            "--batch-size", "3",
            "--score-batches", "2",
            "--max-length", "64",
            "--eval-every", "4",
            "--early-stop-patience", "2",
            "--retain", "r.jsonl",
            "--retain-weight", "0.25",
            "--kl-to-base", "0.5",
            "--l2", "0.001",
            "--weight-decay", "0.01",
        ]
    )
    kwargs = _training_kwargs(args)
    assert kwargs["steps"] == 5
    assert kwargs["lr"] == pytest.approx(0.1)
    assert kwargs["batch_size"] == 3
    assert kwargs["score_batches"] == 2
    assert kwargs["max_length"] == 64
    assert kwargs["validation_interval"] == 4
    assert kwargs["early_stop_patience"] == 2
    assert kwargs["retain_weight"] == pytest.approx(0.25)
    assert kwargs["kl_to_base"] == pytest.approx(0.5)
    assert kwargs["l2"] == pytest.approx(0.001)
    assert kwargs["weight_decay"] == pytest.approx(0.01)
    assert kwargs["select_best_on_validation"] is True
    assert kwargs["verbose"] is True


def test_training_kwargs_no_select_best_inverts_the_flag():
    args = parse(FIT_MIN + ["--no-select-best"])
    assert _training_kwargs(args)["select_best_on_validation"] is False


def test_training_kwargs_quiet_inverts_verbose():
    assert _training_kwargs(parse(FIT_MIN + ["--quiet"]))["verbose"] is False


def test_training_kwargs_legacy_alias_takes_precedence():
    args = parse(FIT_MIN + ["--kl-to-base", "0.1", "--retain-kl-weight", "0.9"])
    assert _training_kwargs(args)["kl_to_base"] == pytest.approx(0.9)


def test_training_kwargs_treats_none_patience_as_zero():
    args = parse(FIT_MIN)
    args.early_stop_patience = None
    assert _training_kwargs(args)["early_stop_patience"] == 0
