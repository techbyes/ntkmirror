"""Tests for ntkmirror.data: JSONL schemas, chat rendering, and tokenization.

Label masking is the correctness-critical part here: prompt tokens must be
-100 and completion tokens must equal input_ids, because every loss in the
package depends on that contract.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from _toys import ToyTokenizer

from ntkmirror.data import (
    Example,
    batches,
    chat_messages_to_example,
    encode_example,
    ensure_pad_token,
    load_jsonl_examples,
    make_batch,
    save_jsonl_examples,
    tiny_arithmetic_eval,
    tiny_arithmetic_train,
)


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# JSONL schemas
# --------------------------------------------------------------------------


def test_prompt_completion_rows_are_used_verbatim(tmp_path: Path):
    path = _write(tmp_path / "d.jsonl", [{"prompt": "Q:", "completion": " A"}])
    (ex,) = load_jsonl_examples(path)
    assert ex.prompt == "Q:"
    assert ex.completion == " A"


def test_instruction_response_rows(tmp_path: Path):
    path = _write(tmp_path / "d.jsonl", [{"instruction": "Do it", "response": " done"}])
    (ex,) = load_jsonl_examples(path)
    assert ex.prompt == "Do it"
    assert ex.completion == " done"


def test_question_answer_rows_get_an_answer_marker(tmp_path: Path):
    path = _write(tmp_path / "d.jsonl", [{"question": "2+2?  ", "answer": "4"}])
    (ex,) = load_jsonl_examples(path)
    assert ex.prompt == "2+2?\nAnswer:"
    assert ex.completion == " 4"


def test_question_answer_accepts_non_string_values(tmp_path: Path):
    path = _write(tmp_path / "d.jsonl", [{"question": 7, "answer": 4}])
    (ex,) = load_jsonl_examples(path)
    assert ex.prompt == "7\nAnswer:"
    assert ex.completion == " 4"


def test_text_only_rows_supervise_everything(tmp_path: Path):
    path = _write(tmp_path / "d.jsonl", [{"text": "full sequence"}])
    (ex,) = load_jsonl_examples(path)
    assert ex.prompt == ""
    assert ex.completion == "full sequence"


def test_schema_precedence_prefers_messages(tmp_path: Path):
    row = {
        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}],
        "prompt": "ignored",
        "completion": " ignored",
    }
    path = _write(tmp_path / "d.jsonl", [row])
    (ex,) = load_jsonl_examples(path, chat_template="none")
    assert ex.completion == " yo"
    assert "ignored" not in ex.prompt


def test_blank_lines_are_skipped(tmp_path: Path):
    path = tmp_path / "d.jsonl"
    path.write_text('\n\n{"text": "a b"}\n\n', encoding="utf-8")
    assert len(load_jsonl_examples(path)) == 1


def test_empty_file_raises(tmp_path: Path):
    path = tmp_path / "d.jsonl"
    path.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no examples found"):
        load_jsonl_examples(path)


def test_invalid_json_reports_path_and_line(tmp_path: Path):
    path = tmp_path / "d.jsonl"
    path.write_text('{"text": "ok"}\n{not json}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"d\.jsonl:2 invalid JSON"):
        load_jsonl_examples(path)


def test_non_object_row_is_rejected(tmp_path: Path):
    path = tmp_path / "d.jsonl"
    path.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be an object"):
        load_jsonl_examples(path)


def test_unknown_schema_is_rejected(tmp_path: Path):
    path = _write(tmp_path / "d.jsonl", [{"foo": "bar"}])
    with pytest.raises(ValueError, match="must contain prompt/completion"):
        load_jsonl_examples(path)


def test_non_string_prompt_is_rejected(tmp_path: Path):
    path = _write(tmp_path / "d.jsonl", [{"prompt": 5, "completion": " a"}])
    with pytest.raises(ValueError, match="must be a string"):
        load_jsonl_examples(path)


def test_non_string_text_is_rejected(tmp_path: Path):
    path = _write(tmp_path / "d.jsonl", [{"text": 5}])
    with pytest.raises(ValueError, match="must be a string"):
        load_jsonl_examples(path)


# --------------------------------------------------------------------------
# chat rows
# --------------------------------------------------------------------------


def test_chat_trains_on_final_assistant_turn_only():
    ex = chat_messages_to_example(
        [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ],
        chat_template="none",
    )
    assert "system: be brief" in ex.prompt
    assert "user: hi" in ex.prompt
    assert ex.prompt.endswith("assistant:")
    assert ex.completion == " hello"


def test_chat_uses_the_last_assistant_turn_in_multi_turn():
    ex = chat_messages_to_example(
        [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "first"},
            {"role": "user", "content": "b"},
            {"role": "assistant", "content": "second"},
        ],
        chat_template="none",
    )
    assert ex.completion == " second"
    assert "first" in ex.prompt


def test_chat_loss_on_all_renders_whole_conversation():
    ex = chat_messages_to_example(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}],
        chat_template="none",
        loss_on="all",
    )
    assert ex.prompt == ""
    assert "user: hi" in ex.completion
    assert "assistant: yo" in ex.completion


def test_chat_auto_uses_tokenizer_template_when_available():
    tok = ToyTokenizer(chat_template="{{ messages }}")
    ex = chat_messages_to_example(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}],
        tokenizer=tok,
        chat_template="auto",
    )
    assert ex.prompt == "[user]hi[assistant]"
    # Native templates decide their own spacing, so no space is injected.
    assert ex.completion == "yo"


def test_chat_auto_uses_template_for_loss_on_all():
    tok = ToyTokenizer(chat_template="{{ messages }}")
    ex = chat_messages_to_example(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}],
        tokenizer=tok,
        chat_template="auto",
        loss_on="all",
    )
    assert ex.completion == "[user]hi[assistant]yo"


def test_chat_auto_falls_back_when_tokenizer_has_no_template():
    tok = ToyTokenizer(chat_template=None)
    ex = chat_messages_to_example(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}],
        tokenizer=tok,
        chat_template="auto",
    )
    assert ex.prompt.endswith("assistant:")
    assert ex.completion == " yo"


def test_chat_fallback_does_not_double_space_completion():
    ex = chat_messages_to_example(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": " already spaced"}],
        chat_template="none",
    )
    assert ex.completion == " already spaced"


def test_chat_rejects_unknown_template_mode():
    with pytest.raises(ValueError, match="chat_template must be"):
        chat_messages_to_example([{"role": "assistant", "content": "x"}], chat_template="jinja")


def test_chat_rejects_unknown_loss_on():
    with pytest.raises(ValueError, match="loss_on must be"):
        chat_messages_to_example([{"role": "assistant", "content": "x"}], loss_on="prompt")


def test_chat_rejects_empty_messages():
    with pytest.raises(ValueError, match="non-empty"):
        chat_messages_to_example([], chat_template="none")


def test_chat_requires_an_assistant_turn():
    with pytest.raises(ValueError, match="requires at least one assistant message"):
        chat_messages_to_example([{"role": "user", "content": "hi"}], chat_template="none")


def test_chat_rejects_empty_final_assistant_message():
    with pytest.raises(ValueError, match="final assistant message is empty"):
        chat_messages_to_example(
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": ""}],
            chat_template="none",
        )


def test_chat_row_rejects_unknown_role(tmp_path: Path):
    path = _write(tmp_path / "d.jsonl", [{"messages": [{"role": "wizard", "content": "x"}]}])
    with pytest.raises(ValueError, match="role must be one of"):
        load_jsonl_examples(path, chat_template="none")


def test_chat_row_rejects_non_string_content(tmp_path: Path):
    path = _write(tmp_path / "d.jsonl", [{"messages": [{"role": "assistant", "content": 5}]}])
    with pytest.raises(ValueError, match="content must be a string"):
        load_jsonl_examples(path, chat_template="none")


def test_chat_row_rejects_non_object_message(tmp_path: Path):
    path = _write(tmp_path / "d.jsonl", [{"messages": ["hello"]}])
    with pytest.raises(ValueError, match=r"messages\[0\] must be an object"):
        load_jsonl_examples(path, chat_template="none")


def test_chat_row_rejects_empty_messages_list(tmp_path: Path):
    path = _write(tmp_path / "d.jsonl", [{"messages": []}])
    with pytest.raises(ValueError, match="must be a non-empty list"):
        load_jsonl_examples(path, chat_template="none")


def test_tool_role_is_accepted(tmp_path: Path):
    path = _write(
        tmp_path / "d.jsonl",
        [{"messages": [{"role": "tool", "content": "result"}, {"role": "assistant", "content": "ok"}]}],
    )
    (ex,) = load_jsonl_examples(path, chat_template="none")
    assert "tool: result" in ex.prompt


# --------------------------------------------------------------------------
# save / roundtrip
# --------------------------------------------------------------------------


def test_save_load_roundtrip(tmp_path: Path):
    examples = [Example("p1", " c1"), Example("p2", " c2")]
    path = tmp_path / "nested" / "out.jsonl"
    save_jsonl_examples(path, examples)
    assert path.exists()
    assert load_jsonl_examples(path) == examples


def test_save_preserves_non_ascii(tmp_path: Path):
    path = tmp_path / "out.jsonl"
    save_jsonl_examples(path, [Example("caf\u00e9", " na\u00efve")])
    assert "caf\u00e9" in path.read_text(encoding="utf-8")
    assert load_jsonl_examples(path)[0].prompt == "caf\u00e9"


def test_builtin_tiny_datasets_are_loadable_examples():
    train = tiny_arithmetic_train()
    evalset = tiny_arithmetic_eval()
    assert len(train) == 5
    assert len(evalset) == 2
    assert all(isinstance(x, Example) and x.completion.startswith(" ") for x in train + evalset)


# --------------------------------------------------------------------------
# encode_example
# --------------------------------------------------------------------------


def test_labels_mask_the_prompt_and_keep_the_completion():
    tok = ToyTokenizer()
    ids, labels = encode_example(tok, Example("ab", "cd"))
    assert ids.tolist() == tok.encode("ab") + tok.encode("cd")
    assert labels.tolist()[:2] == [-100, -100]
    assert labels.tolist()[2:] == tok.encode("cd")


def test_empty_prompt_supervises_everything():
    tok = ToyTokenizer()
    ids, labels = encode_example(tok, Example("", "abc"))
    assert labels.tolist() == ids.tolist()


def test_dtypes_are_long():
    tok = ToyTokenizer()
    ids, labels = encode_example(tok, Example("ab", "cd"))
    assert ids.dtype == torch.long
    assert labels.dtype == torch.long


def test_empty_completion_is_rejected():
    with pytest.raises(ValueError, match="completion tokenized to zero tokens"):
        encode_example(ToyTokenizer(), Example("ab", ""))


def test_single_token_example_is_rejected():
    with pytest.raises(ValueError, match="at least two tokens"):
        encode_example(ToyTokenizer(), Example("", "a"))


def test_truncation_keeps_the_right_edge():
    tok = ToyTokenizer()
    ex = Example("aaaaaaaa", "bc")
    ids, labels = encode_example(tok, ex, max_length=4)
    assert len(ids) == 4
    assert len(labels) == 4
    # The completion sits at the right edge and must survive.
    assert labels.tolist()[-2:] == tok.encode("bc")


def test_truncation_keeps_completion_when_it_still_fits():
    # Right-edge truncation drops prompt tokens first, so a long prompt with a
    # short completion still ends up fully supervised at the tail.
    tok = ToyTokenizer()
    _ids, labels = encode_example(tok, Example("aaaaaaaaaa", "b"), max_length=2)
    assert labels.tolist() == [-100] + tok.encode("b")


def test_truncation_that_removes_all_supervision_is_rejected():
    # max_length=1 leaves a single token, so no supervised *next* token remains.
    with pytest.raises(ValueError, match="truncated away all supervised"):
        encode_example(ToyTokenizer(), Example("aaaaaaaaaa", "b"), max_length=1)


def test_exact_max_length_is_not_truncated():
    tok = ToyTokenizer()
    ids, _ = encode_example(tok, Example("ab", "cd"), max_length=4)
    assert len(ids) == 4


# --------------------------------------------------------------------------
# ensure_pad_token
# --------------------------------------------------------------------------


class _PadFromEosToken:
    pad_token_id = None
    eos_token_id = 7
    eos_token = "<eos>"
    pad_token = None


class _PadFromEosIdOnly:
    pad_token_id = None
    eos_token_id = 7
    eos_token = None


class _AlreadyPadded:
    pad_token_id = 3
    eos_token_id = 7
    eos_token = "<eos>"


def test_pad_token_borrowed_from_eos_token():
    tok = _PadFromEosToken()
    ensure_pad_token(tok)
    assert tok.pad_token == "<eos>"


def test_pad_token_id_borrowed_when_only_eos_id_exists():
    tok = _PadFromEosIdOnly()
    ensure_pad_token(tok)
    assert tok.pad_token_id == 7


def test_existing_pad_token_is_left_alone():
    tok = _AlreadyPadded()
    ensure_pad_token(tok)
    assert tok.pad_token_id == 3


# --------------------------------------------------------------------------
# make_batch
# --------------------------------------------------------------------------


def test_make_batch_pads_ids_and_labels_consistently():
    tok = ToyTokenizer()
    batch = make_batch(tok, [Example("a", "bc"), Example("abcd", "ef")], device="cpu")
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape
    assert batch["input_ids"].shape[0] == 2
    assert batch["input_ids"].shape[1] == 6  # longest row: 4 prompt + 2 completion


def test_make_batch_uses_pad_id_and_minus_100():
    tok = ToyTokenizer()
    batch = make_batch(tok, [Example("a", "bc"), Example("abcd", "ef")], device="cpu")
    short = batch["input_ids"][0]
    assert int(short[-1]) == tok.pad_token_id
    assert int(batch["labels"][0][-1]) == -100


def test_make_batch_attention_mask_marks_real_tokens():
    tok = ToyTokenizer()
    batch = make_batch(tok, [Example("a", "bc"), Example("abcd", "ef")], device="cpu")
    assert batch["attention_mask"][0].tolist() == [1, 1, 1, 0, 0, 0]
    assert batch["attention_mask"][1].tolist() == [1] * 6


def test_make_batch_keys_and_dtypes():
    batch = make_batch(ToyTokenizer(), [Example("a", "bc")], device="cpu")
    assert set(batch) == {"input_ids", "attention_mask", "labels"}
    assert all(v.dtype == torch.long for v in batch.values())


def test_make_batch_respects_max_length():
    batch = make_batch(ToyTokenizer(), [Example("aaaa", "bc")], device="cpu", max_length=4)
    assert batch["input_ids"].shape[1] == 4


def test_make_batch_propagates_pad_token_failure():
    class _NoPadNoEos:
        pad_token_id = None
        eos_token_id = None

    with pytest.raises(ValueError, match="does not add new special tokens implicitly"):
        make_batch(_NoPadNoEos(), [Example("a", "bc")], device="cpu")


# --------------------------------------------------------------------------
# batches
# --------------------------------------------------------------------------


def test_batches_splits_evenly_and_keeps_remainder():
    xs = [Example("p", " c") for _ in range(7)]
    assert [len(b) for b in batches(xs, 3)] == [3, 3, 1]


def test_batches_larger_than_input_yields_one_chunk():
    xs = [Example("p", " c") for _ in range(2)]
    assert [len(b) for b in batches(xs, 10)] == [2]


def test_batches_on_empty_input_yields_nothing():
    assert list(batches([], 4)) == []


def test_batches_rejects_non_positive_size():
    with pytest.raises(ValueError, match="batch_size must be positive"):
        list(batches([Example("p", " c")], 0))


def test_batches_returns_lists_not_views():
    xs = [Example("p", " c") for _ in range(2)]
    (chunk,) = list(batches(xs, 2))
    assert isinstance(chunk, list)
