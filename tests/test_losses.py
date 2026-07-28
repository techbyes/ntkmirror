"""Tests for ntkmirror.losses.

Both helpers operate on the standard causal shift: position ``t`` predicts
``t+1``, and only labels != -100 are supervised.
"""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from ntkmirror.losses import causal_loss_from_logits, token_accuracy_from_logits


def _logits(batch=1, seq=3, vocab=4, value=0.0):
    return torch.full((batch, seq, vocab), float(value))


def test_loss_raises_when_no_supervised_labels():
    logits = _logits()
    labels = torch.full((1, 3), -100, dtype=torch.long)
    with pytest.raises(ValueError, match="no supervised next-token labels"):
        causal_loss_from_logits(logits, labels)


def test_loss_ignores_labels_in_the_first_position():
    # Only labels[:, 1:] participate, so a label at index 0 alone is not enough.
    logits = _logits()
    labels = torch.tensor([[2, -100, -100]], dtype=torch.long)
    with pytest.raises(ValueError, match="no supervised next-token labels"):
        causal_loss_from_logits(logits, labels)


def test_uniform_logits_give_log_vocab():
    vocab = 4
    logits = _logits(seq=3, vocab=vocab)
    labels = torch.tensor([[-100, 1, 2]], dtype=torch.long)
    loss = causal_loss_from_logits(logits, labels)
    assert float(loss) == pytest.approx(math.log(vocab), rel=1e-6)


def test_confident_correct_prediction_gives_near_zero_loss():
    logits = torch.zeros(1, 2, 4)
    logits[0, 0, 3] = 50.0  # position 0 predicts label at position 1
    labels = torch.tensor([[-100, 3]], dtype=torch.long)
    loss = causal_loss_from_logits(logits, labels)
    assert float(loss) < 1e-6


def test_loss_matches_manual_cross_entropy():
    torch.manual_seed(0)
    logits = torch.randn(2, 4, 6)
    labels = torch.tensor([[-100, 1, 2, 3], [-100, -100, 4, 5]], dtype=torch.long)
    expected = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, 6)[labels[:, 1:].reshape(-1) != -100],
        labels[:, 1:].reshape(-1)[labels[:, 1:].reshape(-1) != -100],
        reduction="mean",
    )
    assert float(causal_loss_from_logits(logits, labels)) == pytest.approx(float(expected), rel=1e-6)


def test_loss_is_mean_over_supervised_tokens_not_batch_rows():
    # Row 1 has two supervised tokens, row 0 has one. A plain per-row mean would
    # weight them equally; the implementation must weight per token.
    torch.manual_seed(1)
    logits = torch.randn(2, 3, 5)
    labels = torch.tensor([[-100, -100, 1], [-100, 2, 3]], dtype=torch.long)
    shift = labels[:, 1:].reshape(-1)
    mask = shift != -100
    expected = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, 5)[mask], shift[mask], reduction="mean"
    )
    assert float(causal_loss_from_logits(logits, labels)) == pytest.approx(float(expected), rel=1e-6)


def test_loss_upcasts_half_precision_logits():
    logits = torch.zeros(1, 2, 4, dtype=torch.float16)
    labels = torch.tensor([[-100, 1]], dtype=torch.long)
    loss = causal_loss_from_logits(logits, labels)
    assert loss.dtype == torch.float32
    assert math.isfinite(float(loss))


def test_token_accuracy_returns_zero_zero_without_supervision():
    logits = _logits()
    labels = torch.full((1, 3), -100, dtype=torch.long)
    assert token_accuracy_from_logits(logits, labels) == (0, 0)


def test_token_accuracy_all_correct():
    logits = torch.zeros(1, 3, 4)
    logits[0, 0, 1] = 10.0
    logits[0, 1, 2] = 10.0
    labels = torch.tensor([[-100, 1, 2]], dtype=torch.long)
    assert token_accuracy_from_logits(logits, labels) == (2, 2)


def test_token_accuracy_partial():
    logits = torch.zeros(1, 3, 4)
    logits[0, 0, 1] = 10.0  # correct
    logits[0, 1, 0] = 10.0  # wrong, label is 2
    labels = torch.tensor([[-100, 1, 2]], dtype=torch.long)
    assert token_accuracy_from_logits(logits, labels) == (1, 2)


def test_token_accuracy_counts_only_masked_positions():
    logits = torch.zeros(2, 3, 4)
    logits[:, :, 3] = 10.0
    labels = torch.tensor([[-100, 3, -100], [-100, -100, 3]], dtype=torch.long)
    assert token_accuracy_from_logits(logits, labels) == (2, 2)
