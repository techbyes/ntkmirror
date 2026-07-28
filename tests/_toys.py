"""Tiny CPU-only test doubles for the ntkmirror suite.

The toy causal LM implements just enough of the Hugging Face surface that
ntkmirror actually touches:

  * ``config`` carrying ``_name_or_path`` / ``_commit_hash`` identity
  * a decoder stack reachable at ``model.layers`` (the first entry in
    ``ntkmirror.layers._LAYER_PATHS``)
  * ``get_input_embeddings()`` so gate scoring has a gradient source
  * ``forward(...) -> object with .logits``
  * a greedy ``generate(...)`` so controller-attached generation can be tested

Kept separate from ``conftest.py`` so test modules can import these classes
directly without importing the conftest module.
"""
from __future__ import annotations

import zlib
from collections.abc import Sequence

import torch
from torch import nn

TOY_VOCAB = 16
TOY_HIDDEN = 8
TOY_LAYERS = 3
FAKE_EMBED_DIM = 32


class ToyConfig:
    """Minimal stand-in for a Hugging Face ``PretrainedConfig``."""

    def __init__(self, hidden_size: int = TOY_HIDDEN, name: str = "toy-model", revision: str = "rev-1"):
        self.hidden_size = int(hidden_size)
        self._name_or_path = name
        self._commit_hash = revision


class ToyOutput:
    def __init__(self, logits: torch.Tensor):
        self.logits = logits


class ToyBlock(nn.Module):
    """One decoder-ish block. Returns a bare tensor."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.lin = nn.Linear(hidden_size, hidden_size)

    def forward(self, h):
        return self.lin(h)


class ToyTupleBlock(ToyBlock):
    """Block returning ``(hidden, extra)`` to exercise the tuple hook branch."""

    def forward(self, h):
        return (self.lin(h), None)


class ToyCausalLM(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = TOY_VOCAB,
        hidden_size: int = TOY_HIDDEN,
        n_layers: int = TOY_LAYERS,
        name: str = "toy-model",
        revision: str = "rev-1",
        tuple_outputs: bool = False,
        seed: int = 0,
    ):
        super().__init__()
        torch.manual_seed(seed)
        self.config = ToyConfig(hidden_size=hidden_size, name=name, revision=revision)
        self.emb = nn.Embedding(vocab_size, hidden_size)
        block = ToyTupleBlock if tuple_outputs else ToyBlock
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([block(hidden_size) for _ in range(n_layers)])
        self.head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids=None, attention_mask=None, use_cache=False, inputs_embeds=None):
        h = self.emb(input_ids) if inputs_embeds is None else inputs_embeds
        for layer in self.model.layers:
            out = layer(h)
            h = out[0] if isinstance(out, tuple) else out
        return ToyOutput(self.head(h))

    @torch.no_grad()
    def generate(self, input_ids=None, attention_mask=None, max_new_tokens=4, pad_token_id=None, **kwargs):
        ids = input_ids
        for _ in range(max(0, int(max_new_tokens))):
            logits = self.forward(input_ids=ids).logits
            nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
        return ids


class ToyEncoding(dict):
    """Dict that supports ``.to(device)`` and ``**`` unpacking like BatchEncoding."""

    def to(self, device):
        return ToyEncoding({k: v.to(device) for k, v in self.items()})


class ToyTokenizer:
    """Deterministic character-level tokenizer over ``[2, vocab_size)``."""

    def __init__(self, vocab_size: int = TOY_VOCAB, *, chat_template: str | None = None):
        self.vocab_size = int(vocab_size)
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.name_or_path = "toy-tokenizer"
        self._commit_hash = "tok-rev-1"
        self.chat_template = chat_template

    def encode(self, text, add_special_tokens=False):
        span = max(1, self.vocab_size - 2)
        return [2 + (ord(c) % span) for c in str(text)]

    def decode(self, ids, skip_special_tokens=True):
        out = []
        for i in ids:
            i = int(i)
            if skip_special_tokens and i in {self.pad_token_id, self.eos_token_id}:
                continue
            out.append(chr(ord("a") + (i % 26)))
        return "".join(out)

    def __call__(self, text, return_tensors=None, **kwargs):
        ids = self.encode(text) or [2]
        return ToyEncoding(
            {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
            }
        )

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        body = "".join(f"[{m['role']}]{m['content']}" for m in messages)
        return body + ("[assistant]" if add_generation_prompt else "")


class FakeSentenceTransformer:
    """Deterministic CRC32 bag-of-words embedder.

    Cosine similarity tracks lexical overlap, which is enough to assert
    ranking behaviour without installing the optional ``sentence-transformers``
    dependency.
    """

    def __init__(self, model_name, device="cpu", **kwargs):
        self.model_name = model_name
        self.device = device
        self.encode_calls: list[int] = []

    @staticmethod
    def _vector(text: str) -> torch.Tensor:
        v = torch.zeros(FAKE_EMBED_DIM, dtype=torch.float32)
        for token in str(text).lower().replace("\n", " ").split():
            token = "".join(ch for ch in token if ch.isalnum())
            if not token:
                continue
            v[zlib.crc32(token.encode("utf-8")) % FAKE_EMBED_DIM] += 1.0
        return v

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        convert_to_tensor: bool = True,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> torch.Tensor:
        self.encode_calls.append(len(texts))
        rows = [self._vector(t) for t in texts]
        out = torch.stack(rows) if rows else torch.zeros((0, FAKE_EMBED_DIM))
        if normalize_embeddings and out.numel():
            out = out / out.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return out
