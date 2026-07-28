"""Tests for ntkmirror.retrieval.

The default memory store ships a dependency-free lexical scorer; this module
adds embedding and hybrid retrieval. ``sentence-transformers`` is an optional
extra, so the embedding paths are exercised against a deterministic fake
installed by the ``fake_sentence_transformers`` fixture.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ntkmirror.controller import SignedLogMaskState
from ntkmirror.memory import ControllerMemoryStore
from ntkmirror.retrieval import (
    MemoryRetriever,
    RetrievalConfig,
    _normalise01,
    build_memory_retriever,
)


def _controller(tmp_path: Path, name: str) -> Path:
    path = tmp_path / f"{name}.pt"
    SignedLogMaskState(
        layer_path="model.layers",
        n_layers=2,
        hidden_size=4,
        layer_indices=torch.tensor([0, 1], dtype=torch.long),
        channel_indices=torch.tensor([1, 2], dtype=torch.long),
        raw=torch.tensor([0.2, -0.1], dtype=torch.float32),
        max_log_gate=0.1,
    ).save(path)
    return path


@pytest.fixture
def store(tmp_path: Path) -> ControllerMemoryStore:
    st = ControllerMemoryStore(tmp_path / "store")
    st.add_controller(
        memory_id="math",
        text="addition carrying arithmetic worked solutions",
        controller_path=_controller(tmp_path, "math"),
        tags=["math", "numeric"],
    )
    st.add_controller(
        memory_id="code",
        text="python list comprehension refactoring",
        controller_path=_controller(tmp_path, "code"),
        tags=["code"],
    )
    return st


# --------------------------------------------------------------------------
# config / construction
# --------------------------------------------------------------------------


def test_retrieval_config_defaults():
    cfg = RetrievalConfig()
    assert cfg.method == "hybrid"
    assert cfg.hybrid_alpha == pytest.approx(0.65)
    assert cfg.embedding_device == "cpu"
    assert cfg.batch_size == 64


def test_rejects_unknown_method(store):
    with pytest.raises(ValueError, match="lexical, embedding, or hybrid"):
        MemoryRetriever(store, RetrievalConfig(method="magic"))


def test_method_name_is_normalised(store):
    retriever = MemoryRetriever(store, RetrievalConfig(method="  LEXICAL  "))
    assert retriever.method == "lexical"


def test_lexical_construction_does_not_touch_embedding_dependency(store, no_sentence_transformers):
    # Constructing a lexical retriever must not import sentence-transformers.
    retriever = MemoryRetriever(store, RetrievalConfig(method="lexical"))
    assert len(retriever.items) == 2


def test_build_memory_retriever_forwards_config(store):
    retriever = build_memory_retriever(
        store,
        method="lexical",
        embedding_model="some/model",
        embedding_device="cpu",
        hybrid_alpha=0.25,
        batch_size=8,
    )
    assert isinstance(retriever, MemoryRetriever)
    assert retriever.config.embedding_model == "some/model"
    assert retriever.config.hybrid_alpha == pytest.approx(0.25)
    assert retriever.config.batch_size == 8


# --------------------------------------------------------------------------
# _normalise01
# --------------------------------------------------------------------------


def test_normalise01_empty():
    assert _normalise01({}) == {}


def test_normalise01_scales_to_unit_range():
    out = _normalise01({"a": 1.0, "b": 3.0, "c": 5.0})
    assert out["a"] == pytest.approx(0.0)
    assert out["b"] == pytest.approx(0.5)
    assert out["c"] == pytest.approx(1.0)


def test_normalise01_preserves_positive_singleton():
    # A single clearly-matching memory must not be flattened to zero, or hybrid
    # retrieval would discard it against the default positive min_score.
    assert _normalise01({"a": 0.7}) == {"a": 1.0}


def test_normalise01_all_tied_positive_becomes_one():
    assert _normalise01({"a": 0.4, "b": 0.4}) == {"a": 1.0, "b": 1.0}


def test_normalise01_all_zero_stays_zero():
    assert _normalise01({"a": 0.0, "b": 0.0}) == {"a": 0.0, "b": 0.0}


# --------------------------------------------------------------------------
# lexical retrieval
# --------------------------------------------------------------------------


def test_lexical_ranks_relevant_item_first(store):
    retriever = MemoryRetriever(store, RetrievalConfig(method="lexical"))
    hits = retriever.search("arithmetic addition", top_k=2)
    assert hits[0].item.id == "math"
    assert hits[0].score > 0.0


def test_lexical_zero_overlap_is_filtered_by_default(store):
    retriever = MemoryRetriever(store, RetrievalConfig(method="lexical"))
    assert retriever.search("zebra unrelated", top_k=3) == []


def test_min_score_zero_is_an_explicit_diagnostic_optin(store):
    retriever = MemoryRetriever(store, RetrievalConfig(method="lexical"))
    assert len(retriever.search("zebra unrelated", top_k=3, min_score=0.0)) == 2


def test_empty_query_yields_no_hits(store):
    retriever = MemoryRetriever(store, RetrievalConfig(method="lexical"))
    # Stopwords only: the lexical tokenizer drops them, so nothing can match.
    assert retriever.search("the of and", top_k=3) == []


def test_non_positive_top_k_returns_empty(store):
    retriever = MemoryRetriever(store, RetrievalConfig(method="lexical"))
    assert retriever.search("arithmetic", top_k=0) == []
    assert retriever.search("arithmetic", top_k=-1) == []


def test_top_k_truncates_results(store):
    retriever = MemoryRetriever(store, RetrievalConfig(method="lexical"))
    assert len(retriever.search("arithmetic python", top_k=1, min_score=0.0)) == 1


def test_tag_filter_restricts_candidates(store):
    retriever = MemoryRetriever(store, RetrievalConfig(method="lexical"))
    hits = retriever.search("arithmetic addition", top_k=3, tag="code", min_score=0.0)
    assert [h.item.id for h in hits] == ["code"]
    assert retriever.search("arithmetic", top_k=3, tag="nonexistent") == []


def test_hits_carry_default_unit_weight(store):
    retriever = MemoryRetriever(store, RetrievalConfig(method="lexical"))
    hits = retriever.search("arithmetic", top_k=1)
    assert hits[0].weight == pytest.approx(1.0)


def test_empty_store_returns_no_hits(tmp_path: Path):
    empty = ControllerMemoryStore(tmp_path / "empty")
    retriever = MemoryRetriever(empty, RetrievalConfig(method="lexical"))
    assert retriever.search("anything", top_k=3) == []


def test_tags_are_searchable(store):
    retriever = MemoryRetriever(store, RetrievalConfig(method="lexical"))
    hits = retriever.search("numeric", top_k=1)
    assert hits[0].item.id == "math"


# --------------------------------------------------------------------------
# _item_text metadata handling
# --------------------------------------------------------------------------


def test_item_text_includes_id_text_and_tags(store):
    item = store.get("math")
    text = MemoryRetriever._item_text(item)
    assert "math" in text
    assert "arithmetic" in text
    assert "numeric" in text


def test_item_text_includes_metadata_descriptor_and_task_id(tmp_path: Path):
    st = ControllerMemoryStore(tmp_path / "store")
    st.add_controller(
        memory_id="compact",
        text="short",
        controller_path=_controller(tmp_path, "c"),
        metadata={"descriptor": "long division procedure", "task_id": "gsm8k"},
    )
    text = MemoryRetriever._item_text(st.get("compact"))
    assert "long division procedure" in text
    assert "gsm8k" in text


def test_item_text_appends_distinct_retrieval_text(tmp_path: Path):
    st = ControllerMemoryStore(tmp_path / "store")
    st.add_controller(
        memory_id="rich",
        text="short",
        controller_path=_controller(tmp_path, "c"),
        metadata={"retrieval_text": "expanded retrieval description"},
    )
    text = MemoryRetriever._item_text(st.get("rich"))
    assert "expanded retrieval description" in text


def test_item_text_does_not_duplicate_contained_retrieval_text(tmp_path: Path):
    st = ControllerMemoryStore(tmp_path / "store")
    st.add_controller(
        memory_id="dup",
        text="alpha beta gamma",
        controller_path=_controller(tmp_path, "c"),
        metadata={"retrieval_text": "beta"},
    )
    text = MemoryRetriever._item_text(st.get("dup"))
    assert text.count("beta") == 1


def test_metadata_descriptor_makes_item_retrievable(tmp_path: Path):
    st = ControllerMemoryStore(tmp_path / "store")
    st.add_controller(
        memory_id="compact",
        text="short",
        controller_path=_controller(tmp_path, "c"),
        metadata={"descriptor": "polynomial factorisation"},
    )
    retriever = MemoryRetriever(st, RetrievalConfig(method="lexical"))
    hits = retriever.search("polynomial factorisation", top_k=1)
    assert hits and hits[0].item.id == "compact"


# --------------------------------------------------------------------------
# refresh
# --------------------------------------------------------------------------


def test_refresh_picks_up_new_items(store, tmp_path: Path):
    retriever = MemoryRetriever(store, RetrievalConfig(method="lexical"))
    assert len(retriever.items) == 2
    store.add_controller(
        memory_id="prose",
        text="narrative essay style",
        controller_path=_controller(tmp_path, "prose"),
    )
    assert len(retriever.items) == 2  # snapshot is intentionally stale
    retriever.refresh()
    assert len(retriever.items) == 3
    assert retriever.search("narrative essay", top_k=1)[0].item.id == "prose"


def test_refresh_rebuilds_embeddings(store, fake_sentence_transformers, tmp_path: Path):
    retriever = MemoryRetriever(store, RetrievalConfig(method="embedding"))
    first_model = retriever._emb_model
    assert retriever._doc_embeddings.shape[0] == 2
    store.add_controller(
        memory_id="prose",
        text="narrative essay style",
        controller_path=_controller(tmp_path, "prose"),
    )
    retriever.refresh()
    assert retriever._doc_embeddings.shape[0] == 3
    assert retriever._emb_model is not first_model


# --------------------------------------------------------------------------
# embedding retrieval
# --------------------------------------------------------------------------


def test_embedding_requires_optional_dependency(store, no_sentence_transformers):
    with pytest.raises(RuntimeError, match="sentence-transformers"):
        MemoryRetriever(store, RetrievalConfig(method="embedding"))


def test_hybrid_requires_optional_dependency(store, no_sentence_transformers):
    with pytest.raises(RuntimeError, match="pip install sentence-transformers"):
        MemoryRetriever(store, RetrievalConfig(method="hybrid"))


def test_embedding_uses_configured_model_and_device(store, fake_sentence_transformers):
    retriever = MemoryRetriever(
        store,
        RetrievalConfig(method="embedding", embedding_model="fake/model", embedding_device="cpu"),
    )
    assert retriever._emb_model.model_name == "fake/model"
    assert retriever._emb_model.device == "cpu"


def test_embedding_ranks_relevant_item_first(store, fake_sentence_transformers):
    retriever = MemoryRetriever(store, RetrievalConfig(method="embedding"))
    hits = retriever.search("arithmetic addition", top_k=2, min_score=0.0)
    assert hits[0].item.id == "math"


def test_embedding_search_on_empty_store(tmp_path: Path, fake_sentence_transformers):
    empty = ControllerMemoryStore(tmp_path / "empty")
    retriever = MemoryRetriever(empty, RetrievalConfig(method="embedding"))
    assert retriever._doc_embeddings.shape[0] == 0
    assert retriever.search("anything", top_k=2) == []


def test_embedding_scores_respect_tag_filtered_row_mapping(store, fake_sentence_transformers):
    # Tag filtering changes the candidate list but embedding rows are indexed
    # against the full item list; the mapping must stay correct.
    retriever = MemoryRetriever(store, RetrievalConfig(method="embedding"))
    hits = retriever.search("python comprehension", top_k=2, tag="code", min_score=0.0)
    assert [h.item.id for h in hits] == ["code"]


def test_embedding_scores_are_recomputed_lazily(store, fake_sentence_transformers):
    retriever = MemoryRetriever(store, RetrievalConfig(method="embedding"))
    retriever._emb_model = None
    retriever._doc_embeddings = None
    hits = retriever.search("arithmetic", top_k=1, min_score=0.0)
    assert hits and retriever._emb_model is not None


# --------------------------------------------------------------------------
# hybrid retrieval
# --------------------------------------------------------------------------


def test_hybrid_blends_both_signals(store, fake_sentence_transformers):
    retriever = MemoryRetriever(store, RetrievalConfig(method="hybrid"))
    hits = retriever.search("arithmetic addition", top_k=2, min_score=0.0)
    assert hits[0].item.id == "math"
    assert all(0.0 <= h.score <= 1.0 for h in hits)


def test_hybrid_alpha_one_matches_embedding_ranking(store, fake_sentence_transformers):
    hybrid = MemoryRetriever(store, RetrievalConfig(method="hybrid", hybrid_alpha=1.0))
    embedding = MemoryRetriever(store, RetrievalConfig(method="embedding"))
    hybrid_order = [h.item.id for h in hybrid.search("arithmetic", top_k=2, min_score=0.0)]
    embedding_order = [h.item.id for h in embedding.search("arithmetic", top_k=2, min_score=0.0)]
    assert hybrid_order == embedding_order


def test_hybrid_alpha_zero_matches_lexical_ranking(store, fake_sentence_transformers):
    hybrid = MemoryRetriever(store, RetrievalConfig(method="hybrid", hybrid_alpha=0.0))
    lexical = MemoryRetriever(store, RetrievalConfig(method="lexical"))
    hybrid_order = [h.item.id for h in hybrid.search("arithmetic", top_k=2, min_score=0.0)]
    lexical_order = [h.item.id for h in lexical.search("arithmetic", top_k=2, min_score=0.0)]
    assert hybrid_order == lexical_order


def test_hybrid_results_are_sorted_descending(store, fake_sentence_transformers):
    retriever = MemoryRetriever(store, RetrievalConfig(method="hybrid"))
    hits = retriever.search("arithmetic python", top_k=5, min_score=0.0)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_soft_deleted_items_are_not_retrievable(store, tmp_path: Path):
    store.delete("math", hard=False)
    retriever = MemoryRetriever(store, RetrievalConfig(method="lexical"))
    assert [h.item.id for h in retriever.search("arithmetic", top_k=3, min_score=0.0)] == ["code"]
