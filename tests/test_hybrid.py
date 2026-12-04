import pytest

from rag_app.bm25_retriever import retrieve_bm25
from rag_app.hybrid_retriever import (
    reciprocal_rank_fusion,
)


class FakeCollection:
    def get(self, include):
        return {
            "ids": [
                "rag_intro",
                "embedding_intro",
            ],
            "documents": [
                "RAG先检索外部知识库，再根据证据生成答案。",
                "Embedding把文本转换为固定维度的向量。",
            ],
            "metadatas": [
                {"source": "rag_intro.txt"},
                {"source": "embedding_intro.txt"},
            ],
        }


def make_dense_results():
    return [
        {
            "chunk_id": "embedding_intro",
            "text": "Embedding把文本转换成向量。",
            "source": "embedding_intro.txt",
            "score": 0.91,
        },
        {
            "chunk_id": "rag_intro",
            "text": "RAG先检索再生成。",
            "source": "rag_intro.txt",
            "score": 0.82,
        },
    ]


def make_bm25_results():
    return [
        {
            "chunk_id": "rag_intro",
            "text": "RAG先检索再生成。",
            "source": "rag_intro.txt",
            "bm25_score": 2.4,
        }
    ]


def test_bm25_finds_exact_term():
    results = retrieve_bm25(
        question="什么是Embedding？",
        collection=FakeCollection(),
        top_k=2,
    )

    assert results
    assert results[0]["chunk_id"] == "embedding_intro"
    assert isinstance(
        results[0]["bm25_score"],
        float,
    )


def test_bm25_rejects_empty_question():
    with pytest.raises(ValueError, match="不能为空"):
        retrieve_bm25(
            question="   ",
            collection=FakeCollection(),
            top_k=2,
        )


def test_rrf_merges_cross_route_duplicate():
    results = reciprocal_rank_fusion(
        dense_results=make_dense_results(),
        bm25_results=make_bm25_results(),
        rrf_k=60,
        top_k=3,
    )

    ids = [item["chunk_id"] for item in results]
    assert ids.count("rag_intro") == 1

    rag_item = next(
        item
        for item in results
        if item["chunk_id"] == "rag_intro"
    )

    assert rag_item["dense_rank"] == 2
    assert rag_item["bm25_rank"] == 1
    assert rag_item["rrf_score"] > 0


def test_rrf_allows_one_empty_route():
    results = reciprocal_rank_fusion(
        dense_results=make_dense_results(),
        bm25_results=[],
        rrf_k=60,
        top_k=2,
    )

    assert len(results) == 2
    assert all(
        item["bm25_rank"] is None
        for item in results
    )


def test_rrf_rejects_both_empty_routes():
    with pytest.raises(
        ValueError,
        match="不能同时为空",
    ):
        reciprocal_rank_fusion(
            dense_results=[],
            bm25_results=[],
            rrf_k=60,
            top_k=2,
        )
