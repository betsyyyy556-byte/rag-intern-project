from pathlib import Path

import pytest

from rag_app.evaluation import evaluate_result
from rag_app.ingestion import load_documents
from rag_app.ollama_embeddings import validate_embeddings
from rag_app.retrieval import (
    cosine_similarity,
    retrieve,
)


def test_load_documents(tmp_path):
    first_file = tmp_path / "rag_intro.txt"
    second_file = tmp_path / "embedding_intro.txt"

    first_file.write_text(
        "  RAG先检索资料再生成答案。  ",
        encoding="utf-8",
    )
    second_file.write_text(
        "Embedding把文本转换成向量。",
        encoding="utf-8",
    )

    documents = load_documents(tmp_path)

    assert len(documents) == 2

    document_map = {
        item["chunk_id"]: item
        for item in documents
    }

    assert document_map["rag_intro"]["text"] == (
        "RAG先检索资料再生成答案。"
    )
    assert document_map["embedding_intro"]["source"] == (
        str(second_file.resolve())
    )


def test_load_documents_rejects_empty_directory(
    tmp_path,
):
    with pytest.raises(
        ValueError,
        match="没有可用",
    ):
        load_documents(tmp_path)


def test_cosine_similarity():
    score = cosine_similarity(
        [1.0, 0.0],
        [1.0, 0.0],
    )

    assert score == pytest.approx(1.0)


def test_cosine_similarity_rejects_zero_vector():
    with pytest.raises(
        ValueError,
        match="零向量",
    ):
        cosine_similarity(
            [0.0, 0.0],
            [1.0, 0.0],
        )


def test_retrieve_sorts_by_similarity():
    documents = [
        {
            "chunk_id": "relevant",
            "text": "相关资料",
            "source": "relevant.txt",
        },
        {
            "chunk_id": "unrelated",
            "text": "无关资料",
            "source": "unrelated.txt",
        },
    ]

    vectors = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    results = retrieve(
        question_vector=[1.0, 0.0],
        documents=documents,
        document_vectors=vectors,
        top_k=1,
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "relevant"
    assert results[0]["score"] == pytest.approx(1.0)


def test_validate_embeddings_rejects_wrong_count():
    with pytest.raises(
        ValueError,
        match="Embedding数量错误",
    ):
        validate_embeddings(
            vectors=[[0.1, 0.2]],
            expected_count=2,
        )


def test_evaluate_valid_citation(tmp_path):
    source = tmp_path / "rag_intro.txt"
    source.write_text(
        "RAG资料",
        encoding="utf-8",
    )

    evidence = [
        {
            "chunk_id": "rag_intro",
            "text": "RAG资料",
            "source": str(source),
        }
    ]

    result = {
        "behavior": "answer",
        "citations": [
            {
                "chunk_id": "rag_intro",
                "source": str(source),
            }
        ],
    }

    evaluation = evaluate_result(
        result=result,
        evidence=evidence,
    )

    assert evaluation["citations_match_evidence"] is True
    assert evaluation["citation_sources_exist"] is True
    assert evaluation["citations_valid"] is True


def test_evaluate_rejects_unknown_citation(tmp_path):
    source = tmp_path / "rag_intro.txt"
    source.write_text(
        "RAG资料",
        encoding="utf-8",
    )

    evidence = [
        {
            "chunk_id": "rag_intro",
            "text": "RAG资料",
            "source": str(source),
        }
    ]

    result = {
        "behavior": "answer",
        "citations": [
            {
                "chunk_id": "invented_chunk",
                "source": str(source),
            }
        ],
    }

    evaluation = evaluate_result(
        result=result,
        evidence=evidence,
    )

    assert evaluation["citations_match_evidence"] is False
    assert evaluation["citations_valid"] is False