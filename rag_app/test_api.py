from unittest.mock import patch

from fastapi.testclient import TestClient

from rag_app.api import app
from rag_app.service import (
    DependencyServiceError,
    IndexNotReadyError,
)


client = TestClient(
    app,
    raise_server_exceptions=False,
)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_index():
    fake_report = {
        "collection": "rag_documents",
        "document_count": 3,
        "before_count": 0,
        "after_count": 3,
    }

    with (
        patch(
            "rag_app.api.load_config",
            return_value={"test": True},
        ),
        patch(
            "rag_app.api.index_documents",
            return_value=fake_report,
        ),
    ):
        response = client.post("/index")

    assert response.status_code == 200
    assert response.json()["status"] == "indexed"
    assert response.json()["index"] == fake_report


def test_ask():
    fake_answer = {
        "question": "什么是RAG？",
        "result": {
            "answer": "RAG先检索再生成。",
        },
    }

    with (
        patch(
            "rag_app.api.load_config",
            return_value={"test": True},
        ),
        patch(
            "rag_app.api.answer_question",
            return_value=fake_answer,
        ) as mock_answer,
    ):
        response = client.post(
            "/ask",
            json={
                "question": "什么是RAG？",
            },
        )

    assert response.status_code == 200
    assert response.json() == fake_answer

    mock_answer.assert_called_once_with(
        config={"test": True},
        question="什么是RAG？",
    )


def test_ask_rejects_empty_question():
    response = client.post(
        "/ask",
        json={
            "question": "   ",
        },
    )

    assert response.status_code == 422


def test_ask_rejects_bad_json():
    response = client.post(
        "/ask",
        content="{bad json",
        headers={
            "Content-Type": "application/json",
        },
    )

    assert response.status_code == 422


def test_ask_without_index():
    with (
        patch(
            "rag_app.api.load_config",
            return_value={"test": True},
        ),
        patch(
            "rag_app.api.answer_question",
            side_effect=IndexNotReadyError(
                "知识库索引尚未建立"
            ),
        ),
    ):
        response = client.post(
            "/ask",
            json={
                "question": "什么是RAG？",
            },
        )

    assert response.status_code == 409
    assert "尚未建立" in response.json()["detail"]


def test_ask_dependency_failure():
    with (
        patch(
            "rag_app.api.load_config",
            return_value={"test": True},
        ),
        patch(
            "rag_app.api.answer_question",
            side_effect=DependencyServiceError(
                "Embedding服务失败"
            ),
        ),
    ):
        response = client.post(
            "/ask",
            json={
                "question": "什么是RAG？",
            },
        )

    assert response.status_code == 503
    assert "Embedding服务失败" in (
        response.json()["detail"]
    )


def test_ask_internal_failure():
    with (
        patch(
            "rag_app.api.load_config",
            return_value={"test": True},
        ),
        patch(
            "rag_app.api.answer_question",
            side_effect=Exception(
                "不应暴露的内部细节"
            ),
        ),
    ):
        response = client.post(
            "/ask",
            json={
                "question": "什么是RAG？",
            },
        )

    assert response.status_code == 500
    assert response.json() == {
        "detail": "服务器内部错误",
        "error_type": "internal_error",
    }