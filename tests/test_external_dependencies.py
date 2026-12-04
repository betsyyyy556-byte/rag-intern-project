import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from rag_app.generation import generate_answer
from rag_app.ollama_embeddings import request_embedding
from rag_app.reranker import rerank_candidates
from rag_app.reranker import load_reranker


class FakeHttpResponse:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(
        self,
        exception_type,
        exception,
        traceback,
    ):
        return False

    def read(self):
        return json.dumps(
            self.data
        ).encode("utf-8")


def make_candidates():
    return [
        {
            "chunk_id": "first",
            "text": "普通候选资料",
            "source": "first.txt",
            "score": 0.9,
        },
        {
            "chunk_id": "second",
            "text": "与问题最相关的资料",
            "source": "second.txt",
            "score": 0.8,
        },
    ]


def test_reranker_prefers_local_cache():
    fake_model = MagicMock()

    with (
        patch.dict(
            "rag_app.reranker._MODEL_CACHE",
            {},
            clear=True,
        ),
        patch(
            "rag_app.reranker.CrossEncoder",
            return_value=fake_model,
        ) as mock_cross_encoder,
    ):
        result = load_reranker("fake-model")

    assert result is fake_model
    mock_cross_encoder.assert_called_once_with(
        "fake-model",
        local_files_only=True,
    )


def test_reranker_downloads_when_cache_missing():
    fake_model = MagicMock()

    with (
        patch.dict(
            "rag_app.reranker._MODEL_CACHE",
            {},
            clear=True,
        ),
        patch(
            "rag_app.reranker.CrossEncoder",
            side_effect=[
                OSError("本地没有模型"),
                fake_model,
            ],
        ) as mock_cross_encoder,
    ):
        result = load_reranker("fake-model")

    assert result is fake_model
    assert mock_cross_encoder.call_args_list == [
        (('fake-model',), {'local_files_only': True}),
        (('fake-model',), {}),
    ]


def test_embedding_uses_mock_response():
    fake_response = FakeHttpResponse(
        {
            "embeddings": [
                [0.1, 0.2, 0.3],
            ]
        }
    )

    with patch(
        "rag_app.ollama_embeddings.urlopen",
        return_value=fake_response,
    ) as mock_urlopen:
        vectors = request_embedding(
            texts=["测试文本"],
            base_url="http://fake-ollama",
            model="fake-model",
        )

    assert vectors == [[0.1, 0.2, 0.3]]
    mock_urlopen.assert_called_once()


def test_embedding_timeout():
    with patch(
        "rag_app.ollama_embeddings.urlopen",
        side_effect=TimeoutError,
    ):
        with pytest.raises(
            ValueError,
            match="请求超时",
        ):
            request_embedding(
                texts=["测试文本"],
                base_url="http://fake-ollama",
                model="fake-model",
            )


def test_reranker_uses_mock_model():
    fake_model = MagicMock()
    fake_model.predict.return_value = np.array(
        [0.1, 0.9]
    )

    with patch(
        "rag_app.reranker.load_reranker",
        return_value=fake_model,
    ) as mock_loader:
        result = rerank_candidates(
            question="哪条资料最相关？",
            candidates=make_candidates(),
            model_name="fake-reranker",
            top_k=1,
            batch_size=2,
            timeout_seconds=10,
        )

    assert result["items"][0]["chunk_id"] == "second"
    assert result["items"][0]["rerank_score"] == (
        pytest.approx(0.9)
    )

    mock_loader.assert_called_once_with(
        "fake-reranker"
    )
    fake_model.predict.assert_called_once()


def test_reranker_rejects_wrong_score_count():
    fake_model = MagicMock()
    fake_model.predict.return_value = np.array(
        [0.1, 0.9]
    )

    with patch(
        "rag_app.reranker.load_reranker",
        return_value=fake_model,
    ):
        with pytest.raises(
            ValueError,
            match="返回数量错误",
        ):
            rerank_candidates(
                question="哪条资料最相关？",
                candidates=make_candidates(),
                model_name="fake-reranker",
                top_k=1,
                batch_size=2,
                timeout_seconds=10,
                demo_count_error=True,
            )


def test_generation_uses_mock_deepseek():
    evidence = [
        {
            "chunk_id": "rag_intro",
            "text": "RAG会先检索证据。",
            "source": "rag_intro.txt",
        }
    ]

    model_content = json.dumps(
        {
            "answer": "RAG会先检索证据。",
            "used_chunk_ids": ["rag_intro"],
        },
        ensure_ascii=False,
    )

    fake_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=model_content
                )
            )
        ]
    )

    with patch(
        "rag_app.generation.OpenAI"
    ) as mock_openai:
        mock_openai.return_value.chat.completions.create.return_value = (
            fake_response
        )

        result = generate_answer(
            question="RAG会先做什么？",
            evidence=evidence,
            model_name="fake-model",
            api_key="fake-key",
            base_url="https://fake-api",
        )

    assert result["behavior"] == "answer"
    assert result["answer"] == "RAG会先检索证据。"
    assert result["citations"] == [
        {
            "chunk_id": "rag_intro",
            "source": "rag_intro.txt",
        }
    ]

    mock_openai.assert_called_once_with(
        api_key="fake-key",
        base_url="https://fake-api",
        timeout=60.0,
        max_retries=1,
    )


def test_generation_rejects_bad_json():
    evidence = [
        {
            "chunk_id": "rag_intro",
            "text": "RAG资料",
            "source": "rag_intro.txt",
        }
    ]

    fake_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="这不是JSON"
                )
            )
        ]
    )

    with patch(
        "rag_app.generation.OpenAI"
    ) as mock_openai:
        mock_openai.return_value.chat.completions.create.return_value = (
            fake_response
        )

        with pytest.raises(
            ValueError,
            match="合法JSON",
        ):
            generate_answer(
                question="什么是RAG？",
                evidence=evidence,
                model_name="fake-model",
                api_key="fake-key",
                base_url="https://fake-api",
            )
