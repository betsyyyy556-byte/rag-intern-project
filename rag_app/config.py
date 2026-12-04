import os
import sys
from pathlib import Path


def read_int(name, default, minimum, maximum):
    text = os.getenv(name, str(default))

    try:
        value = int(text)
    except ValueError as error:
        raise ValueError(
            f"{name}必须是整数"
        ) from error

    if not minimum <= value <= maximum:
        raise ValueError(
            f"{name}必须在{minimum}到{maximum}之间"
        )

    return value


def read_float(name, default, minimum):
    text = os.getenv(name, str(default))

    try:
        value = float(text)
    except ValueError as error:
        raise ValueError(
            f"{name}必须是数字"
        ) from error

    if value <= minimum:
        raise ValueError(
            f"{name}必须大于{minimum}"
        )

    return value


def read_choice(name, default, choices):
    value = os.getenv(
        name,
        default,
    ).strip().lower()

    if value not in choices:
        allowed = "、".join(sorted(choices))
        raise ValueError(
            f"{name}必须是以下值之一：{allowed}"
        )

    return value


def load_config():
    if sys.version_info < (3, 11):
        raise ValueError(
            "本项目要求Python 3.11或更高版本"
        )

    data_dir_text = os.getenv("RAG_DATA_DIR")

    if not data_dir_text:
        raise ValueError("缺少环境变量RAG_DATA_DIR")

    data_dir = Path(
        data_dir_text
    ).expanduser().resolve()

    if not data_dir.exists():
        raise ValueError(
            f"数据目录不存在：{data_dir}"
        )

    if not data_dir.is_dir():
        raise ValueError(
            f"RAG_DATA_DIR必须指向文件夹：{data_dir}"
        )

    retrieval_mode = read_choice(
        "RAG_RETRIEVAL_MODE",
        "hybrid",
        {"dense", "hybrid"},
    )

    retrieve_k = read_int(
        "RAG_RETRIEVE_K",
        3,
        1,
        50,
    )

    bm25_top_k = read_int(
        "RAG_BM25_TOP_K",
        3,
        1,
        50,
    )

    hybrid_top_k = read_int(
        "RAG_HYBRID_TOP_K",
        5,
        1,
        100,
    )

    rrf_k = read_int(
        "RAG_RRF_K",
        60,
        1,
        1000,
    )

    rerank_top_k = read_int(
        "RAG_RERANK_TOP_K",
        2,
        1,
        20,
    )

    candidate_limit = (
        hybrid_top_k
        if retrieval_mode == "hybrid"
        else retrieve_k
    )

    if rerank_top_k > candidate_limit:
        raise ValueError(
            "RAG_RERANK_TOP_K不能大于候选数量"
        )

    model_name = os.getenv(
        "RAG_MODEL_NAME",
        "deepseek-chat",
    ).strip()

    api_key = os.getenv(
        "DEEPSEEK_API_KEY",
        "",
    ).strip()

    if not api_key:
        raise ValueError(
            "缺少环境变量DEEPSEEK_API_KEY"
        )

    deepseek_base_url = os.getenv(
        "DEEPSEEK_BASE_URL",
        "https://api.deepseek.com",
    ).strip().rstrip("/")

    ollama_base_url = os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434",
    ).strip().rstrip("/")

    embedding_model = os.getenv(
        "OLLAMA_EMBED_MODEL",
        "bge-m3",
    ).strip()

    embedding_batch_size = read_int(
        "OLLAMA_EMBED_BATCH_SIZE",
        2,
        1,
        64,
    )

    chroma_path = Path(
        os.getenv(
            "CHROMA_PATH",
            "./chroma_data",
        )
    ).expanduser().resolve()

    chroma_collection = os.getenv(
        "CHROMA_COLLECTION",
        "rag_documents",
    ).strip()

    rerank_model = os.getenv(
        "RERANK_MODEL",
        "BAAI/bge-reranker-base",
    ).strip()

    rerank_batch_size = read_int(
        "RERANK_BATCH_SIZE",
        4,
        1,
        32,
    )

    rerank_timeout = read_float(
        "RERANK_TIMEOUT_SECONDS",
        600,
        0,
    )

    return {
        "data_dir": data_dir,
        "retrieval_mode": retrieval_mode,
        "retrieve_k": retrieve_k,
        "bm25_top_k": bm25_top_k,
        "hybrid_top_k": hybrid_top_k,
        "rrf_k": rrf_k,
        "rerank_top_k": rerank_top_k,
        "model_name": model_name,
        "api_key": api_key,
        "deepseek_base_url": deepseek_base_url,
        "ollama_base_url": ollama_base_url,
        "embedding_model": embedding_model,
        "embedding_batch_size": embedding_batch_size,
        "chroma_path": chroma_path,
        "chroma_collection": chroma_collection,
        "rerank_model": rerank_model,
        "rerank_batch_size": rerank_batch_size,
        "rerank_timeout": rerank_timeout,
    }
