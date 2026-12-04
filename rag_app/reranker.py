import math
import time

from sentence_transformers import CrossEncoder


_MODEL_CACHE = {}


def load_reranker(model_name):
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    try:
        model = CrossEncoder(
            model_name,
            local_files_only=True,
        )
    except Exception as local_error:
        try:
            model = CrossEncoder(model_name)
        except Exception as download_error:
            raise RuntimeError(
                "Reranker本地缓存不可用，"
                "联网下载也失败："
                f"{download_error}"
            ) from download_error

    _MODEL_CACHE[model_name] = model
    return model


def validate_candidates(candidates):
    if not isinstance(candidates, list) or not candidates:
        raise ValueError(
            "Reranker候选列表不能为空"
        )

    required_fields = {
        "chunk_id",
        "text",
        "source",
    }

    for index, candidate in enumerate(candidates):
        missing = required_fields - candidate.keys()

        if missing:
            raise ValueError(
                f"第{index}个候选缺少字段："
                f"{sorted(missing)}"
            )


def rerank_candidates(
    question,
    candidates,
    model_name,
    top_k,
    batch_size,
    timeout_seconds,
    demo_count_error=False,
):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("重排问题不能为空")

    validate_candidates(candidates)

    if top_k < 1:
        raise ValueError("top_k必须大于0")

    total_start = time.perf_counter()
    load_start = time.perf_counter()

    model = load_reranker(model_name)

    load_ms = (
        time.perf_counter() - load_start
    ) * 1000

    if (
        time.perf_counter() - total_start
        > timeout_seconds
    ):
        raise TimeoutError(
            "Reranker模型加载超过时间限制"
        )

    pairs = [
        [question, candidate["text"]]
        for candidate in candidates
    ]

    inference_start = time.perf_counter()

    try:
        raw_scores = model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
        )
    except Exception as error:
        raise RuntimeError(
            f"Reranker推理失败：{error}"
        ) from error

    inference_ms = (
        time.perf_counter() - inference_start
    ) * 1000

    if (
        time.perf_counter() - total_start
        > timeout_seconds
    ):
        raise TimeoutError(
            "Reranker执行超过时间限制"
        )

    scores = [
        float(value)
        for value in raw_scores.reshape(-1).tolist()
    ]

    if demo_count_error:
        scores.pop()

    if len(scores) != len(candidates):
        raise ValueError(
            "Reranker返回数量错误："
            f"候选有{len(candidates)}个，"
            f"分数有{len(scores)}个"
        )

    if not all(
        math.isfinite(score)
        for score in scores
    ):
        raise ValueError(
            "Reranker返回了非法分数"
        )

    ranked = []

    for retrieval_rank, (candidate, score) in enumerate(
        zip(candidates, scores),
        start=1,
    ):
        item = dict(candidate)
        item["retrieval_rank"] = retrieval_rank
        item["retrieval_score"] = candidate.get(
            "score"
        )
        item["rerank_score"] = round(score, 6)
        ranked.append(item)

    ranked.sort(
        key=lambda item: item["rerank_score"],
        reverse=True,
    )

    for rerank_rank, item in enumerate(
        ranked,
        start=1,
    ):
        item["rerank_rank"] = rerank_rank

    selected = ranked[:min(top_k, len(ranked))]

    total_ms = (
        time.perf_counter() - total_start
    ) * 1000

    return {
        "items": selected,
        "report": {
            "model": model_name,
            "candidate_count": len(candidates),
            "selected_count": len(selected),
            "before_order": [
                item["chunk_id"]
                for item in candidates
            ],
            "after_order": [
                item["chunk_id"]
                for item in ranked
            ],
            "load_ms": round(load_ms, 2),
            "inference_ms": round(
                inference_ms,
                2,
            ),
            "total_ms": round(total_ms, 2),
        },
    }
