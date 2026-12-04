_LOCATION_FIELDS = (
    "source_file",
    "document_type",
    "page_number",
    "paragraph_index",
    "position",
)


def prepare_dense_results(results):
    prepared = []

    for rank, result in enumerate(
        results,
        start=1,
    ):
        item = dict(result)
        item["dense_rank"] = rank
        item["dense_score"] = result.get("score")
        item["bm25_rank"] = None
        item["bm25_score"] = None
        item["rrf_score"] = None
        prepared.append(item)

    return prepared


def reciprocal_rank_fusion(
    dense_results,
    bm25_results,
    rrf_k,
    top_k,
):
    if rrf_k < 1:
        raise ValueError(
            "RRF k必须大于0"
        )

    if top_k < 1:
        raise ValueError(
            "RRF top_k必须大于0"
        )

    if not dense_results and not bm25_results:
        raise ValueError(
            "Dense和BM25结果不能同时为空"
        )

    merged = {}
    route_seen = {
        "dense": set(),
        "bm25": set(),
    }

    routes = [
        ("dense", dense_results),
        ("bm25", bm25_results),
    ]

    for route_name, results in routes:
        for rank, result in enumerate(
            results,
            start=1,
        ):
            chunk_id = result.get("chunk_id")

            if not chunk_id:
                raise ValueError(
                    f"{route_name}结果缺少chunk_id"
                )

            if chunk_id in route_seen[route_name]:
                raise ValueError(
                    f"{route_name}结果包含重复"
                    f"chunk_id：{chunk_id}"
                )

            route_seen[route_name].add(chunk_id)

            if chunk_id not in merged:
                merged[chunk_id] = {
                    "chunk_id": chunk_id,
                    "text": result["text"],
                    "source": result["source"],
                    "dense_rank": None,
                    "dense_score": None,
                    "bm25_rank": None,
                    "bm25_score": None,
                    "rrf_score": 0.0,
                }

                for field in _LOCATION_FIELDS:
                    if field in result:
                        merged[chunk_id][field] = (
                            result[field]
                        )

            else:
                existing = merged[chunk_id]

                if (
                    existing["text"] != result["text"]
                    or existing["source"]
                    != result["source"]
                ):
                    raise ValueError(
                        f"Chunk {chunk_id}在两路"
                        "结果中的内容不一致"
                    )

                for field in _LOCATION_FIELDS:
                    if field not in result:
                        continue

                    if (
                        field in existing
                        and existing[field]
                        != result[field]
                    ):
                        raise ValueError(
                            f"Chunk {chunk_id}的"
                            f"{field}不一致"
                        )

                    existing[field] = result[field]

            item = merged[chunk_id]

            if route_name == "dense":
                item["dense_rank"] = rank
                item["dense_score"] = result.get(
                    "dense_score",
                    result.get("score"),
                )
            else:
                item["bm25_rank"] = rank
                item["bm25_score"] = result.get(
                    "bm25_score"
                )

            item["rrf_score"] += 1.0 / (
                rrf_k + rank
            )

    fused = list(merged.values())

    for item in fused:
        item["rrf_score"] = round(
            item["rrf_score"],
            8,
        )
        item["score"] = item["rrf_score"]
        item["score_type"] = "rrf"

    fused.sort(
        key=lambda item: (
            -item["rrf_score"],
            item["chunk_id"],
        )
    )

    for rank, item in enumerate(
        fused,
        start=1,
    ):
        item["hybrid_rank"] = rank

    return fused[:min(top_k, len(fused))]