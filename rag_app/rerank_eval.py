import json
from pathlib import Path

from dotenv import load_dotenv

from rag_app.chroma_store import (
    load_existing_collection,
    query_collection,
)
from rag_app.config import load_config
from rag_app.ollama_embeddings import embed_texts
from rag_app.reranker import rerank_candidates


def reciprocal_rank(items, gold_chunk_id):
    for rank, item in enumerate(items, start=1):
        if item["chunk_id"] == gold_chunk_id:
            return 1.0 / rank

    return 0.0


def main():
    load_dotenv()

    try:
        config = load_config()

        cases_path = Path(
            "rerank_cases.json"
        ).resolve()

        cases = json.loads(
            cases_path.read_text(encoding="utf-8")
        )

        collection = load_existing_collection(
            path=config["chroma_path"],
            name=config["chroma_collection"],
            embedding_model=config["embedding_model"],
        )

        reports = []

        for case in cases:
            query_result = embed_texts(
                texts=[case["question"]],
                base_url=config["ollama_base_url"],
                model=config["embedding_model"],
                batch_size=1,
            )

            candidates = query_collection(
                collection=collection,
                query_vector=query_result["vectors"][0],
                embedding_model=config["embedding_model"],
                top_k=config["retrieve_k"],
            )

            rerank_result = rerank_candidates(
                question=case["question"],
                candidates=candidates,
                model_name=config["rerank_model"],
                top_k=config["rerank_top_k"],
                batch_size=config["rerank_batch_size"],
                timeout_seconds=config["rerank_timeout"],
            )

            reranked = rerank_result["items"]
            gold_id = case["gold_chunk_id"]

            reports.append(
                {
                    "question": case["question"],
                    "gold_chunk_id": gold_id,
                    "retrieval_order": [
                        item["chunk_id"]
                        for item in candidates
                    ],
                    "rerank_order": [
                        item["chunk_id"]
                        for item in reranked
                    ],
                    "retrieval_rr": reciprocal_rank(
                        candidates,
                        gold_id,
                    ),
                    "rerank_rr": reciprocal_rank(
                        reranked,
                        gold_id,
                    ),
                    "rerank_ms": (
                        rerank_result[
                            "report"
                        ]["total_ms"]
                    ),
                }
            )

        retrieval_mrr = sum(
            item["retrieval_rr"]
            for item in reports
        ) / len(reports)

        rerank_mrr = sum(
            item["rerank_rr"]
            for item in reports
        ) / len(reports)

        average_rerank_ms = sum(
            item["rerank_ms"]
            for item in reports
        ) / len(reports)

        output = {
            "case_count": len(reports),
            "retrieval_mrr": round(
                retrieval_mrr,
                4,
            ),
            "rerank_mrr": round(
                rerank_mrr,
                4,
            ),
            "mrr_change": round(
                rerank_mrr - retrieval_mrr,
                4,
            ),
            "average_rerank_ms": round(
                average_rerank_ms,
                2,
            ),
            "cases": reports,
        }

        print(
            json.dumps(
                output,
                ensure_ascii=False,
                indent=2,
            )
        )

        return 0

    except (
        OSError,
        ValueError,
        RuntimeError,
        TimeoutError,
        json.JSONDecodeError,
    ) as error:
        print(f"评测失败：{error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())