import logging
import time

from langfuse import get_client, propagate_attributes

from rag_app.bm25_retriever import retrieve_bm25
from rag_app.chroma_store import (
    create_or_load_collection,
    load_existing_collection,
    query_collection,
    upsert_documents,
)
from rag_app.evaluation import evaluate_result
from rag_app.generation import (
    build_evidence_text,
    generate_answer,
)
from rag_app.hybrid_retriever import (
    prepare_dense_results,
    reciprocal_rank_fusion,
)
from rag_app.ingestion import load_documents
from rag_app.logging_config import (
    get_correlation_id,
    log_event,
)
from rag_app.ollama_embeddings import embed_texts
from rag_app.reranker import rerank_candidates


logger = logging.getLogger(__name__)


class IndexNotReadyError(RuntimeError):
    pass


class DependencyServiceError(RuntimeError):
    pass


def start_stage(stage, **fields):
    log_event(
        logger,
        f"{stage}_started",
        stage=stage,
        **fields,
    )

    return time.perf_counter()


def finish_stage(stage, started_at, **fields):
    duration_ms = (
        time.perf_counter() - started_at
    ) * 1000

    log_event(
        logger,
        f"{stage}_finished",
        stage=stage,
        duration_ms=round(duration_ms, 2),
        **fields,
    )


def trace_stage(
    name,
    observation_type="span",
    input_data=None,
    model=None,
):
    parameters = {
        "name": name,
        "as_type": observation_type,
    }

    if input_data is not None:
        parameters["input"] = input_data

    if model is not None:
        parameters["model"] = model

    return get_client().start_as_current_observation(
        **parameters
    )


def index_documents(config):
    started = start_stage("load_documents")

    documents = load_documents(
        config["data_dir"]
    )

    finish_stage(
        "load_documents",
        started,
        document_count=len(documents),
    )

    started = start_stage("embed_documents")

    try:
        document_result = embed_texts(
            texts=[
                document["text"]
                for document in documents
            ],
            base_url=config["ollama_base_url"],
            model=config["embedding_model"],
            batch_size=config["embedding_batch_size"],
        )
    except (
        ValueError,
        RuntimeError,
        TimeoutError,
    ) as error:
        raise DependencyServiceError(
            f"Embedding服务失败：{error}"
        ) from error

    finish_stage(
        "embed_documents",
        started,
        document_count=len(documents),
        dimension=document_result["dimension"],
    )

    started = start_stage("upsert_documents")

    try:
        collection = create_or_load_collection(
            path=config["chroma_path"],
            name=config["chroma_collection"],
            embedding_model=document_result["model"],
            dimension=document_result["dimension"],
        )

        write_report = upsert_documents(
            collection=collection,
            documents=documents,
            vectors=document_result["vectors"],
            embedding_model=document_result["model"],
            dimension=document_result["dimension"],
        )
    except (
        ValueError,
        RuntimeError,
    ) as error:
        raise DependencyServiceError(
            f"向量库写入失败：{error}"
        ) from error

    finish_stage(
        "upsert_documents",
        started,
        collection=collection.name,
        after_count=write_report["after_count"],
    )

    return {
        "collection": collection.name,
        "document_count": len(documents),
        "dimension": document_result["dimension"],
        **write_report,
    }


def get_index_status(config):
    try:
        collection = load_existing_collection(
            path=config["chroma_path"],
            name=config["chroma_collection"],
            embedding_model=config["embedding_model"],
        )
    except RuntimeError as error:
        raise IndexNotReadyError(
            "知识库索引尚未建立或无法读取"
        ) from error

    return {
        "collection": collection.name,
        "count": collection.count(),
    }


def retrieve_candidates(
    config,
    question,
    collection,
    query_vector,
):
    with trace_stage(
        name="dense-retrieve",
        observation_type="retriever",
        input_data={
            "top_k": config["retrieve_k"],
        },
    ) as dense_span:
        started = start_stage("dense_retrieve")

        dense_raw = query_collection(
            collection=collection,
            query_vector=query_vector,
            embedding_model=config["embedding_model"],
            top_k=config["retrieve_k"],
        )

        dense_results = prepare_dense_results(
            dense_raw
        )

        dense_output = {
            "candidate_count": len(dense_results),
            "chunk_ids": [
                item["chunk_id"]
                for item in dense_results
            ],
        }

        dense_span.update(
            output=dense_output
        )

        finish_stage(
            "dense_retrieve",
            started,
            **dense_output,
        )

    if config["retrieval_mode"] == "dense":
        return {
            "mode": "dense",
            "dense_results": dense_results,
            "bm25_results": [],
            "candidates": dense_results,
        }

    with trace_stage(
        name="bm25-retrieve",
        observation_type="retriever",
        input_data={
            "top_k": config["bm25_top_k"],
        },
    ) as bm25_span:
        started = start_stage("bm25_retrieve")

        bm25_results = retrieve_bm25(
            question=question,
            collection=collection,
            top_k=config["bm25_top_k"],
        )

        bm25_output = {
            "candidate_count": len(bm25_results),
            "chunk_ids": [
                item["chunk_id"]
                for item in bm25_results
            ],
        }

        bm25_span.update(
            output=bm25_output
        )

        finish_stage(
            "bm25_retrieve",
            started,
            **bm25_output,
        )

    with trace_stage(
        name="rrf-fusion",
        input_data={
            "rrf_k": config["rrf_k"],
            "top_k": config["hybrid_top_k"],
            "dense_count": len(dense_results),
            "bm25_count": len(bm25_results),
        },
    ) as fusion_span:
        started = start_stage("fuse")

        fused = reciprocal_rank_fusion(
            dense_results=dense_results,
            bm25_results=bm25_results,
            rrf_k=config["rrf_k"],
            top_k=config["hybrid_top_k"],
        )

        fusion_output = {
            "candidate_count": len(fused),
            "chunk_ids": [
                item["chunk_id"]
                for item in fused
            ],
        }

        fusion_span.update(
            output=fusion_output
        )

        finish_stage(
            "fuse",
            started,
            **fusion_output,
        )

    return {
        "mode": "hybrid",
        "dense_results": dense_results,
        "bm25_results": bm25_results,
        "candidates": fused,
    }


def run_answer_pipeline(config, question):
    with trace_stage(
        name="load-index",
        input_data={
            "question_length": len(question),
        },
    ) as load_span:
        started = start_stage(
            "load_index",
            question_length=len(question),
        )

        try:
            collection = load_existing_collection(
                path=config["chroma_path"],
                name=config["chroma_collection"],
                embedding_model=config["embedding_model"],
            )
        except RuntimeError as error:
            raise IndexNotReadyError(
                "知识库索引尚未建立，请先调用/index"
            ) from error

        load_output = {
            "collection": collection.name,
            "document_count": collection.count(),
        }

        load_span.update(
            output=load_output
        )

        finish_stage(
            "load_index",
            started,
            **load_output,
        )

    with trace_stage(
        name="embed-query",
        observation_type="embedding",
        input_data={
            "text_count": 1,
            "model": config["embedding_model"],
        },
        model=config["embedding_model"],
    ) as embedding_span:
        started = start_stage("embed_query")

        try:
            query_result = embed_texts(
                texts=[question],
                base_url=config["ollama_base_url"],
                model=config["embedding_model"],
                batch_size=1,
            )
        except (
            ValueError,
            RuntimeError,
            TimeoutError,
        ) as error:
            raise DependencyServiceError(
                f"Embedding服务失败：{error}"
            ) from error

        embedding_output = {
            "dimension": query_result["dimension"],
        }

        embedding_span.update(
            output=embedding_output
        )

        finish_stage(
            "embed_query",
            started,
            **embedding_output,
        )

    with trace_stage(
        name="retrieve",
        observation_type="retriever",
        input_data={
            "retrieval_mode": config[
                "retrieval_mode"
            ],
        },
    ) as retrieval_span:
        started = start_stage("retrieve")

        try:
            retrieval = retrieve_candidates(
                config=config,
                question=question,
                collection=collection,
                query_vector=query_result["vectors"][0],
            )
        except (
            ValueError,
            RuntimeError,
        ) as error:
            raise IndexNotReadyError(
                f"知识库无法检索：{error}"
            ) from error

        retrieval_output = {
            "retrieval_mode": retrieval["mode"],
            "candidate_count": len(
                retrieval["candidates"]
            ),
        }

        retrieval_span.update(
            output=retrieval_output
        )

        finish_stage(
            "retrieve",
            started,
            **retrieval_output,
        )

    candidates = retrieval["candidates"]

    with trace_stage(
        name="rerank",
        observation_type="retriever",
        input_data={
            "candidate_count": len(candidates),
            "model": config["rerank_model"],
        },
        model=config["rerank_model"],
    ) as rerank_span:
        started = start_stage("rerank")

        try:
            rerank_result = rerank_candidates(
                question=question,
                candidates=candidates,
                model_name=config["rerank_model"],
                top_k=config["rerank_top_k"],
                batch_size=config[
                    "rerank_batch_size"
                ],
                timeout_seconds=config[
                    "rerank_timeout"
                ],
            )
        except (
            ValueError,
            RuntimeError,
            TimeoutError,
        ) as error:
            raise DependencyServiceError(
                f"Reranker服务失败：{error}"
            ) from error

        evidence = rerank_result["items"]

        rerank_output = {
            "candidate_count": len(candidates),
            "selected_count": len(evidence),
            "chunk_ids": [
                item["chunk_id"]
                for item in evidence
            ],
        }

        rerank_span.update(
            output=rerank_output
        )

        finish_stage(
            "rerank",
            started,
            **rerank_output,
        )

    with trace_stage(
        name="context",
        input_data={
            "evidence_count": len(evidence),
        },
    ) as context_span:
        started = start_stage("context")

        evidence_text = build_evidence_text(
            evidence
        )

        context_output = {
            "evidence_count": len(evidence),
            "context_characters": len(
                evidence_text
            ),
            "chunk_ids": [
                item["chunk_id"]
                for item in evidence
            ],
        }

        context_span.update(
            output=context_output
        )

        finish_stage(
            "context",
            started,
            **context_output,
        )

    with trace_stage(
        name="generation",
        observation_type="generation",
        input_data={
            "question_length": len(question),
            "evidence_count": len(evidence),
        },
        model=config["model_name"],
    ) as generation_span:
        started = start_stage("generate")

        try:
            result = generate_answer(
                question=question,
                evidence=evidence,
                model_name=config["model_name"],
                api_key=config["api_key"],
                base_url=config["deepseek_base_url"],
                evidence_text=evidence_text,
            )
        except (
            ValueError,
            RuntimeError,
            TimeoutError,
        ) as error:
            raise DependencyServiceError(
                f"生成服务失败：{error}"
            ) from error

        generation_output = {
            "behavior": result["behavior"],
            "citation_count": len(
                result["citations"]
            ),
        }

        generation_update = {
            "output": generation_output,
        }

        if result["usage"]:
            generation_update[
                "usage_details"
            ] = result["usage"]

        generation_span.update(
            **generation_update
        )

        finish_stage(
            "generate",
            started,
            **generation_output,
        )

    with trace_stage(
        name="citation-evaluation",
        observation_type="evaluator",
        input_data={
            "evidence_count": len(evidence),
            "citation_count": len(
                result["citations"]
            ),
        },
    ) as evaluation_span:
        started = start_stage("cite")

        evaluation = evaluate_result(
            result=result,
            evidence=evidence,
        )

        evaluation_output = {
            "citations_valid": evaluation[
                "citations_valid"
            ],
            "citation_count": evaluation[
                "citation_count"
            ],
        }

        evaluation_span.update(
            output=evaluation_output
        )

        finish_stage(
            "cite",
            started,
            **evaluation_output,
        )

    return {
        "question": question,
        "retrieval_mode": retrieval["mode"],
        "dense_candidates": retrieval[
            "dense_results"
        ],
        "bm25_candidates": retrieval[
            "bm25_results"
        ],
        "retrieval_candidates": candidates,
        "rerank": rerank_result["report"],
        "final_evidence": evidence,
        "result": result,
        "evaluation": evaluation,
    }


def answer_question(config, question):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("问题不能为空")

    question = question.strip()
    correlation_id = get_correlation_id()
    langfuse = get_client()

    with langfuse.start_as_current_observation(
        name="rag-request",
        as_type="chain",
        input={
            "question_length": len(question),
        },
        metadata={
            "correlation_id": correlation_id,
            "retrieval_mode": config[
                "retrieval_mode"
            ],
        },
    ) as request_span:
        with propagate_attributes(
            tags=["rag-api"],
            metadata={
                "correlation_id": correlation_id,
            },
        ):
            response = run_answer_pipeline(
                config=config,
                question=question,
            )

            request_span.update(
                output={
                    "behavior": response[
                        "result"
                    ]["behavior"],
                    "citation_count": len(
                        response[
                            "result"
                        ]["citations"]
                    ),
                    "citations_valid": response[
                        "evaluation"
                    ]["citations_valid"],
                },
            )

            return response