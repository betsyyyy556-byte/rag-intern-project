import logging
import time

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from opentelemetry.trace import Status, StatusCode
from pydantic import BaseModel, Field, field_validator

from rag_app.config import load_config
from rag_app.logging_config import (
    configure_logging,
    correlation_context,
    log_event,
)
from rag_app.service import (
    DependencyServiceError,
    IndexNotReadyError,
    answer_question,
    index_documents,
)
from rag_app.telemetry import (
    configure_telemetry,
    current_trace_ids,
)


load_dotenv()
configure_logging()

logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG Intern Project API",
    version="0.1.0",
    description=(
        "基于Ollama、Chroma、Hybrid Search、"
        "BGE Reranker和DeepSeek的RAG接口"
    ),
)


class AskRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=1000,
        description="需要向知识库提出的问题",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value):
        cleaned = value.strip()

        if not cleaned:
            raise ValueError("question不能为空")

        return cleaned


@app.middleware("http")
async def add_correlation_id(
    request: Request,
    call_next,
):
    incoming_id = request.headers.get(
        "X-Correlation-ID"
    )

    with correlation_context(incoming_id) as request_id:
        with tracer.start_as_current_span(
            "request-correlation"
        ) as request_span:
            request_span.set_attributes(
                {
                    "rag.correlation_id": request_id,
                    "http.request.method": request.method,
                    "url.path": request.url.path,
                }
            )

            request_span.add_event(
                "request.started"
            )

            trace_id, span_id = current_trace_ids()
            start = time.perf_counter()

            log_event(
                logger,
                "request_started",
                method=request.method,
                path=request.url.path,
                otel_trace_id=trace_id,
                otel_span_id=span_id,
            )

            try:
                response = await call_next(
                    request
                )
            except Exception as error:
                duration_ms = (
                    time.perf_counter() - start
                ) * 1000

                request_span.record_exception(
                    error
                )
                request_span.set_status(
                    Status(
                        StatusCode.ERROR,
                        type(error).__name__,
                    )
                )

                log_event(
                    logger,
                    "request_failed",
                    level=logging.ERROR,
                    method=request.method,
                    path=request.url.path,
                    duration_ms=round(
                        duration_ms,
                        2,
                    ),
                    error_type=type(error).__name__,
                    otel_trace_id=trace_id,
                    otel_span_id=span_id,
                )
                raise

            duration_ms = (
                time.perf_counter() - start
            ) * 1000

            response.headers[
                "X-Correlation-ID"
            ] = request_id

            response.headers[
                "X-Trace-ID"
            ] = trace_id

            content_type = response.headers.get(
                "content-type",
                "",
            )

            if (
                content_type.startswith(
                    "application/json"
                )
                and "charset=" not in content_type
            ):
                response.headers[
                    "content-type"
                ] = (
                    "application/json; "
                    "charset=utf-8"
                )

            request_span.set_attribute(
                "http.response.status_code",
                response.status_code,
            )

            request_span.add_event(
                "request.finished",
                {
                    "http.response.status_code":
                        response.status_code,
                    "duration_ms": round(
                        duration_ms,
                        2,
                    ),
                },
            )

            if response.status_code >= 400:
                request_span.set_status(
                    Status(
                        StatusCode.ERROR,
                        f"HTTP {response.status_code}",
                    )
                )
            else:
                request_span.set_status(
                    Status(StatusCode.OK)
                )

            log_event(
                logger,
                "request_finished",
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                duration_ms=round(
                    duration_ms,
                    2,
                ),
                otel_trace_id=trace_id,
                otel_span_id=span_id,
            )

            return response


@app.exception_handler(Exception)
async def handle_unexpected_error(
    _request,
    _error,
):
    return JSONResponse(
        status_code=500,
        content={
            "detail": "服务器内部错误",
            "error_type": "internal_error",
        },
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "rag-api",
    }


@app.post("/index")
def create_index():
    try:
        config = load_config()
        report = index_documents(config)

        return {
            "status": "indexed",
            "index": report,
        }

    except DependencyServiceError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error),
        ) from error

    except (
        ValueError,
        OSError,
    ) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error


@app.post("/ask")
def ask(request: AskRequest):
    try:
        config = load_config()

        return answer_question(
            config=config,
            question=request.question,
        )

    except IndexNotReadyError as error:
        raise HTTPException(
            status_code=409,
            detail=str(error),
        ) from error

    except DependencyServiceError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error),
        ) from error

    except (
        ValueError,
        OSError,
    ) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error


tracer = configure_telemetry(app)


def run():
    import uvicorn

    uvicorn.run(
        "rag_app.api:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )


if __name__ == "__main__":
    run()