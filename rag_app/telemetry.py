import os

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
    OTLPSpanExporter,
)
from opentelemetry.instrumentation.fastapi import (
    FastAPIInstrumentor,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)


_VALID_MODES = {
    "off",
    "console",
    "otlp",
    "both",
}

_tracer = None


def configure_telemetry(app):
    global _tracer

    if _tracer is not None:
        return _tracer

    mode = os.getenv(
        "OTEL_EXPORTER_MODE",
        "console",
    ).strip().lower()

    if mode not in _VALID_MODES:
        allowed = "、".join(
            sorted(_VALID_MODES)
        )
        raise ValueError(
            "OTEL_EXPORTER_MODE必须是："
            f"{allowed}"
        )

    if mode == "off":
        _tracer = trace.get_tracer(
            "rag_app.api"
        )
        return _tracer

    service_name = os.getenv(
        "OTEL_SERVICE_NAME",
        "rag-intern-project",
    ).strip()

    if not service_name:
        raise ValueError(
            "OTEL_SERVICE_NAME不能为空"
        )

    resource = Resource.create(
        {
            "service.name": service_name,
            "service.version": "0.1.0",
            "deployment.environment.name": os.getenv(
                "LANGFUSE_TRACING_ENVIRONMENT",
                "development",
            ),
        }
    )

    provider = TracerProvider(
        resource=resource
    )

    if mode in {"console", "both"}:
        provider.add_span_processor(
            SimpleSpanProcessor(
                ConsoleSpanExporter()
            )
        )

    if mode in {"otlp", "both"}:
        endpoint = os.getenv(
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
            "http://127.0.0.1:4318/v1/traces",
        ).strip()

        if not endpoint:
            raise ValueError(
                "OTLP导出已启用，但Endpoint为空"
            )

        exporter = OTLPSpanExporter(
            endpoint=endpoint,
            timeout=3,
        )

        provider.add_span_processor(
            BatchSpanProcessor(exporter)
        )

    trace.set_tracer_provider(provider)

    FastAPIInstrumentor.instrument_app(
        app,
        tracer_provider=provider,
        excluded_urls="/health",
    )

    _tracer = trace.get_tracer(
        "rag_app.api"
    )

    return _tracer


def current_trace_ids():
    span = trace.get_current_span()
    context = span.get_span_context()

    if not context.is_valid:
        return "-", "-"

    trace_id = f"{context.trace_id:032x}"
    span_id = f"{context.span_id:016x}"

    return trace_id, span_id