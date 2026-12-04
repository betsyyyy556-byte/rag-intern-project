import json
import logging
import re
import sys
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone


_CORRELATION_ID = ContextVar(
    "correlation_id",
    default="-",
)

_SAFE_ID_PATTERN = re.compile(
    r"^[A-Za-z0-9._-]{1,64}$"
)

_SENSITIVE_FIELDS = {
    "api_key",
    "authorization",
    "token",
    "password",
    "secret",
    "question",
    "text",
    "evidence",
    "prompt",
}


def sanitize_value(key, value):
    normalized_key = str(key).lower()

    if normalized_key in _SENSITIVE_FIELDS:
        return "[REDACTED]"

    if isinstance(value, dict):
        return {
            item_key: sanitize_value(
                item_key,
                item_value,
            )
            for item_key, item_value in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            sanitize_value(key, item)
            for item in value
        ]

    if isinstance(value, str) and len(value) > 500:
        return value[:500] + "..."

    return value


def sanitize_fields(fields):
    return {
        key: sanitize_value(key, value)
        for key, value in fields.items()
    }


def make_correlation_id(value=None):
    if (
        isinstance(value, str)
        and _SAFE_ID_PATTERN.fullmatch(value)
    ):
        return value

    return uuid.uuid4().hex


def get_correlation_id():
    return _CORRELATION_ID.get()


@contextmanager
def correlation_context(value=None):
    correlation_id = make_correlation_id(value)
    token = _CORRELATION_ID.set(correlation_id)

    try:
        yield correlation_id
    finally:
        _CORRELATION_ID.reset(token)


class JsonFormatter(logging.Formatter):
    def format(self, record):
        payload = {
            "timestamp": datetime.fromtimestamp(
                record.created,
                timezone.utc,
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": getattr(
                record,
                "event_name",
                record.getMessage(),
            ),
            "correlation_id": get_correlation_id(),
        }

        fields = getattr(
            record,
            "event_fields",
            {},
        )

        payload.update(
            sanitize_fields(fields)
        )

        return json.dumps(
            payload,
            ensure_ascii=False,
        )


def configure_logging():
    app_logger = logging.getLogger("rag_app")

    if getattr(
        app_logger,
        "_structured_configured",
        False,
    ):
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())

    app_logger.handlers.clear()
    app_logger.addHandler(handler)
    app_logger.setLevel(logging.INFO)
    app_logger.propagate = False
    app_logger._structured_configured = True


def log_event(
    logger,
    event,
    level=logging.INFO,
    **fields,
):
    logger.log(
        level,
        event,
        extra={
            "event_name": event,
            "event_fields": fields,
        },
    )