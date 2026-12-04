import io
import json
import logging
from concurrent.futures import ThreadPoolExecutor

from rag_app.logging_config import (
    JsonFormatter,
    correlation_context,
    log_event,
)


def make_test_logger(stream):
    logger = logging.getLogger(
        "logging_test"
    )

    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.INFO)

    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)

    return logger


def read_json_lines(stream):
    return [
        json.loads(line)
        for line in stream.getvalue().splitlines()
        if line.strip()
    ]


def test_log_contains_correlation_id():
    stream = io.StringIO()
    logger = make_test_logger(stream)

    with correlation_context("request-001"):
        log_event(
            logger,
            "retrieve_finished",
            candidate_count=3,
        )

    records = read_json_lines(stream)

    assert len(records) == 1
    assert (
        records[0]["correlation_id"]
        == "request-001"
    )
    assert (
        records[0]["event"]
        == "retrieve_finished"
    )
    assert records[0]["candidate_count"] == 3


def test_sensitive_fields_are_redacted():
    stream = io.StringIO()
    logger = make_test_logger(stream)

    with correlation_context("request-002"):
        log_event(
            logger,
            "safe_log",
            api_key="secret-key",
            question="不能写入日志的问题",
            question_length=10,
        )

    text = stream.getvalue()
    record = read_json_lines(stream)[0]

    assert "secret-key" not in text
    assert "不能写入日志的问题" not in text
    assert record["api_key"] == "[REDACTED]"
    assert record["question"] == "[REDACTED]"
    assert record["question_length"] == 10


def test_concurrent_requests_keep_separate_ids():
    stream = io.StringIO()
    logger = make_test_logger(stream)

    def worker(request_id):
        with correlation_context(request_id):
            log_event(
                logger,
                "worker_finished",
                worker_id=request_id,
            )

    request_ids = [
        "request-a",
        "request-b",
    ]

    with ThreadPoolExecutor(
        max_workers=2
    ) as executor:
        list(
            executor.map(
                worker,
                request_ids,
            )
        )

    records = read_json_lines(stream)

    observed = {
        record["worker_id"]:
        record["correlation_id"]
        for record in records
    }

    assert observed == {
        "request-a": "request-a",
        "request-b": "request-b",
    }