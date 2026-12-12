"""OpenTelemetry spans for every request, grouped by the caller's X-Trace-Id.

An agent run sends the same X-Trace-Id on every model call (sql-agent sends its run id).
The gateway turns that header into one OpenTelemetry trace id, so all of a run's model
calls land in one trace in Jaeger, Tempo or any OTLP backend:

- 32 hex characters (an OpenTelemetry trace id already) are used as they are.
- Anything else is hashed (sha256, first 128 bits), so the same run id always maps to
  the same trace. `gateway trace-id <X-Trace-Id>` prints the id to search for.
- A W3C `traceparent` header wins over X-Trace-Id: a caller that already traces itself
  gets the gateway's spans as children of its own.

Tracing is off unless OTEL_EXPORTER is set (`console` or `otlp`). Off, every span call is
OpenTelemetry's no-op, so the request path costs nothing extra.
"""

import hashlib
import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from opentelemetry import propagate, trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.sdk.trace.id_generator import RandomIdGenerator
from opentelemetry.trace import Span, SpanKind, Status, StatusCode

from llm_gateway import __version__
from llm_gateway.config import Settings

log = logging.getLogger(__name__)

tracer = trace.get_tracer("llm_gateway", __version__)

_HEX_TRACE_ID = re.compile(r"^[0-9a-f]{32}$")
# The trace id the next root span should get; set per request from X-Trace-Id.
_requested_trace_id: ContextVar[int | None] = ContextVar("requested_trace_id", default=None)


def otel_trace_id(header: str | None) -> int | None:
    """The OpenTelemetry trace id for an X-Trace-Id value, or None for no header."""
    if not header or not header.strip():
        return None
    value = header.strip().lower()
    if _HEX_TRACE_ID.match(value) and int(value, 16) != 0:
        return int(value, 16)
    trace_id = int(hashlib.sha256(header.strip().encode("utf-8")).hexdigest()[:32], 16)
    return trace_id or 1  # all-zero is the invalid trace id


def format_trace_id(trace_id: int) -> str:
    return f"{trace_id:032x}"


class HeaderTraceIdGenerator(RandomIdGenerator):
    """Root spans take the trace id the request asked for; everything else is random."""

    def generate_trace_id(self) -> int:
        return _requested_trace_id.get() or super().generate_trace_id()


def build_provider(exporter: SpanExporter, *, batch: bool = True) -> TracerProvider:
    provider = TracerProvider(
        resource=Resource.create({"service.name": "llm-gateway", "service.version": __version__}),
        id_generator=HeaderTraceIdGenerator(),
    )
    processor = BatchSpanProcessor(exporter) if batch else SimpleSpanProcessor(exporter)
    provider.add_span_processor(processor)
    return provider


def _exporter(settings: Settings) -> SpanExporter | None:
    kind = settings.otel_exporter.lower()
    if kind in ("", "none"):
        return None
    if kind == "console":
        return ConsoleSpanExporter()
    if kind == "otlp":
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        except ImportError as exc:
            raise RuntimeError(
                "OTEL_EXPORTER=otlp needs the otlp extra: uv sync --extra otlp"
            ) from exc
        # OTEL_EXPORTER_OTLP_ENDPOINT and friends are read by the exporter itself.
        return OTLPSpanExporter()
    raise ValueError(f"OTEL_EXPORTER must be none, console or otlp, got {settings.otel_exporter!r}")


def setup_tracing(settings: Settings) -> TracerProvider | None:
    """Install a tracer provider for this process if OTEL_EXPORTER asks for one."""
    exporter = _exporter(settings)
    if exporter is None:
        return None
    provider = build_provider(exporter)
    trace.set_tracer_provider(provider)
    log.info("tracing on", extra={"exporter": settings.otel_exporter})
    return provider


@contextmanager
def trace_id_from(header: str | None, *, traceparent: str | None = None) -> Iterator[None]:
    """Root spans started inside take the trace id that X-Trace-Id maps to.

    Nothing changes when a traceparent is given: the caller's trace wins.
    """
    token = _requested_trace_id.set(None if traceparent else otel_trace_id(header))
    try:
        yield
    finally:
        _requested_trace_id.reset(token)


@contextmanager
def request_span(
    name: str,
    *,
    trace_id_header: str | None,
    traceparent: str | None = None,
    attributes: dict[str, Any] | None = None,
) -> Iterator[Span]:
    """The span of one gateway request.

    Under FastAPI's own HTTP server span it is a child of that span (FastAPI has already
    read traceparent). Called directly, as the benchmark and tests do, it is the root.
    """
    under_server_span = trace.get_current_span().get_span_context().is_valid
    parent = None
    if not under_server_span and traceparent:
        parent = propagate.extract({"traceparent": traceparent})
        if not trace.get_current_span(parent).get_span_context().is_valid:
            parent, traceparent = None, None  # malformed: fall back to X-Trace-Id
    with (
        trace_id_from(trace_id_header, traceparent=traceparent),
        tracer.start_as_current_span(
            name,
            context=parent,
            kind=SpanKind.INTERNAL if under_server_span else SpanKind.SERVER,
            attributes={k: v for k, v in (attributes or {}).items() if v is not None},
            record_exception=False,
            set_status_on_exception=False,
        ) as span,
    ):
        yield span


def set_attributes(span: Span, attributes: dict[str, Any]) -> None:
    span.set_attributes({k: v for k, v in attributes.items() if v is not None})


def mark_error(span: Span, status_code: int, message: str) -> None:
    span.set_attribute("http.response.status_code", status_code)
    span.set_attribute("error.type", str(status_code))
    span.set_status(Status(StatusCode.ERROR, message[:300]))
