import asyncio

import pytest
from conftest import ScriptedProvider, completion
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode

from llm_gateway.app import create_app
from llm_gateway.config import Settings
from llm_gateway.errors import ProviderError
from llm_gateway.schemas import ChatCompletionRequest
from llm_gateway.tracing import build_provider, format_trace_id, otel_trace_id

_EXPORTER = InMemorySpanExporter()


@pytest.fixture(scope="module", autouse=True)
def tracer_provider():
    # The global provider can be set once per process; spans go to memory.
    trace.set_tracer_provider(build_provider(_EXPORTER, batch=False))


@pytest.fixture
def spans():
    _EXPORTER.clear()
    yield _EXPORTER
    _EXPORTER.clear()


def request(**overrides) -> ChatCompletionRequest:
    body = {"model": "fake/m", "temperature": 0, "messages": [{"role": "user", "content": "hi"}]}
    return ChatCompletionRequest.model_validate(body | overrides)


def by_name(exporter: InMemorySpanExporter) -> dict:
    return {s.name: s for s in exporter.get_finished_spans()}


def test_hex_trace_id_is_kept_and_other_ids_are_hashed():
    hex_id = "4bf92f3577b34da6a3ce929d0e0e4736"
    assert format_trace_id(otel_trace_id(hex_id)) == hex_id
    run_id = "20261212T101500-a1b2c3"
    assert otel_trace_id(run_id) == otel_trace_id(run_id)
    assert otel_trace_id(run_id) != otel_trace_id("20261212T101500-ffffff")
    assert otel_trace_id(None) is None
    assert otel_trace_id("   ") is None
    assert otel_trace_id("0" * 32) != 0  # the invalid trace id is never used


def test_one_agent_run_is_one_trace(make_gateway, spans):
    gateway, _ = make_gateway(providers={"fake": ScriptedProvider(completion())})
    run_id = "20261212T101500-a1b2c3"

    async def two_calls():
        await gateway.complete(request(), project="sql-agent", trace_id=run_id)
        await gateway.complete(request(seed=2), project="sql-agent", trace_id=run_id)

    asyncio.run(two_calls())
    roots = [s for s in spans.get_finished_spans() if s.name == "chat fake/m"]
    assert len(roots) == 2
    assert {s.context.trace_id for s in roots} == {otel_trace_id(run_id)}
    assert all(s.kind is SpanKind.SERVER and s.parent is None for s in roots)
    assert roots[0].attributes["gateway.trace_id"] == run_id
    assert roots[0].attributes["gateway.project"] == "sql-agent"


def test_span_carries_the_metrics_row(make_gateway, spans):
    provider = ScriptedProvider(completion(prompt_tokens=10, completion_tokens=20, cached_tokens=4))
    gateway, _ = make_gateway(providers={"fake": provider})
    asyncio.run(gateway.complete(request(), trace_id="run-1"))

    named = by_name(spans)
    root = named["chat fake/m"]
    assert root.attributes["gen_ai.request.model"] == "fake/m"
    assert root.attributes["gen_ai.system"] == "fake"
    assert root.attributes["gen_ai.usage.input_tokens"] == 10
    assert root.attributes["gen_ai.usage.output_tokens"] == 20
    assert root.attributes["gateway.cached_tokens"] == 4
    assert root.attributes["gateway.cache"] == "MISS"
    assert root.attributes["gateway.attempts"] == 1
    assert root.attributes["http.response.status_code"] == 200
    assert root.status.status_code is not StatusCode.ERROR
    # cache lookup, attempt, rate-limit wait and the provider call are children of the root
    for name in ("cache lookup", "attempt 1"):
        assert named[name].parent.span_id == root.context.span_id
    assert named["rate limit wait"].parent.span_id == named["attempt 1"].context.span_id
    assert named["fake m"].kind is SpanKind.CLIENT
    assert named["fake m"].parent.span_id == named["attempt 1"].context.span_id


def test_cache_hit_has_no_provider_call(make_gateway, spans):
    gateway, _ = make_gateway(providers={"fake": ScriptedProvider(completion())})

    async def twice():
        await gateway.complete(request(), trace_id="run-1")
        spans.clear()
        await gateway.complete(request(), trace_id="run-1")

    asyncio.run(twice())
    named = by_name(spans)
    assert named["chat fake/m"].attributes["gateway.cache"] == "HIT"
    assert named["cache lookup"].attributes["gateway.cache_hit"] is True
    assert "attempt 1" not in named


def test_retries_show_as_attempts_and_failures_as_errors(make_gateway, spans):
    provider = ScriptedProvider(
        ProviderError("busy", status_code=503),
        ProviderError("bad request", status_code=400),
    )
    gateway, _ = make_gateway(providers={"fake": provider})
    with pytest.raises(ProviderError):
        asyncio.run(gateway.complete(request(), trace_id="run-1"))

    named = by_name(spans)
    assert named["attempt 1"].status.status_code is StatusCode.ERROR
    assert named["attempt 2"].attributes["http.response.status_code"] == 400
    root = named["chat fake/m"]
    assert root.status.status_code is StatusCode.ERROR
    assert root.attributes["http.response.status_code"] == 400
    assert root.attributes["gateway.attempts"] == 2


def test_traceparent_makes_the_gateway_a_child_of_the_caller(make_gateway, spans):
    gateway, _ = make_gateway(providers={"fake": ScriptedProvider(completion())})
    caller_trace, caller_span = "0af7651916cd43dd8448eb211c80319c", "b7ad6b7169203331"
    asyncio.run(
        gateway.complete(
            request(),
            trace_id="ignored-when-traceparent-is-set",
            traceparent=f"00-{caller_trace}-{caller_span}-01",
        )
    )
    root = by_name(spans)["chat fake/m"]
    assert format_trace_id(root.context.trace_id) == caller_trace
    assert f"{root.parent.span_id:016x}" == caller_span


def post(client: TestClient, headers: dict[str, str]):
    return client.post(
        "/v1/chat/completions",
        json={"model": "fake/m", "temperature": 0, "messages": [{"role": "user", "content": "x"}]},
        headers=headers,
    )


def test_over_http_the_whole_request_lands_in_the_callers_trace(make_gateway, spans):
    gateway, _ = make_gateway(providers={"fake": ScriptedProvider(completion())})
    with TestClient(create_app(Settings(_env_file=None), gateway=gateway)) as client:
        response = post(client, {"X-Project": "evals", "X-Trace-Id": "run-42"})
    assert response.status_code == 200
    finished = spans.get_finished_spans()
    assert {s.context.trace_id for s in finished} == {otel_trace_id("run-42")}
    named = by_name(spans)
    server = named["POST /v1/chat/completions"]  # FastAPI's own span
    assert server.parent is None
    chat = named["chat fake/m"]
    assert chat.kind is SpanKind.INTERNAL
    assert chat.attributes["gateway.project"] == "evals"


def test_over_http_traceparent_still_wins(make_gateway, spans):
    gateway, _ = make_gateway(providers={"fake": ScriptedProvider(completion())})
    caller_trace = "0af7651916cd43dd8448eb211c80319c"
    with TestClient(create_app(Settings(_env_file=None), gateway=gateway)) as client:
        post(
            client,
            {"X-Trace-Id": "run-42", "traceparent": f"00-{caller_trace}-b7ad6b7169203331-01"},
        )
    assert {format_trace_id(s.context.trace_id) for s in spans.get_finished_spans()} == {
        caller_trace
    }
