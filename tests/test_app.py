"""Runs with Claude and the data sources faked, so it needs no keys and spends nothing."""

import asyncio
import logging

import anthropic
import httpx
import pytest
from fastapi.testclient import TestClient

from backend import llm
from backend.agents import searches
from backend.main import app

REAL_CLIENT = httpx.AsyncClient

KEY = "sk-ant-visitorkey1234567890abcdefghij"
client = TestClient(app)


class Block:
    def __init__(self, type, text=""):
        self.type, self.text = type, text


class Response:
    def __init__(self, content, stop_reason="end_turn"):
        self.content, self.stop_reason = content, stop_reason


CLASSIFIED = '{"domain": "housing", "sub_domains": [], "jurisdiction_state": "CA", "key_terms": ["deposit"], "summary": "Deposit."}'


class FakeClaude:
    """Records how the app calls Claude. Thinking blocks come first, as they do on current models."""

    instances = []

    def __init__(self, api_key=None, **_):
        self.api_key = api_key
        self.calls = []
        FakeClaude.instances.append(self)
        self.beta = self
        self.messages = self

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        text = CLASSIFIED if len(self.calls) == 1 else "## Analysis"
        return Response([Block("thinking"), Block("text", text)])


def error(cls, status):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(status, request=request)
    if cls is anthropic.APIStatusError:
        return anthropic.APIStatusError(f"failed for {KEY}", response=response, body=None)
    return cls(f"failed for {KEY}", response=response, body=None)


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    FakeClaude.instances = []
    monkeypatch.setattr(llm.anthropic, "AsyncAnthropic", FakeClaude)
    seen = []

    def respond(request):
        seen.append(request)
        if "ecfr" in request.url.host:
            return httpx.Response(200, json={"results": [{"hierarchy": {"title": "12", "section": "1.1"}, "headings": {"section": "Deposit rule"}, "full_text_excerpt": "<strong>deposit</strong> text", "starts_on": "2020-01-01"}]})
        if request.url.path.endswith("/chat/completions"):
            chats = [r for r in seen if r.url.path.endswith("/chat/completions")]
            text = CLASSIFIED if len(chats) == 1 else "<think>private reasoning</think>## Analysis"
            return httpx.Response(200, json={"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "zeta/model-b"}, {"id": "alpha/model-a"}]})
        if "federalregister" in request.url.host:
            return httpx.Response(200, json={"results": [{"title": "Notice", "document_number": "2026-1", "abstract": "About deposits", "html_url": "https://example.gov", "publication_date": "2026-01-01"}]})
        return httpx.Response(200, json={"results": [{"caseName": "A v. B", "court": "Court", "dateFiled": "2020-01-01", "citation": ["1 U.S. 1"], "opinions": [{"snippet": "Held"}], "absolute_url": "/opinion/1/"}]})

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(respond), **kw))
    return seen


def query(**extra):
    return {"query": "My landlord kept my deposit", "anthropic_key": KEY, **extra}


def test_page_asks_for_a_key_and_uses_same_origin():
    r = client.get("/")
    assert r.status_code == 200 and "Your Anthropic API key" in r.text
    assert 'type="password"' in r.text and "localhost" not in r.text and "DOMPurify.sanitize" in r.text


def test_health():
    assert client.get("/api/health").json() == {"status": "ok"}


@pytest.mark.parametrize("body", [{"query": "x"}, query(anthropic_key=""), query(anthropic_key="hello"), query(anthropic_key="sk-ant-short")])
def test_missing_or_malformed_key_is_rejected_before_any_call(body):
    r = client.post("/api/query", json=body)
    assert r.status_code == 400 and "Anthropic API key" in r.json()["error"]
    assert FakeClaude.instances == []


def test_never_falls_back_to_a_server_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-ownerkey1234567890abcdefghijk")
    assert client.post("/api/query", json={"query": "x"}).status_code == 400
    assert FakeClaude.instances == []


@pytest.mark.parametrize("q", ["", "x" * 2001])
def test_bad_question_is_rejected(q):
    assert client.post("/api/query", json=query(query=q)).status_code == 422


def test_full_run_reads_text_after_thinking_and_uses_the_visitor_key(fakes):
    r = client.post("/api/query", json=query())
    assert r.status_code == 200
    data = r.json()
    assert data["synthesis"] == "## Analysis" and data["classification"]["domain"] == "housing"
    assert [c.api_key for c in FakeClaude.instances] == [KEY]
    assert len(FakeClaude.instances[0].calls) == 2
    assert data["agent_statuses"]["trustfoundry"]["detail"] == "No TrustFoundry key added"
    assert data["agent_statuses"]["case_search"]["detail"] == "No CourtListener token added"
    assert data["sources_consulted"] == 2
    assert KEY not in r.text


def test_keyless_sources_get_no_credentials_and_courtlistener_gets_only_its_token(fakes):
    client.post("/api/query", json=query())
    assert {req.url.host for req in fakes} == {"www.ecfr.gov", "www.federalregister.gov"}
    assert all("authorization" not in req.headers for req in fakes)
    fakes.clear()
    client.post("/api/query", json=query(courtlistener_token="cltoken123"))
    by_host = {req.url.host: req for req in fakes}
    assert by_host["www.courtlistener.com"].headers["authorization"] == "Token cltoken123"
    assert "authorization" not in by_host["www.ecfr.gov"].headers
    assert KEY not in str(fakes[0].headers)


def test_synthesizer_is_told_not_to_invent_citations_and_sees_documents():
    client.post("/api/query", json=query())
    prompt = FakeClaude.instances[0].calls[1]["messages"][0]["content"]
    assert "Never invent" in prompt and "Deposit rule" in prompt and "12 CFR" in prompt and "FR Doc. 2026-1" in prompt


def test_one_failing_source_does_not_stop_the_answer(monkeypatch):
    async def boom(*_):
        raise RuntimeError(f"failed with {KEY}")

    monkeypatch.setattr("backend.agents.orchestrator.search_regulations", boom)
    r = client.post("/api/query", json=query())
    assert r.status_code == 200 and r.json()["synthesis"] == "## Analysis"
    assert r.json()["agent_statuses"]["regulations"]["status"] == "error"
    assert r.json()["sources_consulted"] == 1
    assert KEY not in r.text


@pytest.mark.parametrize("cls,status,code,text", [
    (anthropic.AuthenticationError, 401, 401, "rejected"),
    (anthropic.PermissionDeniedError, 403, 403, "access"),
    (anthropic.RateLimitError, 429, 429, "rate limit"),
    (anthropic.APIStatusError, 402, 402, "credit"),
    (anthropic.InternalServerError, 500, 502, "Could not"),
])
def test_claude_errors_are_explained_without_exposing_the_key(monkeypatch, caplog, cls, status, code, text):
    async def fail(self, **_):
        raise error(cls, status)

    monkeypatch.setattr(FakeClaude, "create", fail)
    with caplog.at_level(logging.DEBUG):
        r = client.post("/api/query", json=query())
    assert r.status_code == code and text in r.json()["error"]
    assert KEY not in r.text and KEY not in caplog.text


def test_refusal_is_reported(monkeypatch):
    async def refuse(self, **_):
        return Response([], stop_reason="refusal")

    monkeypatch.setattr(FakeClaude, "create", refuse)
    r = client.post("/api/query", json=query())
    assert r.status_code == 422 and "declined" in r.json()["error"]


def test_websocket_streams_status_then_result():
    with client.websocket_connect("/ws/query") as ws:
        ws.send_json(query())
        frames = []
        while True:
            frame = ws.receive_json()
            frames.append(frame)
            if frame["type"] != "agent_status":
                break
    assert frames[-1]["type"] == "result" and frames[-1]["synthesis"] == "## Analysis"
    agents = {f["agent"] for f in frames if f["type"] == "agent_status"}
    assert {"classifier", "regulations", "case_search", "trustfoundry", "federal_register", "synthesizer"} <= agents


def test_websocket_reports_bad_input_and_stays_open():
    with client.websocket_connect("/ws/query") as ws:
        ws.send_text("not json")
        assert ws.receive_json()["type"] == "error"
        ws.send_json({"query": "x"})
        assert "Anthropic API key" in ws.receive_json()["error"]


def test_keys_are_hidden_from_repr():
    assert KEY not in repr(llm.Keys(api_key=KEY))


def test_each_search_query_is_sent_separately_and_repeats_are_dropped(fakes, monkeypatch):
    classified = '{"domain": "housing", "jurisdiction_state": "CA", "key_terms": ["California Civil Code 1950.5"], "search_queries": ["tenant security deposit", "landlord deposit refund", "rental deposit deadline", "ignored fourth"], "summary": "Deposit."}'
    monkeypatch.setattr("tests.test_app.CLASSIFIED", classified)
    r = client.post("/api/query", json=query())
    assert r.status_code == 200
    ecfr = [req.url.params["query"] for req in fakes if "ecfr" in req.url.host]
    register = [req.url.params["conditions[term]"] for req in fakes if "federalregister" in req.url.host]
    wanted = ["landlord deposit refund", "rental deposit deadline", "tenant security deposit"]
    assert sorted(ecfr) == wanted and sorted(register) == wanted
    assert all(req.url.params["date"] == "current" for req in fakes if "ecfr" in req.url.host)
    # Every query returns the same document, so each source contributes it once.
    assert r.json()["sources_consulted"] == 2


def test_a_source_still_answers_when_one_of_its_queries_fails(monkeypatch):
    def respond(request):
        if request.url.params["query"] == "first":
            return httpx.Response(500)
        return httpx.Response(200, json={"results": [{"hierarchy": {"title": "24", "section": "880.608"}, "headings": {"section": "Security deposits"}}]})

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: REAL_CLIENT(transport=httpx.MockTransport(respond), **kw))
    result = asyncio.run(searches.search_regulations({"search_queries": ["first", "second"]}))
    assert result["status"] == "success" and [d["citation"] for d in result["documents"]] == ["24 CFR § 880.608"]


NVIDIA_KEY = "nvapi-visitorkey1234567890"


def nvidia(**extra):
    return {"query": "My landlord kept my deposit", "provider": "nvidia", "api_key": NVIDIA_KEY, "model": "meta/some-model", **extra}


def test_providers_are_listed_for_the_page():
    listed = {p["id"]: p for p in client.get("/api/providers").json()["providers"]}
    assert listed["anthropic"]["default_model"] and listed["nvidia"]["key_prefix"] == "nvapi-"
    assert {"openai", "google", "groq", "openrouter"} <= set(listed)


def test_another_provider_runs_the_whole_pipeline_with_its_own_key(fakes):
    r = client.post("/api/query", json=nvidia())
    assert r.status_code == 200
    data = r.json()
    assert data["synthesis"] == "## Analysis" and data["classification"]["domain"] == "housing"
    assert data["provider"] == "NVIDIA" and data["model"] == "meta/some-model"
    assert FakeClaude.instances == []
    chats = [req for req in fakes if req.url.path.endswith("/chat/completions")]
    assert len(chats) == 2 and {req.url.host for req in chats} == {"integrate.api.nvidia.com"}
    assert all(req.headers["authorization"] == f"Bearer {NVIDIA_KEY}" for req in chats)
    assert all(NVIDIA_KEY not in str(req.url) for req in fakes)
    assert all("authorization" not in req.headers for req in fakes if req not in chats)
    assert NVIDIA_KEY not in r.text


def test_the_old_anthropic_key_field_still_works():
    assert client.post("/api/query", json=query()).status_code == 200
    assert client.post("/api/query", json={"query": "x", "provider": "anthropic", "api_key": KEY}).status_code == 200


@pytest.mark.parametrize("body,text", [
    (nvidia(provider="somewhere-else"), "provider"),
    (nvidia(api_key=""), "NVIDIA API key"),
    (nvidia(api_key="has a space in it"), "NVIDIA API key"),
    (nvidia(model="bad model\nname"), "model name"),
    (nvidia(provider="openai", model=""), "Choose a model for OpenAI"),
])
def test_bad_provider_key_or_model_is_rejected_before_any_call(fakes, body, text):
    r = client.post("/api/query", json=body)
    assert r.status_code == 400 and text in r.json()["error"]
    assert fakes == [] and FakeClaude.instances == []


def test_model_list_uses_the_key_in_a_header_and_sorts_the_names(fakes):
    r = client.post("/api/models", json={"provider": "nvidia", "api_key": NVIDIA_KEY})
    assert r.status_code == 200 and r.json() == {"models": ["alpha/model-a", "zeta/model-b"]}
    assert str(fakes[0].url) == "https://integrate.api.nvidia.com/v1/models"
    assert fakes[0].headers["authorization"] == f"Bearer {NVIDIA_KEY}"


def other_provider_replies(monkeypatch, respond):
    seen = []

    def record(request):
        seen.append(request)
        return respond(request, seen)

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: REAL_CLIENT(transport=httpx.MockTransport(record), **kw))
    return seen


@pytest.mark.parametrize("status,code,text", [
    (401, 401, "rejected that key"),
    (403, 403, "rejected that key"),
    (404, 404, "does not have that model"),
    (429, 429, "rate limit"),
    (402, 402, "credit"),
    (500, 502, "Could not"),
])
def test_other_provider_errors_are_explained_without_exposing_the_key(monkeypatch, caplog, status, code, text):
    other_provider_replies(monkeypatch, lambda request, seen: httpx.Response(status, json={"error": f"failed for {NVIDIA_KEY}"}))
    with caplog.at_level(logging.DEBUG):
        r = client.post("/api/query", json=nvidia())
    assert r.status_code == code and text in r.json()["error"]
    assert NVIDIA_KEY not in r.text and NVIDIA_KEY not in caplog.text


def test_a_rejected_token_limit_is_retried_without_one(monkeypatch):
    def respond(request, seen):
        if "max_tokens" in request.read().decode():
            return httpx.Response(400, json={"error": "max_tokens too large"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "plain answer"}}]})

    seen = other_provider_replies(monkeypatch, respond)
    answer = asyncio.run(llm.Client(llm.PROVIDERS["nvidia"], NVIDIA_KEY, "meta/some-model").ask("hi", "low", 16000))
    assert answer == "plain answer" and len(seen) == 2


def test_openai_gets_its_own_token_limit_name(monkeypatch):
    seen = other_provider_replies(monkeypatch, lambda request, seen: httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}))
    asyncio.run(llm.Client(llm.PROVIDERS["openai"], "sk-visitorkey123456", "some-model").ask("hi", "low", 4000))
    body = seen[0].read().decode()
    assert '"max_completion_tokens":4000' in body.replace(" ", "") and '"max_tokens"' not in body


def test_an_older_claude_model_is_asked_again_without_the_newer_settings(monkeypatch):
    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if "fallbacks" in kwargs:
            raise error(anthropic.BadRequestError, 400)
        return Response([Block("text", "older model answer")])

    monkeypatch.setattr(FakeClaude, "create", create)
    answer = asyncio.run(llm.Client(llm.PROVIDERS["anthropic"], KEY, "claude-older-model").ask("hi", "low", 16000))
    assert answer == "older model answer"
    calls = FakeClaude.instances[0].calls
    assert len(calls) == 2 and "output_config" not in calls[1] and calls[1]["model"] == "claude-older-model"
