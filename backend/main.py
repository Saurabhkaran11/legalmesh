"""
LegalMesh - multi-agent legal research.

A model classifies the question, 4 search agents run concurrently across
official legal sources, and the model then writes the cited analysis.
Each visitor chooses a model provider and supplies their own API keys. Keys are
used for one request and are never stored or logged.
"""

import json
import re
from pathlib import Path
from typing import Optional

import anthropic
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, ValidationError

from backend.agents.orchestrator import AgentOrchestrator
from backend.llm import PROVIDERS, Keys, ProviderError, RefusedError, make_client

PAGE = Path(__file__).resolve().parent.parent / "frontend_react" / "index.html"
ANTHROPIC_KEY = re.compile(r"^sk-ant-[A-Za-z0-9_-]{20,300}$")
# Other providers use many key formats. Printable characters only, so a key cannot break out of a header.
OTHER_KEY = re.compile(r"^[\x21-\x7e]{8,400}$")
MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}$")

app = FastAPI(title="LegalMesh", description="Multi-agent legal research", version="2.0.0", docs_url=None, redoc_url=None, openapi_url=None)


class ModelChoice(BaseModel):
    """Which provider, key and model to use. anthropic_key is the original name for api_key and still works."""

    provider: str = Field(default="anthropic", max_length=40)
    api_key: str = Field(default="", max_length=400)
    anthropic_key: str = Field(default="", max_length=400)
    model: str = Field(default="", max_length=200)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(<hidden>)"

    __str__ = __repr__


class QueryRequest(ModelChoice):
    query: str = Field(min_length=1, max_length=2000)
    courtlistener_token: Optional[str] = Field(default=None, max_length=400)
    trustfoundry_key: Optional[str] = Field(default=None, max_length=400)



class ApiProblem(Exception):
    def __init__(self, status: int, message: str):
        self.status = status
        self.message = message


def keys_from(request: ModelChoice, need_model: bool = True) -> Keys:
    provider = PROVIDERS.get(request.provider.strip().lower())
    if not provider:
        raise ApiProblem(400, "Choose a model provider from the list.")
    key = (request.api_key or request.anthropic_key).strip()
    if not key:
        raise ApiProblem(400, f"Add your {provider.label} API key.")
    if provider.id == "anthropic" and not ANTHROPIC_KEY.match(key):
        raise ApiProblem(400, "That does not look like an Anthropic API key. Keys start with sk-ant-.")
    if not OTHER_KEY.match(key):
        raise ApiProblem(400, f"That does not look like a valid {provider.label} API key.")
    model = request.model.strip()
    if model and not MODEL_ID.match(model):
        raise ApiProblem(400, "That does not look like a model name.")
    if need_model and not (model or provider.default_model):
        raise ApiProblem(400, f"Choose a model for {provider.label}.")
    return Keys(
        api_key=key,
        courtlistener=(getattr(request, "courtlistener_token", None) or "").strip() or None,
        trustfoundry=(getattr(request, "trustfoundry_key", None) or "").strip() or None,
        provider=provider.id,
        model=model,
    )


def problem_from(error: Exception) -> ApiProblem:
    """Turn a failure into a message that is safe to show. Original errors can quote request details."""
    if isinstance(error, ApiProblem):
        return error
    if isinstance(error, anthropic.AuthenticationError):
        return ApiProblem(401, "Anthropic rejected that key. Check it and try again.")
    if isinstance(error, anthropic.NotFoundError):
        return ApiProblem(404, "Anthropic does not have that model. Choose another one.")
    if isinstance(error, anthropic.PermissionDeniedError):
        return ApiProblem(403, "That key does not have access to this model.")
    if isinstance(error, anthropic.RateLimitError):
        return ApiProblem(429, "Your Anthropic account is over its rate limit. Try again shortly.")
    if isinstance(error, anthropic.APIStatusError) and error.status_code == 402:
        return ApiProblem(402, "Your Anthropic account is out of credit.")
    if isinstance(error, RefusedError):
        return ApiProblem(422, "The model declined to answer this question. Try rewording it.")
    if isinstance(error, ProviderError):
        name = error.provider.label
        if error.status in (401, 403):
            return ApiProblem(error.status, f"{name} rejected that key, or the key cannot use this model.")
        if error.status == 404:
            return ApiProblem(404, f"{name} does not have that model. Choose another one.")
        if error.status == 429:
            return ApiProblem(429, f"Your {name} account is over its rate limit. Try again shortly.")
        if error.status == 402:
            return ApiProblem(402, f"Your {name} account is out of credit.")
        if error.status in (400, 422):
            return ApiProblem(400, f"{name} did not accept the request. Check the key and the model name.")
    return ApiProblem(502, "Could not complete the research. Try again.")


def result_payload(result: dict) -> dict:
    return {
        "query": result["query"],
        "synthesis": result["synthesis"].get("synthesis", ""),
        "sources_consulted": result["synthesis"].get("sources_consulted", 0),
        "agents_used": [a for a in result["synthesis"].get("agents_used", []) if a],
        "total_time_seconds": result["total_time_seconds"],
        "classification": result["classification"],
        "provider": result.get("provider", ""),
        "model": result.get("model", ""),
    }


@app.get("/", include_in_schema=False)
async def page():
    return FileResponse(PAGE, media_type="text/html")


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.get("/api/providers")
async def providers():
    """The model providers a visitor can choose from."""
    return {"providers": [
        {"id": p.id, "label": p.label, "default_model": p.default_model, "key_prefix": p.key_prefix, "key_url": p.key_url}
        for p in PROVIDERS.values()
    ]}


@app.post("/api/models")
async def models(request: ModelChoice):
    """List the models a visitor's key can use. The key is sent in the body, never in the URL."""
    try:
        return {"models": await make_client(keys_from(request, need_model=False)).list_models()}
    except Exception as error:
        problem = problem_from(error)
        if problem.status == 502:
            problem = ApiProblem(502, "Could not load the model list. Type a model name instead.")
        return JSONResponse(status_code=problem.status, content={"error": problem.message})


@app.post("/api/query")
async def query_legal(request: QueryRequest):
    """Submit a legal research query. Search agents run concurrently."""
    try:
        keys = keys_from(request)
        result = await AgentOrchestrator().research(request.query.strip(), keys)
    except Exception as error:
        problem = problem_from(error)
        return JSONResponse(status_code=problem.status, content={"error": problem.message})
    return {**result_payload(result), "agent_statuses": result["agent_statuses"]}


@app.websocket("/ws/query")
async def websocket_query(websocket: WebSocket):
    """Same as POST /api/query, with live agent status updates."""
    await websocket.accept()

    async def send_status(agent_name, status, detail, elapsed):
        await websocket.send_json({"type": "agent_status", "agent": agent_name, "status": status, "detail": detail, "elapsed_ms": int(elapsed * 1000)})

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                request = QueryRequest(**json.loads(raw))
            except (ValueError, TypeError, ValidationError):
                await websocket.send_json({"type": "error", "error": "Enter a question of up to 2,000 characters."})
                continue
            try:
                keys = keys_from(request)
                result = await AgentOrchestrator(on_status_update=send_status).research(request.query.strip(), keys)
                await websocket.send_json({"type": "result", **result_payload(result)})
            except WebSocketDisconnect:
                raise
            except Exception as error:
                await websocket.send_json({"type": "error", "error": problem_from(error).message})
    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000)
