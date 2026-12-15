# LegalMesh

Ask a legal question in plain English and get a cited research summary. Built at the LLM × Law Hackathon at Stanford (April 2026) for the Harvey track, Justice for the Underserved.

This is a legal research tool, not legal advice. Always consult a licensed attorney.

## How it works

1. A model agent classifies the question by legal domain, jurisdiction and key terms. Claude is the default, and visitors can use another provider's model.
2. Four search agents run concurrently. Each sends a few short queries, because these search engines match every word in a query, then merges the results. If one source fails, the others continue.
3. A final agent, on the same model, writes the analysis. It cites only retrieved documents and labels anything from general knowledge.

Progress streams to the page over a WebSocket.

| Source | Covers | Key |
|---|---|---|
| [eCFR](https://www.ecfr.gov/) | Current federal regulations | None |
| [Federal Register](https://www.federalregister.gov/) | Federal rules, proposed rules and notices | None |
| [CourtListener](https://www.courtlistener.com/) | Court opinions | Free token, optional |
| TrustFoundry | Legal documents | Optional |

These sources are strongest on federal law. They usually do not include state statutes, and the app says so instead of inventing citations.

**Hackathon version:** the version built at Stanford ran 5 search agents across 7 legal data sources, using Hugging Face datasets and TrustFoundry. Those datasets have since been restructured or closed to search, so this version runs 4 search agents on official APIs. The original is in this repo's Git history, at commit `b473787`.

## API keys and models

Each visitor picks a model provider, pastes their own key and chooses a model. Keys are used for one request and are never stored or logged. A key is only ever sent to the provider it belongs to.

| Provider | Notes |
|---|---|
| Anthropic | Default. Uses `claude-opus-5-5` unless another model is chosen. |
| NVIDIA | Keys start with `nvapi-`. |
| OpenAI, Google Gemini, Groq, OpenRouter, Mistral, Together AI, DeepSeek, xAI, Fireworks AI, Cerebras | Reached through each provider's OpenAI-compatible API. |

Pasting a key with a known prefix (`sk-ant-`, `nvapi-`, `gsk_`, `sk-or-`, `xai-` and others) selects its provider. "Load models" lists the models that key can use, and any model name can also be typed in.

The provider list is fixed in `backend/llm.py`. There is no custom URL field, because that would let anyone make the server send requests to any address.

Set the `ANTHROPIC_MODEL` environment variable to change the default Anthropic model. Anthropic requests use server-side fallback if a model declines.

## Tech stack

Python, FastAPI, asyncio, WebSockets, Anthropic Python SDK, httpx, HTML and JavaScript, pytest

## Run it

```bash
pip install -r requirements-dev.txt
python -m backend.main        # then open http://127.0.0.1:8000
python -m pytest              # needs no API keys
```

## Live demo

https://legalmesh.vercel.app

## Deploy to Vercel

```bash
vercel deploy --prod
```

`vercel.json` points Vercel at `backend.main:app`. Dependencies come from `requirements.txt`, and no environment variables are needed. Do not add a `pyproject.toml` without a dependency list: Vercel would read it instead of `requirements.txt` and install nothing.

## Deploy to Render

Create a new Blueprint on Render and select this repository. It uses `render.yaml` and needs no environment variables.

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | The web page |
| `GET` | `/api/health` | Health check |
| `GET` | `/api/providers` | The model providers a visitor can choose |
| `POST` | `/api/models` | List the models a key can use, with `provider` and `api_key` |
| `POST` | `/api/query` | Run a query with `query`, `provider`, `api_key` and `model` |
| `WS` | `/ws/query` | The same query with live agent updates |
