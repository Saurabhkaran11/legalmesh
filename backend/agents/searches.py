"""
Search agents backed by official public APIs. Each returns the same shape:
{"agent", "status", "documents": [{"title", "citation", "date", "text", "url", "source"}]}

These APIs match every word in a query, so one long query made of several legal
terms usually finds nothing. Each agent runs a few short queries at once and
merges the results.
"""

import asyncio
import html
import re

import httpx

TIMEOUT = httpx.Timeout(20.0)
LIMIT = 6
MAX_QUERIES = 3
TAG = re.compile(r"<[^>]+>")


def _clean(text) -> str:
    return html.unescape(TAG.sub("", str(text or ""))).strip()[:600]


def _queries(classification: dict) -> list:
    """Short search queries, best first. Falls back to key terms, then the summary."""
    candidates = classification.get("search_queries") or classification.get("key_terms") or []
    if not isinstance(candidates, list):
        candidates = []
    queries = []
    for candidate in candidates:
        query = " ".join(str(candidate).split())[:120]
        if query and query.lower() not in (q.lower() for q in queries):
            queries.append(query)
    if not queries:
        summary = " ".join(str(classification.get("summary", "")).split())[:120]
        queries = [summary] if summary else []
    return queries[:MAX_QUERIES]


def _merge(batches: list) -> list:
    """Take results from each query in turn so every query is represented, dropping repeats."""
    documents, seen = [], set()
    for rank in range(max((len(batch) for batch in batches), default=0)):
        for batch in batches:
            if rank >= len(batch):
                continue
            doc = batch[rank]
            key = doc.get("citation") or doc.get("url") or doc.get("title")
            if key in seen:
                continue
            seen.add(key)
            documents.append(doc)
    return documents[:LIMIT]


async def _search(agent: str, classification: dict, fetch) -> dict:
    """Run fetch(client, query) for each query at once. Fails only if every query fails."""
    queries = _queries(classification)
    if not queries:
        return _result(agent, [])
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        outcomes = await asyncio.gather(*(fetch(client, query) for query in queries), return_exceptions=True)
    batches = [outcome for outcome in outcomes if not isinstance(outcome, BaseException)]
    if not batches:
        raise outcomes[0]
    return _result(agent, _merge(batches))


def _result(agent: str, documents: list) -> dict:
    return {"agent": agent, "status": "success" if documents else "no_results", "documents": documents}


async def search_regulations(classification: dict) -> dict:
    """Current federal regulations from the eCFR. No key needed."""

    async def fetch(client, query):
        resp = await client.get(
            "https://www.ecfr.gov/api/search/v1/results",
            # date=current leaves out superseded versions of a section.
            params={"query": query, "per_page": LIMIT, "date": "current"},
            follow_redirects=True,
        )
        resp.raise_for_status()
        documents = []
        for row in resp.json().get("results", [])[:LIMIT]:
            place = row.get("hierarchy") or {}
            heading = row.get("headings") or {}
            title, section = place.get("title"), place.get("section")
            documents.append({
                "title": _clean(heading.get("section") or heading.get("part") or "Federal regulation"),
                "citation": f"{title} CFR § {section}" if title and section else "",
                "date": row.get("starts_on", ""),
                "text": _clean(row.get("full_text_excerpt")),
                "url": f"https://www.ecfr.gov/current/title-{title}/section-{section}" if title and section else "",
                "source": "eCFR",
            })
        return documents

    return await _search("regulations", classification, fetch)


async def search_federal_register(classification: dict) -> dict:
    """Rules, proposed rules and notices from the Federal Register. No key needed."""
    fields = ("title", "abstract", "document_number", "html_url", "publication_date", "type", "agency_names")

    async def fetch(client, query):
        params = [("conditions[term]", query), ("per_page", LIMIT), ("order", "relevance")]
        params += [("fields[]", field) for field in fields]
        resp = await client.get("https://www.federalregister.gov/api/v1/documents.json", params=params, follow_redirects=True)
        resp.raise_for_status()
        return [{
            "title": _clean(row.get("title")),
            "citation": f"FR Doc. {row.get('document_number', '')}",
            "date": row.get("publication_date", ""),
            "text": _clean(row.get("abstract")),
            "url": row.get("html_url", ""),
            "source": "Federal Register",
        } for row in resp.json().get("results", [])[:LIMIT]]

    return await _search("federal_register", classification, fetch)


class _Unauthorized(Exception):
    pass


async def search_case_law(classification: dict, token=None) -> dict:
    """Court opinions from CourtListener, using the visitor's free API token."""
    if not token:
        return {"agent": "case_search", "status": "skipped", "reason": "No CourtListener token added", "documents": []}

    async def fetch(client, query):
        resp = await client.get(
            "https://www.courtlistener.com/api/rest/v4/search/",
            params={"q": query, "type": "o"},
            headers={"Authorization": f"Token {token}"},
            follow_redirects=True,
        )
        if resp.status_code in (401, 403):
            raise _Unauthorized()
        resp.raise_for_status()
        documents = []
        for row in resp.json().get("results", [])[:LIMIT]:
            opinions = row.get("opinions") or [{}]
            citations = row.get("citation") or []
            path = row.get("absolute_url", "")
            documents.append({
                "title": _clean(row.get("caseName")),
                "citation": ", ".join(str(c) for c in citations[:2]),
                "date": row.get("dateFiled", ""),
                "text": _clean(opinions[0].get("snippet")),
                "url": f"https://www.courtlistener.com{path}" if path else "",
                "source": f"CourtListener ({_clean(row.get('court'))})",
            })
        return documents

    try:
        return await _search("case_search", classification, fetch)
    except _Unauthorized:
        return {"agent": "case_search", "status": "auth_error", "documents": []}
