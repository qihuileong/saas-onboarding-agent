import base64
from langchain_core.tools import tool
import provider
import math
from langgraph.prebuilt import create_react_agent   
from scraper import fetch_text
import requests
from langgraph.checkpoint.memory import MemorySaver
import getpass
from langgraph.types import interrupt, Command
from langgraph.errors import GraphRecursionError
import re
import os
import json
import yaml
import textwrap
import time
from dataclasses import dataclass, field
from typing import Any, Callable
from pydantic import BaseModel, Field
from collections import Counter
from endpoint_index import embed_in_batches
from scraper import crawl
from urllib.parse import quote, unquote, urlencode, urlparse, urljoin, urlunparse
from langchain_core.messages import SystemMessage, trim_messages
from redaction import mask_placeholders, protect, redact_chat_text, redact_log_text, scrub

API_VERSION = 12

SECRETS: dict[str, str] = {}   # host -> token ("host#2" for a second one). Never enters `messages`, so the model never sees it.
DOC_CORPUS: list[str] = []           # all doc text fetched so far (grounding evidence)
# (METHOD, path) -> {"request": schema|None, "response": schema|None}. Populated from the OpenAPI
# spec at parse time so we can synthesize grounded example payloads on demand. Kept OUT of the model's
# context and the handoff — schemas run 40-80 KB each and would blow num_ctx instantly.
ENDPOINT_SCHEMAS: dict[tuple[str, str], dict] = {}
# The whole parsed spec document, kept so $ref pointers stay resolvable AFTER parsing. The stored
# schemas above are the spec's own (unmodified) sub-objects, so a nested "#/components/schemas/Foo"
# is only meaningful while its root is around. Replaced wholesale on each parse_openapi().
_SPEC_ROOT: dict = {}
# name -> {"type", "scheme", "in", "param", "token_url", "authorization_url"} from securitySchemes.
# The TYPE alone is not enough to make a call: a spec that says `apiKey, in: header, name: api_key`
# needs `api_key: <token>`, NOT `Authorization: Bearer <token>`. Sending the wrong one is a
# guaranteed 401 that looks like a bad credential rather than a bad request.
AUTH_SCHEMES: dict[str, dict] = {}
# How the current spec was obtained: "openapi" (deterministic parse of a spec document) or "scraped"
# (an LLM reading prose). It changes what a zero in the coverage report MEANS - the scrape path never
# populates params/schemas/scopes at all, so reporting "0/12 parameters" there as a possible parser
# gap points at the wrong thing entirely. See spec_coverage().
SPEC_PROVENANCE: str = ""
SKIP_SEGMENTS = {"v1", "v2", "v3", "api", "rest"}   # version/prefix noise, not "real" path words

class Endpoint(BaseModel):
    method: str = Field(description="HTTP method, e.g. GET or POST")
    path: str = Field(description="Path or full URL of the endpoint")
    description: str = Field(description="What this endpoint does")

class ApiSpec(BaseModel):
    base_url: str = Field(description="Base URL of the API")
    auth_method: str = Field(description="Auth scheme, e.g. 'Bearer token in Authorization header'")
    endpoints: list[Endpoint] = Field(description="Documented endpoints found in the docs")

def _looks_like_id(segment: str) -> bool:
    # UUIDs, hex blobs, or numeric ids won't appear verbatim in docs — don't ground on them
    return bool(re.fullmatch(r"[0-9a-fA-F-]{8,}", segment)) or segment.isdigit()

def _truncate(text: str, limit: int, what: str = "output") -> str:
    """Cap text at `limit` chars. If it was cut, append a LABELED marker — so the model can
    tell a truncated result from a genuinely short one, and knows not to retry to get the rest
    (which would just loop, since the tool always truncates the same way)."""
    if len(text) <= limit:
        return text
    return (f"{text[:limit]}\n...[truncated: showing {limit} of {len(text)} chars of {what}. "
            f"This IS the full result the tool returns — do NOT retry the same call to get more; "
            f"if you need different data, ask the user to narrow the request.]")

@tool
def fetch_url(url: str) -> str:
    """Fetch a documentation page. Returns readable text PLUS links found on the page."""
    try:
        text, links = fetch_text(url)
    except requests.RequestException as e:        # 401, timeout, DNS, etc.
        return f"Could not fetch {url}: {e}"
    DOC_CORPUS.append(text)
    link_block = "\n".join(links[:40])
    return f"{_truncate(text, 4000, 'page text')}\n\n--- LINKS ON THIS PAGE ---\n{link_block}"

MAX_CREDENTIALS = 4        # some APIs need several at once, such as an API key and an app key


def token_placeholder(position: int = 1) -> str:
    return "{{TOKEN}}" if position == 1 else f"{{{{TOKEN{position}}}}}"


def secret_slot(host: str, position: int = 1) -> str:
    return host if position == 1 else f"{host}#{position}"


def _placeholder_forms(position: int) -> tuple[str, str, str]:
    """As written, and as `urlencode` writes it into a query string."""
    plain = token_placeholder(position)
    encoded = quote(plain, safe="")
    return plain, encoded, encoded.replace("%7B", "%7b").replace("%7D", "%7d")


def _ungrounded_reason(url: str) -> str:
    """Grounding guard: why this URL may not be called, or "" when its path appeared in the docs."""
    corpus = " ".join(DOC_CORPUS).lower()
    segments = [
        s for s in urlparse(url).path.split("/")
        if s and not _looks_like_id(s) and s.lower() not in SKIP_SEGMENTS
    ]
    ungrounded = [s for s in segments if s.lower() not in corpus]
    if not ungrounded:
        return ""
    return (f"Refusing to call {url}: path segment(s) {ungrounded} were not found in any "
            f"documentation fetched so far. Read the relevant reference page first.")


def _missing_credential_reason(url: str, headers: dict | None) -> str:
    host = urlparse(url).netloc
    text = " ".join([url, *(str(v) for v in (headers or {}).values())])
    if not any(form in text and not SECRETS.get(secret_slot(host, n))
               for n in range(1, MAX_CREDENTIALS + 1) for form in _placeholder_forms(n)):
        return ""
    return (f"No credential stored for {host}. "
            f"Call authorize('{host}') to obtain one, then retry this request.")


def looks_like_html(body: str, content_type: str = "") -> bool:
    """True for a web page (a login or error page) where API data was expected."""
    if "text/html" in (content_type or "").lower():
        return True
    start = re.sub(r"^(?:\s|\ufeff|<!--.*?-->|<\?xml[^>]*>)+", "", body or "", flags=re.S)[:200].lower()
    return start.startswith(("<!doctype html", "<html", "<head", "<body"))


HTML_NOTICE = "This endpoint returned a web page, not API data."


def _do_http_call(url: str, method: str = "GET", headers: dict | None = None,
                  body: Any = None, check_grounding: bool = True,
                  response_limit: int | None = 500, content: dict | None = None) -> str:
    """Shared real-HTTP execution: grounding guard + token substitution + request. Used by the
    make_api_call tool AND the deterministic grounded-call flow (run_grounded_call). Secrets are
    substituted HERE, at HTTP time, so the real token never lives in headers the caller handled.
    `check_grounding` is skipped by run_grounded_call, whose path comes straight from the parsed
    spec (inherently grounded) and whose only variable segments are USER-supplied param values.
    CLI callers keep the small default body limit; the browser UI passes ``None`` because its
    response is rendered locally and never enters the model prompt.
    `content` carries a non-JSON body as `requests` arguments (see `encode_body`)."""
    if check_grounding:
        refusal = _ungrounded_reason(url)
        if refusal:
            return refusal

    # Guard: if a secret is referenced but we don't have one yet, force authorization first.
    headers = dict(headers or {})
    missing = _missing_credential_reason(url, headers)
    if missing:
        return missing
    host, tokens = urlparse(url).netloc, []
    for position in range(1, MAX_CREDENTIALS + 1):
        token = SECRETS.get(secret_slot(host, position))
        if not token:
            continue
        tokens.append(token)
        plain, *_ = forms = _placeholder_forms(position)
        for name, value in headers.items():
            value = str(value)
            # HTTP Basic sends Base64. That never contains ":", so a value with one is `user:password`.
            if value == f"Basic {plain}" and ":" in token:
                value = "Basic " + base64.b64encode(token.encode("utf-8")).decode("ascii")
            headers[name] = value.replace(plain, token)
        # A credential can be placed in the QUERY STRING, not just a header. urlencode()
        # percent-encodes the placeholder on the way in, so match both forms - otherwise the literal
        # text "{{TOKEN}}" is sent as the API key and the call fails as an auth error.
        for ph in forms:
            url = url.replace(ph, quote(token, safe=""))

    payload = content if content is not None else {"json": body}
    try:
        response = requests.request(method, url, headers=headers,
                                    timeout=15 if content is None else 120, **payload)
    except requests.RequestException as e:
        # `requests` puts the full URL in its messages, and a query-placed key is part of the URL.
        detail = str(e)
        for token in tokens:
            detail = detail.replace(quote(token, safe=""), "<redacted>").replace(token, "<redacted>")
        return f"Request failed: {detail}"
    response_body = (
        response.text
        if response_limit is None
        else _truncate(response.text, response_limit, "response body")
    )
    return f"Status: {response.status_code}\nBody: {response_body}"


def _result_for_model(result: str) -> str:
    """What the model may see of a real response. Success data stays with the user, as it does in the
    browser app; a failure is returned (redacted and shortened) so the model can explain it."""
    if re.match(r"Status: 2\d\d", result):
        return (f"{result.splitlines()[0]}\nThe call succeeded. The response was shown to the user "
                f"and is private, so you cannot see its contents. Say it succeeded; do not guess "
                f"what it contained.")
    return _truncate(redact_log_text(result), 500, "response body")


@tool
def make_api_call(url: str, method: str = "GET", headers: dict | None = None,
                  body: dict | None = None) -> str:
    """Request a real HTTP call. The user sees a preview and must confirm before it is sent. Pass a
    JSON `body` for write calls. Use the literal placeholder {{TOKEN}} wherever a secret belongs
    (e.g. Authorization: 'Bearer {{TOKEN}}')."""
    method = method.upper()
    refusal = _ungrounded_reason(url) or _missing_credential_reason(url, headers)
    if refusal:
        return refusal
    preview = [f"{method} {mask_placeholders(url)}"]
    if headers:
        preview.append("headers: " + mask_placeholders(json.dumps(headers, indent=2)))
    if body is not None:
        preview.append("body: " + json.dumps(body, indent=2))
    # The pause happens before anything is sent. LangGraph re-runs this function from the top when
    # the user answers, so nothing above this line may have a side effect.
    if interrupt({"kind": "confirm", "preview": "\n".join(preview)}) is not True:
        return "The user declined, so nothing was sent. Do NOT retry unless they ask."
    result = _do_http_call(url, method, headers, body, response_limit=None)
    print_result(result)
    return _result_for_model(result)


def print_result(result: str) -> None:
    """Show a response in the terminal, where only the user reads it."""
    if looks_like_html(result.split("\nBody:", 1)[-1].lstrip()):
        print(f"  [!] {HTML_NOTICE} Its source:")
    print(_truncate(result, 4000, "response"))


@tool
def authorize(host: str) -> str:
    """Request a credential for an API host. You will NEVER see the token value."""
    token = interrupt({"kind": "token", "host": host})
    if token == "__CANCEL__":
        return (f"Authorization cancelled for {host}. Do NOT retry the call. "
                f"Report that a valid token is required.")
    SECRETS[host] = token
    return (f"Credential stored for {host}. "
            "Retry the request with the Authorization header set to 'Bearer {{TOKEN}}'.")


SYSTEM = """You are an API onboarding assistant.
- When given a documentation URL, EXPLORE it: read the page, follow links to the API Reference
  (e.g. /reference/...) to find concrete, documented endpoints. Check /llms.txt if it exists.
- Only make real API calls (make_api_call) or call `authorize` when the user EXPLICITLY asks you
  to test or call an endpoint. If they only ask you to read, summarize, or understand the docs,
  DO NOT call make_api_call or authorize — just read and report. A token is only needed for real calls.
- Before testing an endpoint, OPEN its API Reference page and identify the exact HTTP method,
  the full path, and ALL required headers (including any version header, e.g. Notion-Version).
- For a first test, PREFER an endpoint that needs no path parameters or IDs (e.g. a 'list' endpoint).
- State the method, path, and required headers you found (and the page URL) BEFORE you call.
- For secrets use the literal placeholder {{TOKEN}} (e.g. Authorization: "Bearer {{TOKEN}}").
- If a call returns 401/403, call `authorize` with the host, then retry.
- Do NOT invent endpoints, paths, or headers. If you can't find it documented, keep reading.
- NEVER fabricate, simulate, or write example API responses, tokens, or tool results.
- The user confirms every make_api_call before it is sent. If they decline, stop.
- When a call succeeds you see only its status; the user sees the response. Never describe or guess
  the contents of a successful response.
- The ONLY valid source of a result is an actual tool call's returned Tool Message.
- To authorize or call an API you MUST emit a real tool call (authorize / make_api_call).
  Writing the call as text does NOT execute it. If you have not received a real Tool Message,
  you have no result — do not claim success, and do not invent a response body.
  - If a call returns 401 AFTER you authorized, the token is invalid. Report that clearly and STOP.
  Do NOT call authorize again unless the user explicitly asks you to retry.
  - "Test", "call", or "hit" an endpoint means use make_api_call (a real HTTP request).
  Use fetch_url ONLY for reading documentation pages, never to test an API endpoint."""

# Backend is chosen by `provider`: DeepSeek when configured, local Ollama otherwise.
# `num_ctx` is Ollama-only and ignored by DeepSeek (1M context).
llm = provider.chat_model(temperature=0, num_ctx=8192)
extractor = llm.with_structured_output(ApiSpec)

# --- RAG index for endpoint discovery ------------------------------------------------------------
# Discovery questions ("which endpoint lets me create a meeting") are answered by RETRIEVAL: embed
# every endpoint once at onboard time, then embed the query and hand only the top-k nearest to the
# LLM. The model never sees the whole list — Python does the search, the model just phrases the
# grounded answer. In-memory cosine, no vector DB.
#
# This began as a workaround for 8192 tokens of context, and DeepSeek's 1M would now fit the whole
# 61-endpoint Calendly spec (~28k tokens at full detail) in a single prompt. It stays anyway, because
# retrieval is what makes prompt cost a function of k rather than of SPEC SIZE: a 1000-endpoint API
# costs the same per turn as a 60-endpoint one. Sending everything would scale input tokens — and
# needle-in-a-haystack risk — linearly with the API. Retrieval is the part that scales.
embedder = provider.embeddings()   # always local: DeepSeek has no embedding endpoint
ENDPOINT_INDEX: list[Endpoint] = []          # endpoints in the current spec, parallel to ENDPOINT_VECS
ENDPOINT_VECS: list[list[float]] = []        # their embedding vectors
_INDEX_TIMED_OUT: ApiSpec | None = None       # don't wait the full limit again on every question
_INDEXED_FOR: ApiSpec | None = None          # which spec the current index was built for (lazy build)

def _endpoint_text(e: Endpoint) -> str:
    """What search reads. The start of the notes carries the API's own vocabulary: Calendly's title says
    "Create Event Invitee" and only the note says it makes a booking. This replaced a synonym list."""
    notes = (ENDPOINT_SCHEMAS.get((e.method.upper(), e.path)) or {}).get("notes") or ""
    return f"{e.method} {e.path} {e.description} {notes[:200]}".strip()

def build_endpoint_index(spec: ApiSpec) -> None:
    """Embed every endpoint once so discovery can retrieve instead of dumping
    the whole spec into context. Rebuilt on each onboard. Raises if the embed model is unavailable;
    the REPL catches that and falls back to keyword search."""
    global ENDPOINT_INDEX, ENDPOINT_VECS, _INDEX_TIMED_OUT
    ENDPOINT_INDEX, ENDPOINT_VECS = [], []
    if not spec.endpoints:
        return
    try:
        ENDPOINT_VECS = embed_in_batches([_endpoint_text(e) for e in spec.endpoints],
                                         embedder.embed_documents, provider.OLLAMA_SEARCH_SECONDS)
    except Exception as exc:
        if not provider.is_timeout(exc):
            raise
        _INDEX_TIMED_OUT = spec
        raise provider.search_timeout() from exc
    ENDPOINT_INDEX = list(spec.endpoints)

def endpoint_index_ready(spec: ApiSpec) -> bool:
    """True if the RAG index is already built for this exact spec (so we can skip the ~47s rebuild)."""
    return _INDEXED_FOR is spec and bool(ENDPOINT_VECS)

def ensure_endpoint_index(spec: ApiSpec) -> None:
    """Lazily build the index on first use, and rebuild only when the spec changes (new onboard)."""
    global _INDEXED_FOR
    if endpoint_index_ready(spec):
        return
    if _INDEX_TIMED_OUT is spec:
        raise provider.search_timeout()
    build_endpoint_index(spec)
    _INDEXED_FOR = spec

def use_endpoint_index(spec: ApiSpec, vectors: list) -> None:
    """Install an index that was built in the background (see endpoint_index.py)."""
    global ENDPOINT_INDEX, ENDPOINT_VECS, _INDEXED_FOR
    ENDPOINT_INDEX, ENDPOINT_VECS, _INDEXED_FOR = list(spec.endpoints), list(vectors), spec

def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0

def search_endpoints_semantic(query: str, k: int = 5) -> list[Endpoint]:
    """Top-k endpoints by embedding similarity to the query. Returns [] if the index is empty or the
    query embedding fails, so the caller can fall back to keyword matching (_find_endpoints)."""
    if not ENDPOINT_VECS:
        return []
    try:
        qv = embedder.embed_query(query)
    except Exception:
        return []
    ranked = sorted(zip(ENDPOINT_VECS, ENDPOINT_INDEX),
                    key=lambda pair: _cosine(qv, pair[0]), reverse=True)
    return [e for _, e in ranked[:k]]

_CLAUSE_SPLIT = re.compile(r"\b(?:then|and then|and|after that|afterwards|next|followed by)\b|[,;]", re.I)
def search_endpoints(query: str, k: int = 8) -> list[Endpoint]:
    """Discovery retrieval. Splits a multi-intent query ('create a meeting THEN download the
    recording') into clauses and unions each clause's top matches — a compound query's single
    embedding is diluted and neither intent ranks. Single-intent queries pass straight through."""
    clauses = [c.strip() for c in _CLAUSE_SPLIT.split(query) if len(c.strip()) >= 8]
    if len(clauses) <= 1:
        return search_endpoints_semantic(query, k)
    per = max(3, k // len(clauses) + 1)
    seen, out = set(), []
    for clause in clauses:
        for e in search_endpoints_semantic(clause, per):
            if (e.method, e.path) not in seen:
                seen.add((e.method, e.path))
                out.append(e)
    return out[:k] or search_endpoints_semantic(query, k)

def extract_api_spec() -> ApiSpec:
    """One constrained call over everything fetched so far. Can only return schema-valid JSON."""
    if not DOC_CORPUS:
        raise ValueError("No docs fetched yet — read a docs URL first.")
    docs = "\n\n".join(DOC_CORPUS)[:12000]   # stay inside the context window
    prompt = (
        "Extract the API structure from the documentation below. "
        "Use ONLY information present in the text — do not invent endpoints.\n\n"
        f"{docs}"
    )
    return _with_failover(lambda: extractor.invoke(scrub(prompt)))

def _with_failover(call: Callable[[], Any]) -> Any:
    """Run one model call. A temporary DeepSeek failure is retried once; if it is still failing, the
    process moves to Ollama and `provider.BackendSwitched` is raised so the caller rebuilds its
    prompt. Re-sending the same prompt would hand an 8k model text sized for 1M."""
    was = provider.PROVIDER_STATUS["active"]
    try:
        return call()
    except Exception as exc:
        if was != "deepseek":
            if provider.is_timeout(exc):
                raise provider.answer_timeout() from exc
            raise
        if provider.PROVIDER_STATUS["active"] != "deepseek":   # another session switched meanwhile
            raise provider.BackendSwitched(provider.PROVIDER_STATUS["reason"]) from exc
        failure = exc
        if provider.failure_kind(failure) == "transient":
            time.sleep(1)
            try:
                return call()
            except Exception as again:
                failure = again
        if provider.failure_kind(failure) == "request":
            raise failure
        notice = provider.downgrade(failure)
        _bind_llm()
        raise provider.BackendSwitched(notice) from failure


def ask_model(prompt: str) -> str:
    """Every free-text model call. `llm` is read at call time, so a fallback takes effect."""
    return _with_failover(lambda: llm.invoke(scrub(_fit_prompt(prompt))).content)


def ask_structured(schema: type[BaseModel], prompt: str) -> Any:
    """A model call that must return `schema`."""
    result = _with_failover(
        lambda: llm.with_structured_output(schema).invoke(scrub(_fit_prompt(prompt))))
    if result is None:
        raise ValueError("the model returned no structured answer")
    return result


def _agent_messages(state: dict) -> list:
    """The tool-agent's prompt, cut to the ACTIVE model's budget. A session that began on DeepSeek
    can hold far more history than the fallback fits, and Ollama would drop the start silently."""
    messages = state["messages"]
    size = lambda msgs: sum(len(str(m.content)) + len(str(getattr(m, "tool_calls", "") or ""))
                            for m in msgs)
    budget = MODEL_PROMPT_CHARS - len(SYSTEM)
    if size(messages) > budget:
        kept = trim_messages(messages, max_tokens=budget, token_counter=size,
                             strategy="last", start_on="human")
        if not kept:   # the newest turn alone is over budget: never drop the question itself
            starts = [i for i, m in enumerate(messages) if m.type == "human"]
            kept = messages[starts[-1]:] if starts else messages
        print(f"  [!] context limit: {len(messages) - len(kept)} older message(s) left out of "
              f"this answer.")
        messages = kept
    protect(SECRETS.values())
    return [SystemMessage(SYSTEM), *(
        m.model_copy(update={"content": scrub(m.content)}) if isinstance(m.content, str) else m
        for m in messages)]


checkpointer = MemorySaver()
agent = create_react_agent(
    llm,
    tools=[fetch_url, make_api_call, authorize],
    checkpointer=checkpointer,
    prompt=_agent_messages,
)


def _bind_llm() -> None:
    """Rebuild every LLM-derived global. `provider.probe()` can downgrade DeepSeek -> Ollama
    AFTER these were built, and a stale `agent`/`extractor` would keep calling the dead backend."""
    global llm, extractor, agent
    _apply_context_profile()   # an 8k fallback must not inherit DeepSeek-sized budgets
    llm = provider.chat_model(temperature=0, num_ctx=8192)
    extractor = llm.with_structured_output(ApiSpec)
    agent = create_react_agent(
        llm, tools=[fetch_url, make_api_call, authorize],
        checkpointer=checkpointer, prompt=_agent_messages,
    )


def verify_provider() -> dict:
    """Confirm the backend actually answers, rebinding if it fell back. Entry points call
    this; network-free tests must not. Returns provider.PROVIDER_STATUS."""
    was = provider.PROVIDER_STATUS["active"]
    status = provider.probe()
    if status["active"] != was:
        _bind_llm()
    return status

def _chunks(text, size=None, overlap=None):
    # Sized to the active backend: bigger chunks on DeepSeek mean fewer extraction calls and fewer
    # endpoints split across a boundary. Read at call time so a downgrade tightens them.
    size = _PROFILE["chunk"] if size is None else size
    overlap = _PROFILE["chunk_overlap"] if overlap is None else overlap
    i = 0
    while i < len(text):
        yield text[i:i + size]
        i += size - overlap

VALID_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}
def _clean(spec: ApiSpec) -> ApiSpec:
    seen, kept = set(), []
    for ep in spec.endpoints:
        method = ep.method.upper()
        if method not in VALID_METHODS:          # drops GIT, SSH
            continue
        path = ep.path.rstrip("/")
        key = (method, path)
        if key in seen:                          # drops exact dupes
            continue
        seen.add(key)
        kept.append(Endpoint(method=method, path=path, description=ep.description))
    spec.endpoints = kept
    return spec

# A block of documentation containing no `METHOD /path` pair anywhere cannot honestly yield an
# endpoint - whatever the extractor returns for it is invented from the nouns on the page. Check the
# EVIDENCE before the LLM ever sees the text: a Stoplight `components/schemas/Event` export (a data
# model - no `paths:`, not one HTTP verb in 24KB) produced 12 confident endpoints, because the schema
# happened to mention `google_conference`, `gotomeeting`, `webex_conference`. Every verb and every
# path parameter was fabricated. Structured output constrains the SHAPE of the answer, never whether
# there was anything to answer - so the guard has to sit upstream of the model, not on its output.
_METHOD_PATH_RE = re.compile(
    r"\b(?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\b"         # the verb
    r"(?:[\s*`_|:.\-]){0,6}"                                  # markup/punctuation between the two -
                                                              # `**POST** \`/invitees\`` is one pair.
                                                              # Bounded, and no word chars, so "the
                                                              # POST body described in /docs" can't
                                                              # bridge the gap and match.
    r"(?:https?://[^\s\"'<>]+)?"                              # an optional absolute host
    r"/[A-Za-z0-9_\-{]",                                      # ...followed by an actual path
    re.I)

def _has_endpoint_evidence(text: str) -> bool:
    """True if `text` actually SHOWS a method+path pair. Conservative in the safe direction: a miss
    refuses to onboard (loud, recoverable, the user can point at a real reference page), whereas a
    false pass invents endpoints silently and they read as authoritative for the rest of the session."""
    return bool(_METHOD_PATH_RE.search(text))

def extract_from_pages(pages) -> ApiSpec:
    """pages: [(url, text)]. Chunk each page, extract per chunk, merge & dedup endpoints.
    Chunks showing no method+path evidence are skipped before the LLM sees them; if NONE of them
    qualify, raise instead of returning a spec built entirely out of guesses."""
    base_urls, auth_methods, seen, endpoints = [], [], set(), []
    total = skipped = 0
    for url, text in pages:
        for chunk in _chunks(text):
            total += 1
            if not _has_endpoint_evidence(chunk):
                skipped += 1
                continue
            prompt = (
                "From the API reference text below, extract ONLY documented request endpoints — "
"each must be a callable operation with an HTTP method and a path, like a section "
"titled 'List X' or 'Create Y'. IGNORE URLs that appear inside example JSON response "
"bodies (fields such as url, html_url, git_url, forks_url, languages_url), ignore "
"example values and sample curl commands. Use ONLY information present in the text; "
"do not invent endpoints.\n\n" + chunk
            )
            spec = _with_failover(lambda: extractor.invoke(scrub(prompt)))
            if spec.base_url.startswith("http"):     # a base_url must be absolute, not a path
                base_urls.append(spec.base_url)
            if spec.auth_method:
                auth_methods.append(spec.auth_method)
            for ep in spec.endpoints:
                key = (ep.method.upper(), ep.path)
                if key not in seen:
                    seen.add(key)
                    endpoints.append(ep)
    if total and skipped == total:
        raise ValueError(
            f"none of the {total} text block(s) fetched contain a `METHOD /path` pair - this page "
            f"documents something other than callable endpoints (a data model, a changelog, a "
            f"landing page). Refusing to extract, because anything returned would be invented from "
            f"the nouns on the page. Point me at the API reference itself, or at its OpenAPI spec")
    if skipped:
        print(f"[--] skipped {skipped}/{total} text block(s) with no METHOD /path evidence "
              f"- extracted from the remaining {total - skipped}.")
    base = Counter(base_urls).most_common(1)[0][0] if base_urls else ""
    auth = Counter(auth_methods).most_common(1)[0][0] if auth_methods else ""
    return _clean(ApiSpec(base_url=base, auth_method=auth, endpoints=endpoints))

def _load_spec(source: str) -> dict:
    """Load a spec from an http(s) URL or a local file. Returns the parsed mapping."""
    if source.startswith("file://"):
        source = source[7:]
        if re.match(r"/[A-Za-z]:", source):   # file:///C:/... — drop the leading slash on Windows
            source = source[1:]
    if source.startswith(("http://", "https://")):
        resp = requests.get(source, timeout=15)
        resp.raise_for_status()
        raw = resp.text
    else:
        with open(source, "r", encoding="utf-8") as f:
            raw = f.read()
    return _parse_spec_text(raw)

def _parse_spec_text(raw: str) -> Any:
    """JSON or YAML, decided by the content: many spec links have no extension. The YAML reader accepts
    both, but took 6 seconds on Stripe's 5 MB of JSON, against 0.04 for the JSON reader."""
    raw = raw.removeprefix("\ufeff")       # some Windows editors start the file with this mark
    try:
        return json.loads(raw)
    except ValueError:                      # YAML, or JSON with slips that YAML tolerates
        return yaml.load(raw, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))

_NAME_MAPS = {"properties", "patternProperties", "$defs", "definitions", "schemas"}
_DATA_KEYS = {"example", "examples", "default", "enum", "const"}


def _normalise_schemas(root: Any) -> None:
    """Rewrite OpenAPI 3.1's nullable spellings (`type: [string, null]`, `anyOf: [X, {type: null}]`,
    which every FastAPI spec uses) into 3.0's, in place, so the rest of the code meets one form."""
    stack, seen = [(root, False)], set()
    while stack:
        node, name_map = stack.pop()
        if id(node) in seen or not isinstance(node, (dict, list)):
            continue
        seen.add(id(node))
        if isinstance(node, list):
            stack += [(item, False) for item in node]
            continue
        if not name_map:
            kinds = node.get("type")
            if isinstance(kinds, list):
                real = [k for k in kinds if k != "null"]
                node["type"] = real[0] if real else "null"
                if len(real) < len(kinds):
                    node["nullable"] = True
            for key in ("anyOf", "oneOf"):
                branches = node.get(key)
                if isinstance(branches, list):
                    real = [b for b in branches if not (isinstance(b, dict) and b.get("type") == "null")]
                    if real and len(real) < len(branches):
                        node[key], node["nullable"] = real, True
            samples = node.get("examples")
            if isinstance(samples, list) and samples and "example" not in node:
                node["example"] = samples[0]
        for key, value in node.items():
            if name_map:
                stack.append((value, False))
            elif key not in _DATA_KEYS:
                stack.append((value, key in _NAME_MAPS))


def _deref(node, _depth: int = 0):
    """Resolve local `$ref` pointers ("#/components/schemas/Foo") against the spec being onboarded.
    Without this, a spec that defines its payloads by reference collapses to nothing useful:
    Calendly's `collection.items` is a bare $ref, so the response example rendered as `[]` and the
    whole object shape was lost. Only same-document refs are followed - a remote ref resolves to {}
    rather than firing a network fetch mid-answer. Sibling keys alongside a $ref (legal in OpenAPI
    3.1) override the target's, and a ref chain that loops back on itself stops instead of hanging."""
    seen = set()
    while isinstance(node, dict) and isinstance(node.get("$ref"), str) and _depth < 20:
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}
        seen.add(ref)
        target = _SPEC_ROOT
        for part in ref[2:].split("/"):
            part = unquote(part).replace("~1", "/").replace("~0", "~")   # JSON-Pointer escapes
            if isinstance(target, list):        # bundlers point into lists: `.../allOf/0`
                target = target[int(part)] if part.isdigit() and int(part) < len(target) else None
            else:
                target = target.get(part) if isinstance(target, dict) else None
            if target is None:
                return {}
        siblings = {k: v for k, v in node.items() if k != "$ref"}
        node = {**target, **siblings} if siblings else target
        _depth += 1
    return node

JSON_TYPE, FORM_TYPE, MULTIPART_TYPE = (
    "application/json", "application/x-www-form-urlencoded", "multipart/form-data")


def _preferred_media(content: dict) -> str:
    """Which documented media type to send or read. The schema and the Content-Type must come from the
    SAME entry, so both callers use this."""
    for wanted in (JSON_TYPE, MULTIPART_TYPE, FORM_TYPE):
        if wanted in content:
            return wanted
    return next(iter(content), "")


def _json_schema(content: dict) -> dict | None:
    """The preferred media type's schema out of an OpenAPI content map."""
    media = (content or {}).get(_preferred_media(content or {}))
    return media.get("schema") if isinstance(media, dict) else None

def _request_media_type(op: dict) -> str:
    """Which media type the request body is actually sent as. An upload or form endpoint sent JSON
    fails on content type, not on content, so this decides how `encode_body` builds the request."""
    body = _deref(op.get("requestBody") or {}) or {}
    content = body.get("content") or {}
    if content:
        return _preferred_media(content)
    # Swagger 2.0: `consumes` at operation level (falls back to the document's, applied by caller)
    consumes = op.get("consumes") or []
    form = [p for p in (_deref(raw) or {} for raw in (op.get("parameters") or []))
            if p.get("in") == "formData"]
    if form:
        needs_parts = any(p.get("type") == "file" for p in form)
        return MULTIPART_TYPE if needs_parts or MULTIPART_TYPE in consumes else FORM_TYPE
    return _preferred_media(dict.fromkeys(consumes))


@dataclass
class FilePart:
    """A file the user picked. `data` stays out of repr so it can't reach a log or a trace."""
    name: str
    data: bytes = field(repr=False)
    content_type: str = "application/octet-stream"

    def label(self) -> str:
        return f"<file {self.name!r}, {len(self.data):,} bytes>"


def is_binary_schema(schema: Any) -> bool:
    schema = _deref(schema) or {}
    return bool(schema.get("type") == "file" or schema.get("format") == "binary"
                or (schema.get("contentMediaType") and not schema.get("contentEncoding")))


def file_fields(schema: Any) -> dict[str, bool]:
    """Body fields that hold a file -> whether the field accepts several."""
    out = {}
    for name, sub in _object_properties(schema or {}).items():
        sub = _deref(sub) or {}
        if is_binary_schema(sub):
            out[name] = False
        elif sub.get("type") == "array" and is_binary_schema(sub.get("items")):
            out[name] = True
    return out


def body_mode(content_type: str, schema: Any = None) -> str:
    """How a request body travels: json | form | multipart | raw, or "" when it isn't supported."""
    kind = (content_type or JSON_TYPE).split(";")[0].strip().lower()
    if kind == JSON_TYPE or kind.endswith("+json"):
        return "json"
    if kind == FORM_TYPE:
        return "form"
    if kind == MULTIPART_TYPE:
        return "multipart"
    return "raw" if kind == "application/octet-stream" or is_binary_schema(schema) else ""


def _wire_text(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return "" if value is None else str(value)


def _deep_pairs(name: str, value: Any) -> list[tuple[str, str]]:
    """`deepObject` style: `created[gte]=1`, `expand[0]=customer`."""
    if isinstance(value, dict):
        return [pair for key, item in value.items() for pair in _deep_pairs(f"{name}[{key}]", item)]
    if isinstance(value, (list, tuple)):
        return [pair for index, item in enumerate(value)
                for pair in _deep_pairs(f"{name}[{index}]", item)]
    return [(name, _wire_text(value))]


def _form_pairs(body: dict, encoding: dict | None = None) -> list[tuple[str, str]]:
    """Form fields in wire form. `deepObject` (most Stripe writes) nests as `metadata[key]=value`;
    a list repeats its field unless the spec says otherwise; any other object is sent as JSON."""
    pairs: list[tuple[str, str]] = []
    for name, value in body.items():
        rule = (encoding or {}).get(name) or {}
        if rule.get("style") == "deepObject":
            pairs += _deep_pairs(name, value)
        elif isinstance(value, list):
            if rule.get("explode", True):
                pairs += [(name, _wire_text(item)) for item in value]
            else:
                pairs.append((name, ",".join(_wire_text(item) for item in value)))
        else:
            pairs.append((name, _wire_text(value)))
    return pairs


def encode_body(content_type: str, body: Any, files: dict[str, list[FilePart]] | None = None,
                encoding: dict | None = None, schema: Any = None) -> dict | None:
    """Arguments for `requests` for a non-JSON body, or None when the body is ordinary JSON."""
    mode = body_mode(content_type, schema)
    if mode == "form":
        return {"data": _form_pairs(body or {}, encoding)}
    if mode == "raw":
        part = next((p for parts in (files or {}).values() for p in parts), None)
        return {"data": part.data if part else b""}
    if mode == "multipart":
        # Text parts go first: Box rejects an upload whose `attributes` arrive after the file.
        parts: list[tuple] = []
        for name, value in _form_pairs(body or {}, encoding):
            kind = ((encoding or {}).get(name) or {}).get("contentType")
            parts.append((name, (None, value, kind) if kind else (None, value)))
        for name, chosen in (files or {}).items():
            parts += [(name, (p.name, p.data, p.content_type)) for p in chosen]
        return {"files": parts}
    return None

def _op_request_schema(op: dict) -> dict | None:
    """The request-body schema, from EITHER OpenAPI 3 (`requestBody.content`) or Swagger 2.0, where
    the body is a `parameters` entry with `in: body` (a schema) or a set of `in: formData` fields.
    Missing the 2.0 forms doesn't degrade quietly: `request_required()` would return None, which by
    this module's convention ASSERTS 'this endpoint takes no body at all' - so the agent would tell
    the user POST /pet needs no payload while the spec defines a whole Pet schema."""
    body = _deref(op.get("requestBody") or {})
    schema = _json_schema((body or {}).get("content", {}))
    if schema is not None:
        return schema
    params = [_deref(p) or {} for p in (op.get("parameters") or [])]
    for p in params:                                   # Swagger 2.0 `in: body`
        if p.get("in") == "body" and p.get("schema"):
            return p["schema"]
    form = [p for p in params if p.get("in") == "formData"]
    if form:                                           # Swagger 2.0 `in: formData` -> object schema
        return {
            "type": "object",
            "properties": {p["name"]: {k: v for k, v in p.items()
                                       if k in ("type", "format", "enum", "default", "description",
                                                "items", "example")}
                           for p in form if p.get("name")},
            "required": [p["name"] for p in form if p.get("required") and p.get("name")],
        }
    return None

def _op_response_schema(op: dict) -> dict | None:
    """Schema of the first 2xx response (that's the success shape the user wants an example of).
    The response object itself may be a $ref (#/components/responses/...), so deref before reading.
    Handles both layouts: OpenAPI 3 nests the schema under `content.<media>.schema`, Swagger 2.0
    hangs it straight off the response as `schema`. Missing the 2.0 form isn't visibly broken - it
    just yields an API whose every endpoint appears to return nothing."""
    for code, r in (op.get("responses") or {}).items():
        r = _deref(r)
        if str(code).startswith("2") and isinstance(r, dict):
            s = _json_schema(r.get("content", {})) or r.get("schema")
            if s:
                return s
    return None

def _plain(text: str, limit: int = 200) -> str:
    """Collapse whitespace and flatten markdown links ([label](url) -> label) so a doc description
    reaches a prompt as readable prose. The flattening matters as much as the length cap: truncating
    raw doc text tends to slice through a link and leave a dangling URL fragment as the 'answer'."""
    text = re.sub(r"<!--.*?-->", " ", text or "", flags=re.S)   # doc-tool directives, not content
    # Page markup such as `<Message warning>` or `<br>`. A lower-case `<placeholder>` is content, so it stays.
    text = re.sub(r"</?(?:[A-Z]\w*|br|p|b|i|em|strong|ul|ol|li|code|div|span|a)(?:\s[^<>]*)?/?>", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = " ".join(text.split())
    return text[:limit].rstrip() + ("..." if len(text) > limit else "")

def _params_list(raw) -> list[dict]:
    """Compact path/query parameters from an OpenAPI `parameters` array. Each: name, in
    (path/query/header), type, required, default, enum, desc, example. The description and example
    are the parts that make a param actually usable ("comma-separated list of occurrence IDs",
    `1648194360000,...`) - carry them, don't drop them. Entries are dereferenced first: specs
    routinely share parameters via #/components/parameters, and skipping those silently drops a
    chunk of the real input surface (25 of Calendly's 106)."""
    out = []
    for p in raw or []:
        p = _deref(p)
        if not isinstance(p, dict) or not p.get("name"):
            continue
        if p.get("in") in ("body", "formData"):
            continue          # Swagger 2.0 request body — carried as a schema by _op_request_schema
        if p.get("in") == "header" and p["name"].lower() == "content-type":
            continue          # follows from the request body; OpenAPI says to ignore it here
        as_json = "schema" not in p and bool(p.get("content"))
        sch = _deref(p.get("schema") or (_json_schema(p["content"]) if as_json else None) or {}) or {}
        choices = sch.get("anyOf") or sch.get("oneOf") or []
        if len(choices) == 1:          # what is left of "X or null"
            sch = {**(_deref(choices[0]) or {}), **sch}
        t = sch.get("type") or p.get("type") or ""
        items = _deref(sch.get("items") or p.get("items") or {})
        if t == "array" and items.get("type"):
            t = f"array of {items['type']}"       # "array" alone doesn't say what to put in it
        # OpenAPI 3: `explode` defaults to true only for style=form. Swagger 2 has neither keyword; it
        # uses `collectionFormat`, whose default (csv) is the opposite: one comma-joined value.
        style, explode = p.get("style", "form"), p.get("explode")
        if explode is None:
            explode = style == "form"
        if "schema" not in p and "content" not in p and p.get("type") == "array":
            style, explode = {
                "multi": ("form", True), "ssv": ("spaceDelimited", False),
                "tsv": ("tabDelimited", False), "pipes": ("pipeDelimited", False),
            }.get(p.get("collectionFormat"), ("form", False))
        out.append({
            "name": p.get("name", ""),
            "in": p.get("in", ""),
            "type": t,
            "format": sch.get("format") or p.get("format") or "",
            "required": bool(p.get("required", False)),
            "default": sch.get("default", p.get("default")),
            "enum": sch.get("enum") or p.get("enum"),
            "desc": _plain(p.get("description") or ""),
            "example": sch.get("example", p.get("example")),
            # Constraints are what a 422 is made of - a spec that says maximum: 100 will reject 500.
            "limits": {k: (sch.get(k) if k in sch else p.get(k))
                       for k in ("minimum", "maximum", "minLength", "maxLength", "pattern",
                                 "minItems", "maxItems")
                       if k in sch or k in p},
            "deprecated": bool(p.get("deprecated", False)),
            # How a MULTI-VALUE param is written on the wire. OpenAPI's default (style=form,
            # explode=true) means `?tags=a&tags=b`; explode=false means `?tags=a,b`. Same data,
            # different string - and the user is the one typing it, so they need to be told which.
            "explode": explode if t.startswith("array") or t == "object" else None,
            "style": style if t.startswith("array") or t == "object" or style == "deepObject" else None,
            "json": as_json,       # `content: application/json`: the value itself is JSON text
        })
    return out


_LIST_SEPARATORS = {"spaceDelimited": " ", "pipeDelimited": "|", "tabDelimited": "\t"}


def list_separator(param: dict) -> str:
    return _LIST_SEPARATORS.get(param.get("style") or "", ",")


def param_input_text(value: Any) -> str:
    """Render a documented default/example as editable text, in wire form rather than Python repr.

    `str(["id", "type"])` is a string that looks like data, so it was sent verbatim.
    `parse_param_input` is the inverse for query arrays.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        items = [param_input_text(item) for item in value]
        if any("," in item for item in items):
            return json.dumps(items, ensure_ascii=False)
        return ",".join(items)
    return str(value)


def takes_object(param: dict[str, Any]) -> bool:
    """A query parameter whose value can be a JSON object."""
    kind = str(param.get("type") or "")
    return param.get("in") == "query" and not kind.startswith("array") and (
        kind == "object" or param.get("style") == "deepObject" or bool(param.get("json")))


def parse_param_input(param: dict[str, Any], text: str) -> Any:
    """Split a query array's text into a list so `encode_query` can apply its documented style.

    Items are comma-separated; a JSON array is also accepted, for items that contain commas. A filter
    object (`created[gte]=...`) is typed as JSON. Everything else, including blank text, is returned
    unchanged.
    """
    if takes_object(param) and text.strip().startswith(("{", "[")):
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"`{param['name']}` is not valid JSON: {exc}") from exc
    if param.get("in") != "query" or not str(param.get("type") or "").startswith("array"):
        return text
    items: list[Any] | None = None
    if text.strip().startswith("["):
        try:
            items = json.loads(text)
        except json.JSONDecodeError:
            pass  # not JSON after all; treat it as ordinary comma-separated text
    if items is None:
        items = text.split(",")
    values = [param_input_text(item).strip() for item in items]
    # "" (not []) when nothing was entered, so required-parameter validation still fires.
    return [value for value in values if value] or ""


def encode_query(params: list[dict], values: dict[str, Any]) -> str:
    """The query string, with each list written in the style the spec documents for it."""
    by_name = {p["name"]: p for p in params if p.get("in") == "query"}
    pairs = []
    for name, value in values.items():
        param = by_name.get(name) or {}
        if param.get("json") and not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False)
        elif param.get("style") == "deepObject" and isinstance(value, (dict, list, tuple)):
            pairs += _deep_pairs(name, value)
            continue
        elif isinstance(value, dict):
            if param.get("explode") is not False:
                pairs += [(key, _wire_text(item)) for key, item in value.items()]
                continue
            value = ",".join(f"{key},{_wire_text(item)}" for key, item in value.items())
        elif isinstance(value, (list, tuple)):
            if param.get("explode", True) and str(param.get("type") or "array").startswith("array"):
                pairs += [(name, item) for item in value]
                continue
            value = list_separator(param).join(str(item) for item in value)
        pairs.append((name, value))
    return urlencode(pairs, quote_via=quote)


def url_path(path: str) -> str:
    """The part of a documented path that is sent. Box tells operations apart with a `#fragment`
    (`/shared_items#folders`), which no server receives; left in, it would swallow the query."""
    return path.split("#", 1)[0]


def parameter_format(param: dict) -> str:
    """Return a parameter's documented format, including a safe legacy-snapshot fallback."""
    documented = param.get("format") or ""
    if documented:
        return documented
    # Older Streamlit schema snapshots predate the explicit `format` field but retain descriptions
    # such as "the user's URI". Preserve the same validation without forcing a new onboarding run.
    if re.search(r"\bURI\b", param.get("desc") or "", re.I):
        return "uri"
    return ""

def _parse_security_schemes(spec: dict) -> dict[str, dict]:
    """securitySchemes (OpenAPI 3) / securityDefinitions (Swagger 2) -> how to actually SEND the
    credential. The type alone can't build a request: `apiKey` says nothing until you also know
    `in: header` and `name: api_key`. Also keeps the OAuth token/authorization URLs, which are the
    only documented answer to "where do I get a token"."""
    raw = ((spec.get("components") or {}).get("securitySchemes")
           or spec.get("securityDefinitions") or {})
    out: dict[str, dict] = {}
    for name, s in (raw or {}).items():
        s = _deref(s) or {}
        if not isinstance(s, dict):
            continue
        flows = s.get("flows") or {}
        token_url = next((f.get("tokenUrl") for f in flows.values()
                          if isinstance(f, dict) and f.get("tokenUrl")), s.get("tokenUrl", ""))
        auth_url = next((f.get("authorizationUrl") for f in flows.values()
                         if isinstance(f, dict) and f.get("authorizationUrl")),
                        s.get("authorizationUrl", ""))
        out[name] = {
            "type": s.get("type", ""),
            "scheme": (s.get("scheme") or "").lower(),   # http type: bearer / basic
            "in": s.get("in", ""),                       # apiKey: header / query / cookie
            "param": s.get("name", ""),                  # apiKey: the header/query name
            "token_url": token_url or "",
            "authorization_url": auth_url or "",
            "desc": _plain(s.get("description") or "", 160),
        }
    return out

def credential_options(scheme_names: list[str]) -> list[dict]:
    """Describe each documented authentication alternative without guessing.

    The returned placement is directly usable by request builders. Unsupported schemes remain in
    the result with ``supported=False`` so the UI can explain why it refuses to send.
    """
    options = []
    for name in scheme_names:
        scheme = AUTH_SCHEMES.get(name) or {}
        auth_type = scheme.get("type", "")
        http_scheme = scheme.get("scheme", "")
        where = scheme.get("in", "")
        param = scheme.get("param", "")
        lowered_name = name.lower()
        option = {
            "name": name,
            "supported": True,
            "kind": "",
            "parameter": "",
            "template": "",
            "label": name,
            "input_label": "API credential",
            "help": "",
            "token_url": scheme.get("token_url", ""),
            "authorization_url": scheme.get("authorization_url", ""),
        }
        if auth_type == "apiKey" and where in ("header", "query", "cookie") and param:
            option.update(
                kind=where,
                parameter=param,
                template="{{TOKEN}}",
                label=f"API key ({param} in {where})",
                input_label=f"API key for `{param}`",
                help=f"The spec sends this value in the `{param}` {where}.",
            )
        elif auth_type == "oauth2":
            option.update(
                kind="header",
                parameter="Authorization",
                template="Bearer {{TOKEN}}",
                label="OAuth 2.0 access token",
                input_label="OAuth 2.0 access token",
                help="Paste an issued access token, not a client secret or authorization code.",
            )
        elif auth_type == "openIdConnect":
            option.update(
                kind="header",
                parameter="Authorization",
                template="Bearer {{TOKEN}}",
                label="OpenID Connect access token",
                input_label="OpenID Connect access token",
                help="Paste an issued bearer access token.",
            )
        elif auth_type == "http" and http_scheme == "bearer":
            is_pat = "personal" in lowered_name and "token" in lowered_name
            option.update(
                kind="header",
                parameter="Authorization",
                template="Bearer {{TOKEN}}",
                label="Personal access token" if is_pat else "Bearer access token",
                input_label="Personal access token (PAT)" if is_pat else "Bearer access token",
                help="The value is sent in the Authorization header as a Bearer token.",
            )
        elif auth_type == "http" and http_scheme == "basic":
            option.update(
                kind="header",
                parameter="Authorization",
                template="Basic {{TOKEN}}",
                label="HTTP Basic credential",
                input_label="HTTP Basic credential",
                help="Enter `username:password`; the app encodes it for you. An already encoded Base64 "
                     "value works too. Some APIs use an ID and a key instead, such as `id:key`.",
            )
        else:
            detail = f"{auth_type or 'unknown'}"
            if http_scheme:
                detail += f"/{http_scheme}"
            option.update(
                supported=False,
                label=f"{name} (unsupported: {detail})",
                help="This authentication scheme cannot be safely constructed by the call builder.",
            )
        if option["kind"] == "header" and auth_type == "apiKey" and param.lower() == "authorization":
            option["help"] += (" Paste the whole value, including any prefix the API asks for, such as "
                               "`Token token=...`.")
        if option["supported"] and scheme.get("desc"):
            option["help"] += f" The spec adds: {scheme['desc']}"
        options.append(option)
    return options


def _credential_placement(scheme_names: list[str]) -> tuple[str, str, str]:
    """Return the first supported documented placement; never invent a fallback."""
    option = next(
        (item for item in credential_options(scheme_names) if item["supported"]),
        None,
    )
    if option is None:
        named = ", ".join(scheme_names) or "none"
        raise ValueError(
            f"No supported credential placement is documented (schemes: {named})."
        )
    return option["kind"], option["parameter"], option["template"]

def auth_instructions(method: str, path: str) -> str:
    """One line telling the user exactly how to authenticate THIS endpoint, and where to get the
    token. Built from securitySchemes, not from a hardcoded assumption about Bearer."""
    names = endpoint_auth_schemes(method, path)
    if not names:
        return ""
    rendered = []

    def describe(option: dict) -> str:
        if not option["supported"]:
            return option["label"]
        shown = option["template"].replace("{{TOKEN}}", "<credential>")
        if option["kind"] == "header":
            placement = f"header `{option['parameter']}: {shown}`"
        else:
            placement = f"{option['kind']} `{option['parameter']}=<credential>`"
        chosen = " (your choice, not in the spec)" if option["name"] == CHOSEN_SCHEME else ""
        return f"{option['label']}{chosen} via {placement}"

    for group in auth_alternatives(method, path):
        rendered.append(" together with ".join(describe(o) for o in credential_options(group)))
    return "Accepted authentication: " + "; or ".join(rendered) + "."

def _doc_scopes(text: str) -> list[str]:
    """Scopes a spec documents in PROSE instead of in `security[]`. Calendly writes
    "> #### Required scopes: `availability:read`" into every operation's description while leaving
    security[] as a bare {oauth2: []} - the machine-readable field says nothing, the human-readable
    one says everything, and all 56 of its endpoints do it this way. Also matches Zoom's
    "**Scope:** `meeting:write:admin`" form. Only ever used as a FALLBACK (see _op_security), which
    is what keeps a loose match on the generic word "scope" from polluting a spec that declares
    its scopes properly."""
    out: list[str] = []
    # The COLON is mandatory. Without it, prose that merely uses the word inside a code span
    # ("retrieves a template by its `scope` and `templateKey` values") matches: the regex sees
    # "scope", then the CLOSING backtick of `scope` pairs with the OPENING backtick of
    # `templateKey`, capturing " and " as a scope. Box produced exactly that -> scopes: ['and'].
    # Both real forms carry the colon: Calendly "Required scopes: `x`", Zoom "**Scope:** `x`".
    for m in re.finditer(r"(?:required\s+)?scopes?\**\s*:\s*\**\s*((?:\s*`[^`]+`[,/&+]?\s*)+)",
                         text or "", re.I):
        for s in re.findall(r"`([^`]+)`", m.group(1)):
            s = s.strip()
            # A scope is a TOKEN (`availability:read`, `root_readwrite`, `meeting:write:admin`),
            # never a phrase. Whitespace means we captured prose, not an identifier — Box's
            # "manage enterprise properties" reached here that way.
            if s and " " not in s and s not in out:
                out.append(s)
    return out

def _op_security(op: dict, root_security=None) -> tuple[list[str], list[str]]:
    """(granular scopes, scheme names) an operation requires, from its OpenAPI `security`
    requirements (each maps a scheme name -> list of scopes), falling back to the document-level
    `security` when the operation declares none. Deterministic; answers 'what does this endpoint
    need to authenticate' from real spec data instead of the model guessing.

    Both halves matter because specs differ: Zoom lists real per-operation scopes, while Calendly
    lists `{oauth2: []}` - a scheme with no granular scopes. Returning only scopes would report
    Calendly's endpoints as 'no auth documented', which is worse than wrong: it's plausible."""
    reqs = op.get("security")
    if reqs is None:
        reqs = root_security or []
    scopes: list[str] = []
    schemes: list[str] = []
    for req in reqs or []:
        for name, sc in (req or {}).items():
            if name not in schemes:
                schemes.append(name)
            for s in sc or []:
                if s not in scopes:
                    scopes.append(s)
    if not scopes:   # fall back to prose only when the structured field gave us nothing
        scopes = _doc_scopes(op.get("description") or "")
    return scopes, schemes


def _auth_requirements(op: dict, root_security=None) -> tuple[list[list[str]], bool]:
    """(alternatives, optional). Schemes inside ONE requirement are needed TOGETHER (an API key and an
    app key); separate requirements are alternatives; an empty one means login is optional."""
    reqs = op.get("security")
    if reqs is None:
        reqs = root_security or []
    out: list[list[str]] = []
    for req in reqs or []:
        names = list(req or {})
        places = [(o["kind"], o["parameter"].lower()) for o in credential_options(names)]
        # Two schemes that use the same header can't be sent together, so the spec meant "either".
        for group in ([names] if len(set(places)) == len(places) else [[n] for n in names]):
            if group and group not in out:
                out.append(group)
    return out, any(not req for req in reqs or []) and bool(out)


def auth_alternatives(method: str, path: str) -> list[list[str]]:
    """Each way to log in to this endpoint, as the scheme names it needs together."""
    info = ENDPOINT_SCHEMAS.get((method.upper(), path)) or {}
    return info.get("auth_requirements") or [[n] for n in info.get("auth_schemes") or []]


def auth_choices(method: str, path: str) -> list[str]:
    """One scheme name per alternative, for a login-method picker."""
    return list(dict.fromkeys(names[0] for names in auth_alternatives(method, path)))


def auth_companions(method: str, path: str, scheme: str) -> list[str]:
    """Other credentials that must be sent along with `scheme`."""
    fits = [names for names in auth_alternatives(method, path) if scheme in names]
    return [n for n in min(fits, key=len) if n != scheme] if fits else []


CHOSEN_SCHEME = "your choice, not in the spec"


def set_login_method(spec: ApiSpec, kind: str, parameter: str = "") -> None:
    """Apply a login method the USER chose, for specs that document none (GitHub's is one). `kind` is
    bearer | basic | header | "" (none). Endpoints the spec marks as public are left alone."""
    AUTH_SCHEMES.pop(CHOSEN_SCHEME, None)
    if kind:
        AUTH_SCHEMES[CHOSEN_SCHEME] = {
            "type": "apiKey" if kind == "header" else "http", "scheme": "" if kind == "header" else kind,
            "in": "header" if kind == "header" else "", "param": parameter,
            "token_url": "", "authorization_url": "", "desc": "",
        }
    for endpoint in spec.endpoints:
        info = ENDPOINT_SCHEMAS.setdefault((endpoint.method.upper(), endpoint.path), {})
        if info.get("security_explicit_none") or info.get("auth_schemes") not in ([], None, [CHOSEN_SCHEME]):
            continue
        info["auth_schemes"] = [CHOSEN_SCHEME] if kind else []
        info["auth_requirements"] = [[CHOSEN_SCHEME]] if kind else []


_CREDENTIAL_PARAMS = {"authorization", "token", "access_token", "api_key", "apikey"}


def _mark_credential_params(params: list[dict], schemes: list[str]) -> None:
    """Some specs (Slack's) also list the credential as an ordinary required parameter. The saved
    credential covers it, so nobody should have to type a secret into a visible field."""
    placed = {(o["kind"], o["parameter"].lower()) for o in credential_options(schemes) if o["supported"]}
    for param in params:
        name = param["name"].lower()
        if placed and param["in"] in ("header", "query", "cookie") and (
                (param["in"], name) in placed or name in _CREDENTIAL_PARAMS):
            param.update(required=False, credential=True,
                         desc="Leave blank: the saved credential is sent for you. " + param["desc"])


def incomplete_address(url: str) -> bool:
    """True when a spec's address can't be called as written: a relative path, or a blank such as
    `https://{your-company}.example.com`."""
    return not re.match(r"https?://[^/{}]+(?:/[^{}]*)?$", url or "", re.I)


def _server_url(servers, spec_source: str = "") -> tuple[str, str]:
    """Resolve an OpenAPI `servers[]` entry to an absolute URL.

    Returns (url, unresolved_template). A spec may override the server PER OPERATION, and ignoring
    that builds a confident, wrong URL: Box serves uploads from `upload.box.com/api/2.0` and OAuth
    from `account.box.com/api/oauth2` while its top-level server is `api.box.com/2.0`, so
    `POST /files/content` sent to the top-level host 404s for a reason nothing in the request shows.

    Server URLs may be templated (`https://{box-upload-server}/api/2.0`). OpenAPI requires a
    `default` for every server variable, so the template is normally resolvable statically. When one
    is NOT resolvable we return it as `unresolved_template` rather than guessing a host - the caller
    refuses the call, because a plausible wrong host is worse than a stopped one."""
    if not servers or not isinstance(servers, list):
        return "", ""
    entry = servers[0] if isinstance(servers[0], dict) else {}
    url = (entry.get("url") or "").strip()
    if not url:
        return "", ""
    variables = entry.get("variables") or {}
    for name in re.findall(r"{([^}]+)}", url):
        default = (variables.get(name) or {}).get("default")
        if default is None:
            return "", url          # unresolvable without a runtime value
        url = url.replace("{" + name + "}", str(default))
    # A relative server ("/api/v3") only means something against the spec's own URL.
    if not url.startswith("http") and spec_source.startswith(("http://", "https://")):
        url = urljoin(spec_source, url)
    return url, ""


def endpoint_base_url(method: str, path: str, default: str = "") -> str:
    """The base URL for ONE endpoint: its per-operation server override, else the spec's own.
    Raises when the operation's server is templated and could not be resolved."""
    info = ENDPOINT_SCHEMAS.get((method.upper(), path)) or {}
    if info.get("server_template"):
        raise ValueError(
            f"{method.upper()} {path} is served from {info['server_template']}, whose server "
            f"variable has no documented default. The host cannot be determined from the spec, "
            f"so this call is refused rather than sent to a guessed host."
        )
    server = info.get("server") or ""
    if server and not server.startswith("http") and default.startswith("http"):
        server = urljoin(default, server)       # relative to the address the user gave
    return server or default


def _parameter_any_of_groups(description: str, params: list[dict]) -> list[dict]:
    """Extract simple prose-only "either X or Y is required" parameter constraints.

    OpenAPI marks each member optional because neither one is individually mandatory, leaving the
    cross-field rule in operation prose. Keep only names that are real parameters on this operation.
    """
    known = {param["name"]: param.get("in", "") for param in params}
    groups = []
    pattern = re.compile(
        r"\bEither\s+[`'\"]?([A-Za-z_][\w.-]*)[`'\"]?\s+or\s+"
        r"[`'\"]?([A-Za-z_][\w.-]*)[`'\"]?\s+(?:is|are)\s+required\b",
        re.I,
    )
    for match in pattern.finditer(description or ""):
        names = [match.group(1), match.group(2)]
        if not all(name in known for name in names):
            continue
        locations = {known[name] for name in names}
        group = {
            "names": names,
            "in": locations.pop() if len(locations) == 1 else "",
        }
        if group not in groups:
            groups.append(group)
    return groups

def _example_from_schema(schema: dict, _depth: int = 0) -> object:
    """Synthesize a grounded example value from a JSON Schema, preferring the spec's own per-field
    `example`/`default`/`enum` values and falling back to type placeholders. Deterministic, no LLM."""
    schema = _deref(schema)
    if not isinstance(schema, dict) or _depth > 6:
        return None
    if "example" in schema:
        return schema["example"]
    if "default" in schema:
        return schema["default"]
    if schema.get("allOf"):                       # merge composed object fragments
        merged: dict = {}
        for sub in schema["allOf"]:
            val = _example_from_schema(sub, _depth + 1)
            if isinstance(val, dict):
                merged.update(val)
        for name, sub in (schema.get("properties") or {}).items():
            merged[name] = _example_from_schema(sub, _depth + 1)
        if merged:
            return merged
    for key in ("oneOf", "anyOf"):                # pick the first alternative
        if schema.get(key):
            return _example_from_schema(schema[key][0], _depth + 1)
    t = schema.get("type")
    if t == "object" or "properties" in schema:
        return {name: _example_from_schema(sub, _depth + 1)
                for name, sub in (schema.get("properties") or {}).items()}
    if t == "array":
        item = _example_from_schema(schema.get("items", {}), _depth + 1)
        return [item] if item is not None else []
    if schema.get("enum"):
        return schema["enum"][0]
    return {"string": "string", "integer": 0, "number": 0, "boolean": False}.get(t)

# Char budgets for a rendered schema tree. Sized against real specs: across Calendly's 61 endpoints
# a FULL expansion is 595 chars at the median and 2406 at the worst, so a single-endpoint answer
# almost never truncates; the per-candidate cap is what keeps a 5-hit discovery listing bounded.
# Budgets follow the ACTIVE backend (provider.CONTEXT_PROFILES): DeepSeek holds 1M tokens, the
# Ollama fallback 8192. `_apply_context_profile()` re-reads them after a downgrade, so a fallback
# tightens the budgets instead of overflowing the local model.
_PROFILE = provider.context_profile()
TREE_BUDGET_SINGLE = _PROFILE["tree_single"]   # one endpoint in focus — room for the whole tree
TREE_BUDGET_MULTI = _PROFILE["tree_multi"]     # per endpoint in a multi-candidate listing
NOTES_BUDGET_SINGLE = _PROFILE["notes_single"]
NOTES_BUDGET_MULTI = _PROFILE["notes_multi"]
TREE_MAX_DEPTH = 12          # deepest real nesting seen is 6; this only stops pathological specs

# Every prompt that carries spec text includes this, so a cut is reported in words a user understands.
def coverage_rule(shown: int, total: int) -> str:
    """What the model may conclude when no candidate fits. Search can miss, and "the spec does not
    document this" was said of Stripe's payment endpoint, which had ranked 12th."""
    if shown >= total:
        return "These are all the endpoints this API documents. If none fit, say the API documents none for this. "
    return (
        f"These are only the {shown} closest matches out of {total} endpoints, and search can miss. If none "
        "fit, say you didn't find it among the closest matches, and suggest rephrasing the question or "
        "looking through the full list of endpoints. Never say or imply that the API or its spec lacks, does "
        "not support or does not document something. ")


SHORTENED_RULE = (
    "If any part above or below says it was shortened or TRUNCATED, tell the user in plain words that "
    "you saw a shortened version, for example: \"Shortened here. Ask about this endpoint by name for "
    "full details.\" Never copy the marker itself. "
)


def shorten_notes(notes: str, limit: int, single: bool = False) -> str:
    """Operation notes cut to `limit`, always saying so and where the rest is."""
    if len(notes) <= limit:
        return notes
    rest = ("The rest is in the API's own documentation." if single
            else "Ask about this endpoint by name for full details.")
    return f"{notes[:limit].rstrip()} … (Shortened here. {rest})"


def _schema_tree(schema: dict, budget: int, max_depth: int = TREE_MAX_DEPTH) -> tuple[list[str], dict]:
    """Render a schema as an indented `field (type)` tree, ALL levels deep — not one layer.

    A one-level view is what made the agent answer "the exact fields are not specified" about a
    `collection` array whose item schema was sitting right there in the spec. Nested data that
    exists must be shown, so this recurses until the schema ends.

    Two things stop it running away, and BOTH are reported rather than applied silently (returned in
    `meta`, rendered by the caller): a char budget, and a cycle guard. The cycle guard tracks $ref
    NAMES along the current branch — `_deref` only breaks ref->ref chains within a single call, so a
    schema that legitimately contains itself (User -> Organization -> User) would otherwise recurse
    forever. Depth is capped far above any real spec purely as a backstop."""
    lines: list[str] = []
    meta = {"cut_budget": False, "cut_depth": False, "cycles": [], "shown": 0, "total": 0}

    def walk(node, depth: int, label: str, chain: tuple, required: bool = False):
        ref = node.get("$ref", "") if isinstance(node, dict) else ""
        name = ref.rsplit("/", 1)[-1] if ref.startswith("#/") else ""
        node = _deref(node)
        if not isinstance(node, dict):
            return
        if depth > max_depth:
            meta["cut_depth"] = True
            return
        if name and name in chain:          # self-referential schema — show it, don't follow it
            meta["total"] += 1
            if name not in meta["cycles"]:
                meta["cycles"].append(name)
            _emit(depth, f"{label} (recurses into {name} — not expanded again)")
            return
        chain = chain + (name,) if name else chain

        parts = [*(node.get("allOf") or []), *(node.get("oneOf") or node.get("anyOf") or [])[:1]]
        if parts:                       # composed schemas: walk the merged/first shape
            names = [p["$ref"].rsplit("/", 1)[-1] for p in parts if isinstance(p, dict) and "$ref" in p]
            again = next((n for n in names if n in chain), "")
            if again:
                meta["total"] += 1
                if again not in meta["cycles"]:
                    meta["cycles"].append(again)
                _emit(depth, f"{label} (recurses into {again} — not expanded again)")
                return
            chain += tuple(names)
            merged = _object_properties(node)
            if merged:
                node = {"type": "object", "properties": merged, "required": _object_required(node)}
            else:                       # not an object: `allOf: [{type: string}]`
                first = _deref(parts[0]) or {}
                node = {**first, **{k: v for k, v in node.items() if k not in ("allOf", "oneOf", "anyOf")}}

        t = node.get("type") or ("object" if node.get("properties") else "?")
        if label:
            meta["total"] += 1
            bits = []
            if node.get("enum"):
                bits.append("one of: " + ", ".join(str(v) for v in node["enum"][:4]))
            elif node.get("format"):
                bits.append(f"[{node['format']}]")
            if node.get("readOnly"):
                bits.append("read-only, do NOT send in a request")
            if node.get("writeOnly"):
                bits.append("write-only, never returned")
            extra = (" " + " ".join(bits)) if bits else ""
            _emit(depth, f"{label} ({t}{', required' if required else ''}){extra}")

        if t == "array":
            items = node.get("items") or {}
            if items:
                walk(items, depth, f"{label}[]" if label else "[]", chain)
        # Required is per-OBJECT, so a nested object's own required list only shows up here.
        # request_required() reports the TOP level only; without this, "invitee is required" hides
        # that `invitee` itself requires `email` and `timezone`, and the call 422s.
        req_here = set(_object_required(node))
        for prop, sub in (node.get("properties") or {}).items():
            walk(sub, depth + 1, prop, chain, prop in req_here)

    def _emit(depth: int, text: str):
        if meta["cut_budget"]:
            return
        line = "  " * max(depth, 0) + text
        if sum(len(x) + 1 for x in lines) + len(line) > budget:
            meta["cut_budget"] = True
            return
        lines.append(line)
        meta["shown"] += 1

    walk(schema or {}, 0, "", ())
    return lines, meta

def _tree_block(schema: dict, budget: int, what: str) -> str:
    """A rendered tree plus, when anything was withheld, a LOUD marker saying so. Silent truncation
    is the failure mode this whole project keeps tripping over: the model reads a short tree as a
    complete one and reports a smaller API than exists. The marker is phrased for the model to
    RELAY — the user needs to know to go read the vendor's docs for the rest."""
    lines, meta = _schema_tree(schema, budget)
    if not lines:
        return ""
    out = "\n".join(lines)
    if meta["cut_budget"] or meta["cut_depth"]:
        hidden = max(meta["total"] - meta["shown"], 0)
        out += (f"\n[!] TRUNCATED {what}: showing {meta['shown']} of {meta['total']}+ fields"
                f"{f' ({hidden}+ hidden)' if hidden else ''} — this is NOT the full schema. "
                f"Tell the user it was cut to fit the model's context and that the remaining fields "
                f"are in the API's own documentation. Do NOT claim these are all the fields.")
    if meta["cycles"]:
        out += (f"\n[note] self-referential schema(s) not re-expanded: {', '.join(meta['cycles'])}")
    return out

# The ceiling on an assembled prompt, per backend. On the Ollama fallback this is a hard physical
# limit: qwen2.5:7b runs at num_ctx=8192 TOKENS covering prompt AND generation, and anything past it
# is dropped by the runtime — the model answers from a prompt whose tail it never saw. On DeepSeek
# (1M) it is no longer physical, but it stays as a runaway guard: `_fit_prompt` is a TRUTHFULNESS
# mechanism (it makes truncation announce itself), not a size hack, so it survives any context size.
MODEL_PROMPT_CHARS = _PROFILE["prompt_chars"]

def _fit_prompt(prompt: str, limit: int | None = None) -> str:
    """Last line of defence before any llm.invoke: measure the assembled prompt and, if it exceeds
    what the context window can hold, cut it and SAY SO — in the prompt (so the model reports it)
    and on stdout (so the user learns it even if the 7B forgets to mention it). Overflow that isn't
    announced is the worst case: the model answers confidently from a prompt it only half received."""
    # Read the module value at CALL time, not as a default: a provider downgrade retunes it.
    limit = MODEL_PROMPT_CHARS if limit is None else limit
    if len(prompt) <= limit:
        return prompt
    print(f"  [!] context limit: the grounded prompt was {len(prompt)} chars, cut to {limit}. "
          f"The answer below is based on PARTIAL spec data — check the API's own docs for the rest.")
    return (prompt[:limit] +
            "\n\n[!] TRUNCATED CONTEXT: the endpoint data above was cut off to fit the model's "
            "context window, so it is INCOMPLETE. Answer only from what survived, state clearly "
            "that the spec data was truncated, and tell the user to consult the API documentation "
            "for the remaining fields.")

def _apply_context_profile() -> None:
    """Re-read the budgets for the active backend. Called after a provider downgrade: budgets sized
    for DeepSeek's 1M would silently overflow the 8k local model — precisely the unannounced
    starvation this project exists to prevent."""
    global _PROFILE, TREE_BUDGET_SINGLE, TREE_BUDGET_MULTI, MODEL_PROMPT_CHARS
    global NOTES_BUDGET_SINGLE, NOTES_BUDGET_MULTI
    _PROFILE = provider.context_profile()
    TREE_BUDGET_SINGLE = _PROFILE["tree_single"]
    TREE_BUDGET_MULTI = _PROFILE["tree_multi"]
    MODEL_PROMPT_CHARS = _PROFILE["prompt_chars"]
    NOTES_BUDGET_SINGLE = _PROFILE["notes_single"]
    NOTES_BUDGET_MULTI = _PROFILE["notes_multi"]


def response_tree(method: str, path: str, budget: int | None = None) -> str:
    """Fully-nested response shape for an endpoint, budget-capped and labeled if cut."""
    budget = TREE_BUDGET_SINGLE if budget is None else budget
    info = ENDPOINT_SCHEMAS.get((method.upper(), path)) or {}
    return _tree_block(info.get("response") or {}, budget, "response schema")

def request_tree(method: str, path: str, budget: int | None = None) -> str:
    """Fully-nested request-body shape for an endpoint, budget-capped and labeled if cut."""
    budget = TREE_BUDGET_SINGLE if budget is None else budget
    info = ENDPOINT_SCHEMAS.get((method.upper(), path)) or {}
    return _tree_block(info.get("request") or {}, budget, "request schema")

def endpoint_examples(method: str, path: str) -> dict:
    """Synthesized request/response examples for an endpoint from its stored schemas, or None each
    if the spec documented no schema. Read from ENDPOINT_SCHEMAS (populated by parse_openapi)."""
    info = ENDPOINT_SCHEMAS.get((method.upper(), path)) or {}
    req = _example_from_schema(info["request"]) if info.get("request") else None
    resp = _example_from_schema(info["response"]) if info.get("response") else None
    return {"request": req, "response": resp}

# Fresh-discovery phrasings. These always win over any follow-up cue below, so a genuine new search
# is never captured as a question about the endpoint that happens to be in focus.
FRESH_SEARCH = ("which endpoint", "what endpoint", "an endpoint", "any endpoint", "is there",
                "are there", "endpoint that", "endpoint to", "endpoint for", "how do i",
                "how can i", "how would i", "i want to", "i need to", "i'd like to")
# Explicit back-references. Deliberately endpoint-REFERENTIAL — bare "this"/"that" also modify
# ordinary nouns ("that recording"), which is why they aren't here.
BACK_REFERENCE = ("this endpoint", "that endpoint", "the endpoint", "this action", "that action",
                  "this one", "that one", "this call", "that call", "same endpoint",
                  "the response", "the payload", "the request body", "the schema", "the fields",
                  "look like", "of it", "for it", "its ")
# Metadata an endpoint HAS. A short subjectless question about one of these can only be about the
# endpoint already in focus — there is nothing else in the conversation for it to attach to.
ENDPOINT_ATTRS = ("scope", "auth", "token", "permission", "credential", "rate limit", "parameter",
                  "param", "required", "optional", "response", "payload", "request body",
                  "schema", "header", "query string")
# Asks about a field NESTED inside the focus endpoint's schema ("what's inside `collection`").
# Paired with an exact field-name match below — never used alone, because these words also appear
# in ordinary searches ("endpoints under /users").
NESTING_PHRASES = ("inside", "within", "in the", "under", "nested", "sub-field", "subfield",
                   "sub field", "expand", "drill", "break down", "contains", "contain",
                   "made up of", "what is in", "what's in", "fields of", "elements of")

def _schema_field_names(method: str, path: str) -> set[str]:
    """Every field name at ANY depth in an endpoint's request/response schema. Used to tell a
    question about a nested field of the endpoint in focus ("what's inside collection") from a
    fresh search that happens to share a word. Derived from the same walker that renders the tree,
    so it inherits the cycle guard rather than re-implementing it."""
    info = ENDPOINT_SCHEMAS.get((method.upper(), path)) or {}
    names: set[str] = set()
    for key in ("response", "request"):
        lines, _ = _schema_tree(info.get(key) or {}, budget=200_000)
        for line in lines:
            label = line.strip().split(" (")[0].replace("[]", "")
            if label:
                names.add(label.lower())
    return names

def _is_followup(user_text: str, focus: "Endpoint | None" = None) -> bool:
    """True when a message that names no endpoint is asking about the one already in focus, so the
    REPL answers from `last_endpoint` instead of running a fresh (probably irrelevant) search.

    Two ways to qualify. An explicit back-reference ("payload for THIS endpoint"), or — the case
    that bit us — a short subjectless ATTRIBUTE question with no back-reference at all: "what scope
    is needed", asked right after settling on an endpoint. That used to fall through to RAG, which
    matched the word "scope" against endpoints taking a `scope` QUERY PARAM and answered about four
    unrelated endpoints.

    The attribute route is gated on an attribute noun rather than on mere subjectlessness: a tersely
    typed NEW search ("cancel an event") carries no attribute noun and must still reach discovery.
    The length cap and the plural-"endpoints" exclusion keep listing asks ("show me endpoints with a
    required param") out too. Fresh-discovery phrasing overrides both routes.

    A third route, when `focus` is given: a NESTING phrase plus a word that is an actual field name
    in the focus endpoint's schema ("what's inside `collection`"). Both conditions are required.
    Field names are ordinary words - `user`, `email`, `status` - so matching on the name alone would
    hijack "which endpoint returns a user email" away from discovery. Matching is on whole tokens,
    never substrings, for the same reason `_named_endpoint` is exact-only: a fuzzy hit must not
    masquerade as the user naming something."""
    lower = user_text.lower()
    if any(s in lower for s in FRESH_SEARCH):
        return False
    if any(p in lower for p in BACK_REFERENCE):
        return True
    if focus is not None and any(p in lower for p in NESTING_PHRASES):
        tokens = {t for t in re.split(r"[^a-z0-9_]+", lower) if t}
        if tokens & _schema_field_names(focus.method, focus.path):
            return True
    return (len(user_text.split()) <= 12 and "endpoints" not in lower
            and any(a in lower for a in ENDPOINT_ATTRS))

_VERB_ALTS = r"call|execute|send|run|hit|test|try|fire|invoke|submit"
_QUESTION_START = re.compile(
    r"^\W*(?:(?:ok|okay|so|and|but|hey|hi|well)\W+)*(?:how|what|what's|whats|why|which|when|where|who|"
    r"does|do i|do you|did|is|are|was|were|should|(?:can|could|would|may) (?:i|we)|explain|describe|"
    r"tell me|show|list)\b", re.I)
_CALL_COMMAND = re.compile(
    rf"\b(?:{_VERB_ALTS})\b\s*(?:$|[:.!]|(?:it|this|that|these|the|an?|now|again|out|my)\b)"
    r"|\bmake\s+(?:it|this|that|the|an?|my)\s+(?:\w+\s+){0,3}(?:call|request)\b"
    r"|\buse (?:this|that) endpoint\b|\blive call\b", re.I | re.M)
_GO_AHEAD = re.compile(
    r"^\W*(?:(?:yes|yep|yeah|ok|okay|sure|please|alright|great)\W+)*(?:please\s+)?"
    r"(?:(?:let's\s+)?do (?:it|that|this)|go ahead|go for it|proceed)\W*(?:please|now|then)?\W*$", re.I)
_WRITE_COMMAND = re.compile(
    r"^\W*(?:(?:please|now|ok|okay|yes|let's|i want to|i need to|i'd like to|i would like to|"
    r"(?:can|could|would) you)\W+)*"
    r"(?:create|add|schedule|register|update|change|modify|edit|set|replace|delete|remove|cancel|"
    r"upload|rename|move|copy|book|invite)\b", re.I | re.M)
_COMMAND_FILLER = set((
    "a an the it this that these those now please ok okay yes yep sure so then i want wanna to need "
    "would like can could you me my for with using and do make real live actual api endpoint request "
    "call calls execute send run hit test try fire invoke submit go ahead again out one just let lets "
    "s d ll there of on in is be use get post put patch delete head options").split())


def without_endpoint(text: str, endpoint: "Endpoint | None" = None) -> str:
    """`text` minus endpoint names (and a description pasted after one), leaving the user's words.
    `/test/runs` is not a request to test, and "Create folder" copied from a list is not a command."""
    if endpoint is not None and endpoint.description:
        text = re.sub(re.escape(endpoint.path) + r"[`*]*\s*[-—–:|]*\s*"
                      + re.escape(endpoint.description), endpoint.path, text, flags=re.I)
    return re.sub(r"(?:\b(?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\b[\s`*_]{1,4})?"
                  r"(?:https?://[^\s`]+|(?<![\w.])/[A-Za-z0-9_\-./{}#]+)", " ", text)


def _command_words(text: str, endpoint: "Endpoint | None" = None) -> str:
    """The instruction itself: values the user gave are removed, so a folder called "new test folder"
    can't read as a request to test something."""
    text = without_endpoint(text, endpoint)
    text = re.sub(r"\"[^\"\n]*\"|“[^”\n]*”|(?<!\w)'[^'\n]*'(?!\w)", " ", text)
    return re.sub(r"\b(?:named|called|titled|labell?ed|name\s*(?:is|=|:)|with (?:the )?(?:name|title))"
                  r"\b.*", " ", text, flags=re.I)


def wants_call(text: str, named: "Endpoint | None", focus: "Endpoint | None") -> bool:
    """True when the message is an instruction to make a request to an endpoint already identified.
    Questions never qualify: "how do I call this?" asks for an explanation."""
    if _QUESTION_START.search(text):
        return False
    words = _command_words(text, named or focus)
    if named is not None:
        return bool(re.search(rf"\b(?:{_VERB_ALTS})\b", words, re.I)
                    or _CALL_COMMAND.search(words)
                    or (named.method.upper() != "GET" and _WRITE_COMMAND.search(words)))
    if focus is None:
        return False
    if _GO_AHEAD.search(words):
        return True
    if not _CALL_COMMAND.search(words):
        return False
    # "call the endpoint that lists users" describes a different endpoint; "run it" doesn't.
    points_back = re.search(rf"\b(?:{_VERB_ALTS})\s+(?:it|this|that)\b(?!\s+(?:lists?|gets?|creates?))",
                            words, re.I)
    return bool(points_back) or not command_residue(words)


def is_bare_call_command(text: str) -> bool:
    """"test it" with nothing to say what `it` is."""
    words = _command_words(text)
    return (not _QUESTION_START.search(text)
            and bool(_CALL_COMMAND.search(words) or _GO_AHEAD.search(words))
            and not command_residue(words))


def command_residue(text: str) -> list[str]:
    """Words that carry meaning beyond the instruction itself."""
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _COMMAND_FILLER]


def format_example(e: Endpoint, query: str) -> str:
    """Return a grounded request/response example for endpoint `e` from its stored schema, honoring
    which DIRECTION the query asked about ("payload"/"send" -> request only, "response"/"returns" ->
    response only, otherwise both). If the spec has no schema for the asked direction (e.g. a GET has
    no request body), say so and point at the direction it DOES document. Shared by the named-endpoint
    example route and the anaphoric follow-up route, including the Streamlit UI."""
    lower = query.lower()
    ex = endpoint_examples(e.method, e.path)
    params = endpoint_params(e.method, e.path)
    want_req = any(k in lower for k in ("payload", "request body", "request", "send", "post body",
                                        "what to send", "param", "input", "query string"))
    want_resp = any(k in lower for k in ("response", "returns", "return", "comes back",
                                         "get back", "output", "result"))
    if want_req and not want_resp:
        show_req, show_resp = True, False
    elif want_resp and not want_req:
        show_req, show_resp = False, True
    else:
        show_req, show_resp = True, True
    # "request input" = parameters (query/path) OR a request body; a GET carries params, not a body.
    req_has = ex["request"] is not None or bool(params)
    if (show_req and req_has) or (show_resp and ex["response"] is not None):
        lines = ["From the onboarded spec's schema (no live call needed):", "",
                 f"{e.method} {e.path}"]
        if e.description:
            lines.append(f"Documented purpose: {e.description}")
        notes = (ENDPOINT_SCHEMAS.get((e.method.upper(), e.path)) or {}).get("notes")
        if notes:
            lines.append("Documented behavior: " + shorten_notes(notes, NOTES_BUDGET_SINGLE, True))
        if show_req and params:
            lines.append("parameters:")
            for p in params:
                lines.append(_param_line(p))   # same rendering the grounded prompts see
        if show_req and ex["request"] is not None:
            lines += ["request body (example):", "```json",
                      _truncate(json.dumps(ex["request"], indent=2), 4000, "example"), "```"]
        if show_resp and ex["response"] is not None:
            lines += ["response (example):", "```json",
                      _truncate(json.dumps(ex["response"], indent=2), 4000, "example"), "```"]
        return "\n".join(lines)
    want = ("request input" if show_req and not show_resp
            else "response schema" if show_resp and not show_req else "example/schema")
    lines = [f"The spec documents no {want} for {e.method} {e.path}."]
    other = ("response schema" if ex["response"] is not None
             else "request input" if (ex["request"] is not None or params) else None)
    if other:
        lines.append(f"It does document a {other}. Ask for that, or open the API Call tab "
                     "to make a live request.")
    else:
        lines.append("Use the API Call tab if you want to make a live request.")
    return "\n".join(lines)

def emit_example(e: Endpoint, query: str) -> None:
    """Terminal renderer for :func:`format_example`."""
    print(format_example(e, query))

def _object_properties(schema: dict, _depth: int = 0) -> dict:
    """The top-level property map of an object schema, merging allOf fragments and unwrapping the
    first oneOf/anyOf. Returns {} if the schema isn't object-shaped."""
    schema = _deref(schema)
    if not isinstance(schema, dict) or _depth > 5:
        return {}
    merged: dict = {}      # a schema can have its own properties AND fragments; keep both
    for sub in [*(schema.get("allOf") or []), *(schema.get("oneOf") or schema.get("anyOf") or [])[:1]]:
        merged.update(_object_properties(sub, _depth + 1))
    merged.update(schema.get("properties") or {})
    return merged

def _object_required(schema: dict, _depth: int = 0) -> list[str]:
    """Top-level required field names of an object schema, merging allOf and the first oneOf/anyOf
    (mirrors _object_properties). [] if the schema marks nothing required."""
    schema = _deref(schema)
    if not isinstance(schema, dict) or _depth > 5:
        return []
    req = list(schema.get("required") or [])
    for sub in schema.get("allOf") or []:
        req += _object_required(sub, _depth + 1)
    for key in ("oneOf", "anyOf"):
        if schema.get(key):
            req += _object_required(schema[key][0], _depth + 1)
    seen, out = set(), []
    for r in req:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out

def body_notes(schema: Any) -> list[dict[str, Any]]:
    """Every body field with the spec's own explanation of it, nested ones included
    (`parent.id`, `items[].price`). Read-only fields are left out: they can't be sent."""
    out: list[dict[str, Any]] = []

    def walk(node: Any, prefix: str, depth: int, needed: bool) -> None:
        required = set(_object_required(node))
        for name, raw in _object_properties(node).items():
            sub = _deref(raw) or {}
            if not isinstance(sub, dict) or sub.get("readOnly"):
                continue
            # The text often sits on the shared fragment (`allOf: [{$ref: ...}]`), not on the field.
            parts = [sub, *(_deref(p) or {} for k in ("allOf", "oneOf", "anyOf") for p in sub.get(k) or [])]
            first = lambda key: next((p[key] for p in parts if p.get(key) not in (None, "")), None)
            path, is_needed = f"{prefix}{name}", needed and name in required
            children = _object_properties(sub)
            kind = first("type") or ("object" if children else "")
            out.append({"field": path, "type": kind, "required": is_needed,
                        "note": _plain(str(first("description") or ""), 600),
                        "sample": None if kind in ("object", "array") else first("example"),
                        "choices": first("enum") or []})
            if depth < 4:
                if children:
                    walk(sub, f"{path}.", depth + 1, is_needed)
                elif kind == "array":
                    walk(sub.get("items") or {}, f"{path}[].", depth + 1, is_needed)

    walk(schema or {}, "", 0, True)
    return out


def describe_field(note: str = "", sample: Any = None, choices: Any = None) -> str:
    """The spec's note, choices and sample as one line, or "" when it documents none."""
    bits = [note if note.endswith((".", "!", "?")) else f"{note}."] if note else []
    if choices:
        bits.append("One of: " + ", ".join(f"`{c}`" for c in choices[:8]) + (", ..." if len(choices) > 8 else "."))
    if sample is not None:
        bits.append(f"Example: `{param_input_text(sample)}`.")
    return " ".join(bits)


def _coerce(val: str, t: str):
    """Coerce a user's string input to the JSON type the schema declares, so a request body carries
    a real int/number/bool rather than a quoted string. Falls back to the raw string on any mismatch."""
    try:
        if t == "integer":
            return int(val)
        if t == "number":
            return float(val)
        if t == "boolean":
            return val.strip().lower() in ("true", "1", "yes", "y")
    except ValueError:
        pass
    return val

def endpoint_scopes(method: str, path: str) -> list[str]:
    """OAuth scopes an endpoint requires (from the spec's `security`), or [] if none documented."""
    return (ENDPOINT_SCHEMAS.get((method.upper(), path)) or {}).get("scopes") or []

def endpoint_auth_schemes(method: str, path: str) -> list[str]:
    """Security scheme names an endpoint accepts (oauth2, personal_access_token, ...). Any ONE of
    them authenticates the call - OpenAPI treats the `security` array as alternatives. Useful when
    the spec names schemes but no granular scopes, where endpoint_scopes() alone returns []."""
    return (ENDPOINT_SCHEMAS.get((method.upper(), path)) or {}).get("auth_schemes") or []

def endpoint_params(method: str, path: str) -> list[dict]:
    """Path/query/header parameters an endpoint accepts (from the spec), or [] if none. This is the
    input GET endpoints take instead of a request body (page_size, from/to, filters, ...)."""
    return (ENDPOINT_SCHEMAS.get((method.upper(), path)) or {}).get("params") or []

def response_fields(method: str, path: str, limit: int = 20) -> list[str]:
    """Compact 'name (type)' list of an endpoint's top-level response fields — enough to ground the
    model on what a call actually returns, without dumping the (huge) full schema into context."""
    info = ENDPOINT_SCHEMAS.get((method.upper(), path)) or {}
    props = _object_properties(info.get("response") or {})
    out = []
    for name, sub in list(props.items())[:limit]:
        sub = _deref(sub) or {}   # a property can itself be a $ref; else every type reads as '?'
        t = sub.get("type") or ("object" if sub.get("properties") else "?")
        out.append(f"{name} ({t})")
    return out

def request_required(method: str, path: str) -> list[str] | None:
    """Top-level request-body fields the spec marks required. `None` means the endpoint takes no
    body at all — deliberately distinct from `[]` ("takes a body, but marks nothing required", very
    common in this spec). Collapsing the two would let the model report an absent body as
    'nothing is required', or invent requirements for one that documents none."""
    schema = (ENDPOINT_SCHEMAS.get((method.upper(), path)) or {}).get("request")
    return _object_required(schema) if schema else None

def _param_line(p: dict) -> str:
    """One fully-described parameter: name, location, type, whether it's required, the spec's own
    description and example. Every optional param says 'optional' out loud — encoding optional as
    the *absence* of a marker reads to a small model as 'listed, therefore needed'."""
    bits = [p["in"], p["type"] or "?", "required" if p["required"] else "optional"]
    if parameter_format(p):
        bits.append(f"format={parameter_format(p)}")
    if p.get("deprecated"):
        bits.append("DEPRECATED")
    if p.get("default") is not None:
        bits.append(f"default={p['default']}")
    if p.get("enum"):
        bits.append("one of: " + ", ".join(str(v) for v in p["enum"][:6]))
    # Constraints the server enforces; omitting them turns a documented 422 into a surprise.
    for k, v in (p.get("limits") or {}).items():
        bits.append(f"{k}={v}")
    if p.get("style") == "deepObject":
        bits.append(f"written as ?{p['name']}[key]=value")
    elif p.get("explode") is not None and str(p["type"]).startswith("array"):
        bits.append(f"repeat the param: ?{p['name']}=a&{p['name']}=b" if p["explode"]
                    else f"one value: ?{p['name']}=a{list_separator(p)}b")
    head = f"  - {p['name']} ({', '.join(bits)})"
    desc = f": {p['desc']}" if p.get("desc") else ""
    ex = f" [example: {p['example']}]" if p.get("example") is not None else ""
    return head + desc + ex

def endpoint_listing(
    endpoints,
    field_limit: int = 15,
    param_detail: bool = False,
    include_notes: bool = False,
    include_response_tree: bool = True,
    include_request_tree: bool = False,
) -> str:
    """One grounded block per endpoint: method, path, description, documented top-level response
    fields, parameters, required body fields and OAuth scopes — so the describe/discovery routes can
    answer 'what does it return' / 'is this required' / 'what scopes' from real spec data instead of
    the model inventing them. `param_detail` expands each parameter onto its own line with the
    spec's description and example; use it when the answer is about ONE endpoint, and leave it off
    for multi-endpoint listings where that much text would crowd the 8k context."""
    lines = []
    for e in endpoints:
        rf = response_fields(e.method, e.path, limit=field_limit)
        tail = f"  [response fields: {', '.join(rf)}]" if rf else ""
        # The flat line above is only the TOP level. Nested objects/arrays carry the fields users
        # actually ask about ("what's inside `collection`"), so the full tree goes in too — a
        # bigger budget when one endpoint is in focus, a tight per-endpoint one when several are.
        tree = (response_tree(e.method, e.path,
                              TREE_BUDGET_SINGLE if param_detail else TREE_BUDGET_MULTI)
                if include_response_tree else "")
        params = endpoint_params(e.method, e.path)
        pnames = [f"{p['name']} ({p['in']}, {'required' if p['required'] else 'optional'})"
                  for p in params]
        param_tail = f"  [params: {', '.join(pnames)}]" if pnames else ""
        info = ENDPOINT_SCHEMAS.get((e.method.upper(), e.path)) or {}
        br = request_required(e.method, e.path)
        ctype = info.get("content_type") or ""
        # A non-JSON body is a call-breaker the schema alone doesn't reveal: we render JSON examples
        # and send with `json=`, so an upload endpoint must say what it really expects.
        ctype_tail = (f" as {ctype}" if ctype and ctype != "application/json"
                      else "")
        mand = "mandatory" if info.get("body_required") else "optional"
        if br:
            body_tail = f"  [required body fields ({mand} body{ctype_tail}): {', '.join(br)}]"
        elif br is not None:
            body_tail = (f"  [request body: {mand}{ctype_tail}, but the spec marks no field "
                         f"required]")
        else:
            body_tail = "  [no request body]"
        if include_notes and not param_detail:      # elsewhere the full request shape lists them
            optional = [name for name in _object_properties(info.get("request") or {}) if name not in (br or [])]
            limit = provider.context_profile().get("optional_fields", 0)
            if optional and limit:
                more = f", and {len(optional) - limit} more not shown" if len(optional) > limit else ""
                body_tail += f"  [optional body fields: {', '.join(optional[:limit])}{more}]"
        if ctype and ctype != "application/json":
            body_tail += f"  [!] the body must be sent as {ctype}; plain JSON would be rejected"
        if info.get("deprecated"):
            body_tail = "  [!] DEPRECATED endpoint - the spec marks it for removal" + body_tail
        sc = endpoint_scopes(e.method, e.path)
        auth = endpoint_auth_schemes(e.method, e.path)
        how = auth_instructions(e.method, e.path)
        auth_tail = f"  [how to authenticate: {how}]" if how else ""
        if sc:
            scope_tail = f"  [oauth scopes: {', '.join(sc)}]{auth_tail}"
        elif auth:
            # Scheme names but no granular scopes - say which auth works rather than "none documented".
            scope_tail = (f"  [auth: {' or '.join(' + '.join(g) for g in auth_alternatives(e.method, e.path))} (the spec lists no granular OAuth scopes "
                          f"for this endpoint)]")
        else:
            scope_tail = ""
        lines.append(f"{e.method} {e.path} - {e.description}{tail}{param_tail}{body_tail}{scope_tail}")
        if tree:
            lines.append("full response shape (all nested levels):")
            lines.append(tree)
        if param_detail or include_request_tree:
            rtree = request_tree(
                e.method,
                e.path,
                TREE_BUDGET_SINGLE if param_detail else TREE_BUDGET_MULTI,
            )
            if rtree:
                lines.append("full request-body shape (all nested levels):")
                lines.append(rtree)
        if param_detail or include_notes:
            notes = (ENDPOINT_SCHEMAS.get((e.method.upper(), e.path)) or {}).get("notes")
            if notes:
                # Multi-candidate discovery needs operation semantics ("creates a new booking") but the
                # local model cannot afford several full prose blocks, so the budget follows the model.
                shown_notes = shorten_notes(
                    notes, NOTES_BUDGET_SINGLE if param_detail else NOTES_BUDGET_MULTI, param_detail)
                lines.append(f"notes from the docs: {shown_notes}")
            if params:
                lines.append("parameters:")
                lines.extend(_param_line(p) for p in params)
    return "\n".join(lines)

# "POST /scheduled_events", "**GET** `/users/me`", "POST https://api.calendly.com/invitees" - the
# forms a model actually writes an endpoint in. Method and path must be adjacent; prose like
# "use GET on the events endpoint" deliberately does not match.
_MENTION_RE = re.compile(
    r"\b(GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\b[\s`*_]{1,4}"
    r"((?:https?://[^\s`*)\],]+)?/[A-Za-z0-9_\-./{}#]*)"
)

def _norm_path(p: str, base_url: str = "") -> str:
    """A path in the form used for comparison: no host, no base path, parameter names collapsed
    ({uuid} and {id} are the same slot), no trailing slash or markdown punctuation."""
    p = (p or "").strip().strip("`*_\"'")
    if p.startswith("http"):
        parts = urlparse(p)
        p = parts.path + (f"#{parts.fragment}" if parts.fragment else "")
    if base_url:
        bp = urlparse(base_url).path.rstrip("/")
        if bp and p.startswith(bp):
            p = p[len(bp):]
    # Collapse templates BEFORE trimming punctuation: a path legitimately ends in '}', so stripping
    # first turns "/event_types/{id}" into "/event_types/{id" and it stops matching "{uuid}".
    p = re.sub(r"\{[^}]*\}", "{}", p)
    p = p.rstrip(".,;:!?)]`*_\"'#")
    return p.rstrip("/") or "/"

def _path_template_matches(template: str, candidate: str) -> bool:
    """True when a concrete candidate path fits a documented template path.

    `GET /event_types/123e...` is a real mention of `GET /event_types/{uuid}`. The output checker
    should flag invented endpoints, not legitimate examples where the model filled a path param.
    """
    template = _norm_path(template)
    candidate = _norm_path(candidate)
    if template == candidate:
        return True
    template, _, tfragment = template.partition("#")
    candidate, _, cfragment = candidate.partition("#")
    if tfragment != cfragment:      # `/shared_items#folders` is a different operation
        return False
    tparts = [s for s in template.strip("/").split("/") if s]
    cparts = [s for s in candidate.strip("/").split("/") if s]
    if len(tparts) != len(cparts):
        return False
    return all(
        t == c or (
            t == "{}"
            and (_looks_like_id(c) or bool(re.fullmatch(r"(?=.*\d)[A-Za-z0-9_-]{8,}", c)))
        )
        for t, c in zip(tparts, cparts)
    )

def verify_endpoint_mentions(answer: str, spec: "ApiSpec") -> str:
    """Check every endpoint the model NAMED against the spec, and report any that don't exist.

    The grounding prompts forbid inventing endpoints, and a 7B obeys that until it doesn't: given a
    candidate list containing `GET /scheduled_events`, it produced `POST /scheduled_events` - a
    textbook REST completion, inventing a verb because the collection existed - and then attached
    another endpoint's required body fields to it. Retrieval was correct; the model added a fact
    that was never in its context.

    So this is a deterministic check on the OUTPUT, the same shape as make_api_call's DOC_CORPUS
    guard but for prose: no prompt wording can talk it out of the answer, because it isn't asking
    the model. Returns a correction block, or "" when every mention is real."""
    real: dict[str, set[str]] = {}
    for e in spec.endpoints:
        real.setdefault(_norm_path(e.path), set()).add(e.method.upper())

    bad, seen = [], set()
    for method, raw in _MENTION_RE.findall(answer or ""):
        np = _norm_path(raw, spec.base_url or "")
        if np == "/" or (method.upper(), np) in seen:
            continue
        seen.add((method.upper(), np))
        matching_paths = [path for path in real if _path_template_matches(path, np)]
        methods = set().union(*(real[path] for path in matching_paths)) if matching_paths else None
        if methods is None or method.upper() not in methods:
            bad.append((method.upper(), np, methods))
    if not bad:
        return ""

    lines = ["  [!] grounding check: the answer above names endpoint(s) that are NOT in this spec."]
    for method, np, methods in bad:
        if methods:
            lines.append(f"      {method} {np} does not exist - the spec documents only "
                         f"{', '.join(sorted(methods))} on that path.")
        else:
            head = np.split("/")[1] if "/" in np.strip("/") + "/" else ""
            near = sorted({f"{m} {e.path}" for e in spec.endpoints
                           for m in [e.method.upper()]
                           if head and _norm_path(e.path).lstrip("/").startswith(head)})
            lines.append(f"      {method} {np} does not exist." +
                         (f" Real endpoints under /{head}: {', '.join(near[:6])}"
                          if near else " No endpoint with that path is documented."))
    lines.append("      Treat those parts of the answer as unreliable; the rest came from the spec.")
    return "\n".join(lines)

def grounded_answer_text(prompt: str, spec: "ApiSpec") -> tuple[str, str]:
    """Return a grounded answer and any endpoint-verification warning.

    Keeping this separate from terminal rendering lets the Streamlit UI use the exact same
    grounding check without redirecting stdout or scraping console text.
    """
    answer = ask_model(prompt)
    return answer, verify_endpoint_mentions(answer, spec)

def grounded_answer(prompt: str, spec: "ApiSpec") -> None:
    """Run a grounded prompt and print the answer, then verify the endpoints it named. Every
    spec-answering route goes through here so the check can't be forgotten at one of them."""
    answer, warning = grounded_answer_text(prompt, spec)
    print(answer)
    if warning:
        print(warning)

def parse_openapi(spec_source: str) -> ApiSpec:
    """Deterministically turn an OpenAPI/Swagger spec into an ApiSpec. No LLM involved.
    `spec_source` is an http(s) URL or a local file path (JSON or YAML). Side effect: repopulates
    ENDPOINT_SCHEMAS with each endpoint's request/response schema for on-demand example synthesis."""
    global _SPEC_ROOT
    spec = _load_spec(spec_source)
    ENDPOINT_SCHEMAS.clear()
    _normalise_schemas(spec)
    _SPEC_ROOT = spec if isinstance(spec, dict) else {}   # must be set before any _deref() below

    # base_url — OpenAPI 3 uses servers[]; Swagger 2 uses host + basePath
    servers = spec.get("servers")
    if servers:
        # Fills in documented defaults. A blank without one stays visible, so the user is asked for it.
        resolved, template = _server_url(servers, spec_source)
        base_url = resolved or template
    else:
        host, base_path = spec.get("host", ""), spec.get("basePath", "")
        scheme = (spec.get("schemes") or ["https"])[0]
        base_url = f"{scheme}://{host}{base_path}" if host else ""

    # servers[].url may be relative (e.g. "/api/v3") — resolve against the spec's own URL.
    # Only meaningful when the spec came from a URL; a local file has no host to resolve against.
    if base_url and not base_url.startswith("http") and spec_source.startswith(("http://", "https://")):
        base_url = urljoin(spec_source, base_url)

    # auth — securitySchemes (3.0) or securityDefinitions (2.0). Keep WHERE the credential goes,
    # not just the type: "apiKey" alone can't be sent, "apiKey in header api_key" can.
    global AUTH_SCHEMES
    AUTH_SCHEMES = _parse_security_schemes(spec)
    described = []
    for name, s in AUTH_SCHEMES.items():
        label = s["scheme"] or s["type"] or name
        if s["type"] == "apiKey" and s["in"] and s["param"]:
            label = f"apiKey in {s['in']} '{s['param']}'"
        described.append(label)
    auth_method = ", ".join(dict.fromkeys(described)) or "None documented"

    # endpoints — paths -> {method: operation}
    HTTP = {"get", "post", "put", "patch", "delete", "head", "options"}
    endpoints = []
    for path, ops in spec.get("paths", {}).items():
        # Path-level parameters apply to every operation on the path; merge them with each op's own.
        shared = ops.get("parameters") if isinstance(ops, dict) else None
        for method, op in ops.items():
            if method.lower() not in HTTP or not isinstance(op, dict):
                continue   # skip 'parameters', '$ref', etc. at path level
            desc = (op.get("summary") or op.get("description") or "").strip()
            endpoints.append(Endpoint(method=method.upper(), path=path, description=desc))
            # When a spec has BOTH, `summary` is the one-liner and `description` is where the real
            # constraints live ("date range can be no greater than 1 week", "does not support
            # keyset pagination"). Endpoint.description keeps the one-liner - it feeds listings and
            # the RAG index, where prose would bloat both - and the prose is kept here for
            # single-endpoint answers.
            prose = (op.get("description") or "").strip()
            # Kept (almost) whole: every cut happens when it is shown, where it can be announced.
            notes = _plain(prose, 20_000) if prose and prose != desc else ""
            params, seen = [], set()
            for p in _params_list(shared) + _params_list(op.get("parameters")):
                key = (p["name"], p["in"])
                if key not in seen:
                    seen.add(key)
                    params.append(p)
            scopes, auth_schemes = _op_security(op, spec.get("security"))
            requirements, auth_optional = _auth_requirements(op, spec.get("security"))
            _mark_credential_params(params, auth_schemes)
            # Server override, operation level first, then path-item level (OpenAPI allows both).
            op_server, op_server_template = _server_url(
                op.get("servers") or (ops.get("servers") if isinstance(ops, dict) else None),
                spec_source,
            )
            media = _request_media_type(op)
            if not media and _op_request_schema(op) is not None:
                # Swagger 2.0 falls back to the document-level `consumes`
                doc_consumes = spec.get("consumes") or []
                media = _preferred_media(dict.fromkeys(doc_consumes))
            request = _op_request_schema(op)
            if request is None and media and op.get("requestBody") and method.lower() not in ("get", "head"):
                request = {}        # a body is documented, its fields aren't: say so, not "no body"
            ENDPOINT_SCHEMAS[(method.upper(), path)] = {
                "request": request,
                "response": _op_response_schema(op),
                "scopes": scopes,
                "auth_schemes": auth_schemes,
                "auth_requirements": requirements,
                "auth_optional": auth_optional,
                # Per-operation host. Empty means "use the spec's base_url"; a template means the
                # host is only knowable at runtime, and the call must be refused, not guessed.
                "server": op_server,
                "server_template": op_server_template,
                # An explicit empty security array means this operation is intentionally public,
                # even when the rest of the API has document-level authentication.
                "security_explicit_none": op.get("security") == [],
                "params": params,
                "param_any_of": _parameter_any_of_groups(prose, params),
                "notes": notes,
                "content_type": media,
                # Per-field form rules (`deepObject`, `explode`, a part's own content type).
                "encoding": (((_deref(op.get("requestBody") or {}) or {}).get("content") or {})
                             .get(media) or {}).get("encoding") or {},
                "deprecated": bool(op.get("deprecated", False)),
                # Whether the body itself is mandatory, as opposed to which FIELDS in it are.
                # A body can be required while marking no field required, and vice versa.
                "body_required": bool((_deref(op.get("requestBody") or {}) or {}).get("required")
                                      or any((_deref(p) or {}).get("in") in ("body", "formData")
                                             and (_deref(p) or {}).get("required")
                                             for p in (op.get("parameters") or []))),
            }

    return ApiSpec(base_url=base_url, auth_method=auth_method, endpoints=endpoints)

def _ref_audit(root) -> Counter:
    """Classify every `$ref` in the spec document: resolved / broken / remote. Cheap single walk of
    the raw document — no schema synthesis — so it can run at onboard time."""
    tally = Counter()
    stack = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str):
                if not ref.startswith("#/"):
                    tally["remote"] += 1
                elif _deref({"$ref": ref}) == {}:
                    tally["broken"] += 1
                else:
                    tally["resolved"] += 1
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return tally

def spec_coverage(spec: ApiSpec) -> str:
    """Report what the parse actually YIELDED, not just that it succeeded.

    This exists because every extraction bug this project has hit failed *silently*: unresolved
    $refs render as empty objects, $ref parameters get skipped, scopes documented in prose come back
    as []. Nothing raises - the agent just describes a smaller, emptier API than the real one, and
    you only find out several turns later when an answer is confidently wrong. A count printed at
    onboard time makes an anomalous zero visible immediately, and the hints name the usual cause."""
    n = len(spec.endpoints)
    if not n:
        return "  (no endpoints parsed)"
    have = lambda f: sum(1 for e in spec.endpoints if f(e))
    scoped = have(lambda e: endpoint_scopes(e.method, e.path))
    authed = have(lambda e: endpoint_scopes(e.method, e.path) or endpoint_auth_schemes(e.method, e.path))
    parms = have(lambda e: endpoint_params(e.method, e.path))
    resp = have(lambda e: (ENDPOINT_SCHEMAS.get((e.method, e.path)) or {}).get("response"))
    body = have(lambda e: (ENDPOINT_SCHEMAS.get((e.method, e.path)) or {}).get("request"))
    refs = _ref_audit(_SPEC_ROOT)

    scraped = SPEC_PROVENANCE == "scraped"
    lines = [f"  endpoints        {n}" + ("   (scraped from prose - see below)" if scraped else ""),
             f"  auth documented  {authed}/{n}   (granular scopes: {scoped}/{n})",
             f"  parameters       {parms}/{n}",
             f"  request schema   {body}/{n}",
             f"  response schema  {resp}/{n}"]
    if not scraped:   # a scraped spec has no document behind it, so a $ref tally of all zeros is
        lines.append(f"  $refs            {refs['resolved']} resolved, {refs['broken']} broken, "
                     f"{refs['remote']} remote (not followed)")   # vacuous, not reassuring
    warn = []
    if scraped:
        # The zeros above are STRUCTURAL on this path, not a parser gap - saying "the parser may not
        # recognise this prose" would send you hunting for a bug that isn't there, and worse, implies
        # the endpoints themselves are solid and merely under-annotated. They aren't: they're an LLM's
        # reading of a page, with nothing to check them against.
        warn.append("SCRAPED, NOT PARSED - no machine-readable spec was found, so these endpoints "
                    "are an LLM's reading of prose. The scrape path does not extract params, "
                    "schemas or scopes at all, so the zeros above are expected and say nothing "
                    "about coverage. Nothing here is corroborated by a spec document - treat every "
                    "endpoint as a claim to verify before calling it.")
    if not authed and not scraped:
        warn.append("no auth/scopes found - the spec may document them in prose this parser "
                    "doesn't recognise (see _doc_scopes)")
    if not resp and not scraped:
        warn.append("no response schemas - answers about return values will be thin")
    if refs["broken"]:
        warn.append(f"{refs['broken']} $ref(s) point at nothing - those schemas render empty")
    if refs["remote"]:
        warn.append(f"{refs['remote']} $ref(s) point at another file - not followed, so those "
                    "schemas render empty")
    for w in warn:   # wrap — the scraped-spec warning is the most important line in the report and
        wrapped = textwrap.wrap(w, 84)   # must not scroll off the right edge of a terminal
        lines.append(f"  [!] {wrapped[0]}")
        lines += [f"      {cont}" for cont in wrapped[1:]]
    return "\n".join(lines)

def _is_openapi(source: str) -> bool:
    """True if `source` (URL or local file) resolves to a parseable OpenAPI/Swagger spec."""
    try:
        data = _load_spec(source)
    except (requests.RequestException, ValueError, OSError, yaml.YAMLError):
        return False
    return isinstance(data, dict) and ("openapi" in data or "swagger" in data)

def _spec_ancestors(url: str) -> list[str]:
    """Candidate spec URLs formed by truncating `url` at a spec-file segment that has more path
    hanging off it. Doc portals export a PIECE of a spec by appending a pointer to the spec's own
    path - Stoplight's model export is
    `.../calendly-api/openapi.yaml/components/schemas/Event?snapshotType=model`, which serves a bare
    JSON-Schema fragment: no `paths:`, no HTTP verbs, nothing callable. Truncating at `openapi.yaml`
    yields the real 47-path Calendly document. Purely structural, so it covers any portal using the
    same shape, and every candidate is still validated by `_is_openapi` before it's used."""
    parts = urlparse(url)
    segs = parts.path.split("/")
    out = []
    for i, seg in enumerate(segs[:-1]):                       # :-1 — a trailing spec file is not a
        if seg.lower().endswith((".json", ".yaml", ".yml")):  # fragment URL, step 0 already tried it
            trimmed = parts._replace(path="/".join(segs[:i + 1]), query="", fragment="")
            out.append(urlunparse(trimmed))
    return list(reversed(out))                                # innermost (most specific) spec first

def find_openapi_spec(
    docs_url: str,
    progress: Callable[[int, str], None] | None = None,
) -> str | None:
    """Locate an OpenAPI/Swagger spec for a docs site. Returns its URL, or None."""
    report = progress or (lambda _percent, _message: None)
    # 0. The URL itself might already be a spec
    report(10, "Checking whether the supplied source is an OpenAPI document")
    if _is_openapi(docs_url):
        report(55, "The supplied source is a valid OpenAPI document")
        return docs_url

    # 0.5. ...or it may point INTO one (a portal's "export this model" link). Walk up to the spec.
    ancestors = _spec_ancestors(docs_url)
    for index, ancestor in enumerate(ancestors):
        report(15 + int(15 * (index + 1) / max(len(ancestors), 1)),
               "Checking whether the source points inside an OpenAPI document")
        if _is_openapi(ancestor):
            print(f"[ok] That URL points into a spec, not at an endpoint reference - walked up to it.")
            report(55, "Found the parent OpenAPI document")
            return ancestor

    # 1. Links on the docs page that look like a spec
    report(32, "Inspecting documentation links for an OpenAPI document")
    try:
        _, links = fetch_text(docs_url)
    except requests.RequestException:
        links = []
    candidates = [l for l in links
                  if l.lower().endswith((".json", ".yaml", ".yml"))
                  or "openapi" in l.lower() or "swagger" in l.lower()]

    # 2. Common well-known locations on the host
    root = f"{urlparse(docs_url).scheme}://{urlparse(docs_url).netloc}"
    well_known = ["/openapi.json", "/swagger.json", "/v3/api-docs",
                  "/api-docs", "/.well-known/openapi.json"]
    candidates += [root + p for p in well_known]

    # 3. First candidate that actually parses as a spec wins
    candidates = list(dict.fromkeys(candidates))  # dedupe, keep order
    for index, url in enumerate(candidates):
        report(35 + int(20 * (index + 1) / max(len(candidates), 1)),
               f"Validating OpenAPI candidate {index + 1} of {len(candidates)}")
        if _is_openapi(url):
            report(55, "Found a valid OpenAPI document")
            return url
    report(55, "No machine-readable OpenAPI document was found")
    return None

def onboard(
    url: str,
    progress: Callable[[int, str], None] | None = None,
) -> ApiSpec:
    """OpenAPI-first: clean parse if a spec exists, else fall back to the scraper."""
    global _SPEC_ROOT, SPEC_PROVENANCE
    report = progress or (lambda _percent, _message: None)
    report(2, "Starting API onboarding")
    ENDPOINT_SCHEMAS.clear()   # drop any previous spec's schemas; parse_openapi repopulates
    _SPEC_ROOT = {}            # ...and its $ref root, so a scraped fallback can't audit stale refs
    SPEC_PROVENANCE = ""
    spec_url = find_openapi_spec(url, progress=report)
    if spec_url:
        print(f"[ok] Found OpenAPI spec: {spec_url} - using clean parse.")
        SPEC_PROVENANCE = "openapi"
        report(65, "Parsing paths, authentication, parameters, and schemas")
        spec = parse_openapi(spec_url)
        report(92, f"Parsed {len(spec.endpoints)} documented endpoints")
        report(100, "Onboarding complete")
        return spec
    print("[--] No OpenAPI spec found - falling back to doc scraping.")
    SPEC_PROVENANCE = "scraped"
    report(62, "Crawling documentation pages")
    pages = crawl(url)
    report(78, f"Read {len(pages)} documentation page(s)")
    report(84, "Extracting endpoints from documented method/path evidence")
    try:
        spec = extract_from_pages(pages)
    except provider.BackendSwitched as switched:
        print(f"[!] {switched}")
        report(84, "Model changed; extracting again with the local model")
        spec = extract_from_pages(pages)     # re-chunked for the smaller context
    report(96, f"Extracted {len(spec.endpoints)} endpoint claim(s) from prose")
    report(100, "Onboarding complete")
    return spec

def _onboard_target(text: str) -> str | None:
    """Deterministic routing: return an onboarding source (URL or local spec path) if the input
    contains one, else None. Purely structural — a token either matches a rule or it doesn't:
      - starts with http:// / https:// / file://           -> that token
      - ends with .json/.yaml/.yml AND contains a path sep  -> that token (a local/remote path,
        not a bare word like 'response.json' sitting in prose)"""
    for tok in text.split():
        t = tok.strip("\"'").rstrip(".,);")   # trailing prose punctuation only — keep leading ./ ../
        if t.startswith(("http://", "https://", "file://")):
            return t
        if (t.lower().endswith((".json", ".yaml", ".yml"))
                and ("/" in t or "\\" in t or re.match(r"[A-Za-z]:", t))):
            return t
    return None

def _points_into_loaded_api(target: str, spec: "ApiSpec | None") -> bool:
    """True if `target` is a URL under the already-loaded spec's base_url — i.e. a reference to an
    existing endpoint (as in 'how does calling https://api.zoom.us/v2/... work'), NOT a new spec to
    onboard. Guards against a question that merely mentions an endpoint URL re-triggering onboarding."""
    base = (spec.base_url or "").rstrip("/") if spec else ""
    return bool(base) and target.rstrip("/").startswith(base)

def _spec_summary(spec: ApiSpec, show: int = 10) -> str:
    """A compact, scroll-friendly view of a spec: base/auth + the first `show` endpoints,
    with an 'and N more' pointer instead of dumping hundreds of lines."""
    lines = [
        f"base_url:  {spec.base_url or '(none found)'}",
        f"auth:      {spec.auth_method or '(none)'}",
        f"endpoints: {len(spec.endpoints)} found"
        + (f" - showing first {min(show, len(spec.endpoints))}:" if spec.endpoints else ""),
    ]
    for ep in spec.endpoints[:show]:
        lines.append(f"  {ep.method:<6} {ep.path}")
    extra = len(spec.endpoints) - show
    if extra > 0:
        lines.append(f"  ... and {extra} more. Type 'extract' to dump the full spec.")
    return "\n".join(lines)

# Enumerate-the-spec requests ("show me the next 10 endpoints", "list all endpoints", "endpoints
# 20-40") — a STRUCTURAL page through the list, NOT a capability search. Kept deliberately narrow so
# a discovery ask ("show me the endpoint that creates a meeting") does NOT match and still hits RAG:
# the list/show branch must END right at "endpoints", so a trailing capability clause ("...that
# creates X") fails to match.
_LIST_RE = re.compile(
    r"\b(?:list|show|see|display|view|give\s+me|what\s+are)\b"
    r"(?:\s+(?:me|all|the|of|other|remaining|rest|available|first|last|\d+))*"
    r"\s+endpoints?\b\s*[?.!]*\s*$"
    r"|\b(?:next|more|other|remaining|another|additional|rest\s+of\s+the)\b(?:\s+\d+)?\s+endpoints?\b"
    r"|\bendpoints?\s+\d+\s*(?:-|to|through)\s*\d+\b",
    re.I)

def _listing_request(text: str, total: int, cursor: int) -> "tuple[int, int] | None":
    """If `text` asks to ENUMERATE the spec's endpoints (not discover one by capability), return the
    (start, end) slice to show; else None. Handles 'next N', 'more', 'first N', 'all', 'endpoints
    20-40'. Discovery asks return None -> they fall through to RAG."""
    if not _LIST_RE.search(text):
        return None
    rng = re.search(r"endpoints?\s+(\d+)\s*(?:-|to|through)\s*(\d+)", text, re.I)
    if rng:
        return (max(0, int(rng.group(1)) - 1), min(total, int(rng.group(2))))
    if re.search(r"\ball\b", text, re.I):
        return (0, total)
    num = re.search(r"\b(\d+)\b", text)
    count = int(num.group(1)) if num else 10
    if re.search(r"\b(next|more|other|remaining|another|additional|rest)\b", text, re.I):
        return (cursor, min(total, cursor + count))
    return (0, min(total, count))        # "first N" / bare "list [the] endpoints" -> from the top

# Verb -> HTTP method(s) for CRUD-style natural language ("update a meeting" -> PATCH/PUT). REST puts
# the verb in the METHOD, not the path, so segment matching alone can't tell create/read/update/delete
# apart; this lets us disambiguate endpoints that share a path and break otherwise-tied keyword scores.
_VERB_METHODS = {
    "create": ["POST"], "add": ["POST"], "new": ["POST"], "schedule": ["POST"], "register": ["POST"],
    "update": ["PATCH", "PUT"], "change": ["PATCH", "PUT"], "modify": ["PATCH", "PUT"],
    "edit": ["PATCH", "PUT"], "set": ["PATCH", "PUT"], "replace": ["PUT"],
    "delete": ["DELETE"], "remove": ["DELETE"], "cancel": ["DELETE"],
    "get": ["GET"], "list": ["GET"], "show": ["GET"], "fetch": ["GET"], "retrieve": ["GET"],
    "read": ["GET"], "view": ["GET"],
}
_CRUD_METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE")

def _query_methods(query: str) -> tuple[list[str], bool]:
    """Infer the HTTP method(s) a query implies. Returns (methods, explicit): `explicit` is True when
    the user literally typed a method token (GET/POST/...), which callers may HARD-filter on; a
    verb-implied method (from _VERB_METHODS) is only a soft hint and must not hard-exclude."""
    q = query.lower()
    explicit = [m for m in _CRUD_METHODS if re.search(rf"\b{m.lower()}\b", q)]
    if explicit:
        return explicit, True
    implied: list[str] = []
    for verb, methods in _VERB_METHODS.items():
        if re.search(rf"\b{verb}\b", q):
            implied += [m for m in methods if m not in implied]
    return implied, False

def _exact_path_matches(spec: ApiSpec, query: str) -> list[Endpoint]:
    """Endpoints whose path the user literally TYPED, narrowed by any named/implied method and to the
    most specific path. [] if no path was named. This is the high-confidence 'the user named THIS
    endpoint' signal, shared by _find_endpoints and _named_endpoint so a fuzzy keyword hit can never
    masquerade as an explicit name (which would wrongly pre-empt semantic discovery)."""
    q = query.lower()
    # Exact path named in the text, e.g. "GET /meetings/{meetingId}/recordings/analytics_summary".
    exact = [e for e in spec.endpoints if e.path.lower() in q]
    if not exact:
        return []
    methods, explicit = _query_methods(query)
    if methods:
        preferred = [e for e in exact if e.method.upper() in methods]
        if preferred:
            exact = preferred          # "patch /meetings/{id}" -> the PATCH, not the GET on that path
        elif explicit:
            return []                  # a method was typed but no matched endpoint has it: not confident
    # Keep only the most specific: drop any matched path that is a prefix of another matched one
    # (naming the long path also substring-matches its parents).
    matched = {e.path.lower() for e in exact}
    specific = [e for e in exact if not any(
        other != e.path.lower() and other.startswith((e.path.lower().rstrip("/") + "/", e.path.lower() + "#"))
        for other in matched)]
    specific.sort(key=lambda e: len(e.path), reverse=True)
    return specific or exact

def _find_endpoints(spec: ApiSpec, query: str, limit: int = 5) -> list[Endpoint]:
    """Look up endpoints in an onboarded spec by the user's text. Deterministic — the source of
    truth is last_spec (all endpoints), NOT the model's context (which only saw the capped 40)."""
    # 1. An exact path named in the text (optionally disambiguated by method) wins outright.
    exact = _exact_path_matches(spec, query)
    if exact:
        return exact[:limit]
    # 2. Otherwise score by significant path segments (ignore {params} and version noise), matching
    #    on substrings so "recording"/"analytics" hit "recordings"/"analytics_summary". A method the
    #    text implies (create->POST, "update"->PATCH/PUT) boosts matching endpoints so the CRUD verb —
    #    which lives in the method, not the path — breaks otherwise-tied segment scores.
    q = query.lower()
    methods, _ = _query_methods(query)
    qwords = [w for w in re.findall(r"[a-z_]+", q) if len(w) >= 4]
    def sig(path: str) -> list[str]:
        return [s.lower() for s in path.split("/")
                if s and not s.startswith("{") and s.lower() not in SKIP_SEGMENTS]
    scored = []
    for e in spec.endpoints:
        segs = sig(e.path)
        score = sum(1 for w in qwords if any(w in s or s in w for s in segs))
        if score and methods and e.method.upper() in methods:
            score += 2                 # method match breaks segment ties toward the right CRUD verb
        if score:
            # Tiebreak on specificity: among equal scores prefer the MORE GENERAL path (fewer
            # significant segments), so "update a meeting" ranks PATCH /meetings/{id} above a deep
            # PATCH /meetings/{id}/recordings/registrants/questions that also happens to match.
            scored.append((score, -len(segs), e))
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [e for _, _, e in scored[:limit]]

def _named_endpoint(spec: ApiSpec, query: str) -> "Endpoint | None":
    """The single endpoint the user explicitly NAMED by path, or None — never a fuzzy keyword guess.
    Routing uses this (not _find_endpoints) to decide 'did the user point at a specific endpoint?',
    so a query that merely mentions a common word ('meeting') doesn't hijack the describe route and
    pre-empt semantic discovery."""
    matches = _exact_path_matches(spec, query)
    return matches[0] if matches else None

def _print_step(msg) -> None:
    """Render one streamed agent step as a progress line."""
    for tc in getattr(msg, "tool_calls", None) or []:
        args = ", ".join(f"{k}={v!r}" for k, v in (tc.get("args") or {}).items())
        print(f"  -> {tc['name']}({args})")
    if getattr(msg, "type", None) == "tool":
        first = (msg.content or "").splitlines()[0] if msg.content else ""
        print(f"  <- {msg.name}: {first[:120]}")

TURN_STEP_LIMIT = 25     # model calls + tool runs in one terminal turn; LangGraph's own is ~10,000


def run_turn(payload, config):
    """Stream the agent (the LangGraph way) so each tool step prints as live progress instead
    of the terminal sitting silent. Returns (final_state, pending_interrupts).

    If DeepSeek fails, the step that failed is retried once and then moved to Ollama. Resuming with
    `None` continues from the last checkpoint, so a tool that already ran is never run twice."""
    print("  -> thinking...")
    pending: list = []
    retried = False
    config = {**config, "recursion_limit": TURN_STEP_LIMIT}
    stopped = (f"The agent reached its limit of {TURN_STEP_LIMIT} steps for one message, so it stopped. "
               "Ask for one smaller thing at a time.")
    while True:
        try:
            for update in agent.stream(payload, config, stream_mode="updates"):
                if "__interrupt__" in update:
                    pending += update["__interrupt__"]
                    continue
                for _node, data in update.items():
                    if isinstance(data, dict):
                        for m in data.get("messages", []):
                            _print_step(m)
            state = agent.get_state(config).values
            last = str(state["messages"][-1].content) if state.get("messages") else ""
            if last.startswith("Sorry, need more steps"):       # LangGraph's own wording
                print(f"  [!] {stopped}")
            return state, pending
        except GraphRecursionError as exc:
            raise RuntimeError(stopped) from exc
        except Exception as exc:
            if provider.PROVIDER_STATUS["active"] != "deepseek" and provider.is_timeout(exc):
                raise provider.answer_timeout() from exc
            kind = provider.failure_kind(exc)
            if provider.PROVIDER_STATUS["active"] != "deepseek" or kind == "request":
                raise
            payload = None
            if kind == "transient" and not retried:
                retried = True
                time.sleep(1)
                continue
            provider.downgrade(exc)
            _bind_llm()
            print(provider.status_banner())


def answer_interrupts(pending: list) -> dict:
    """Ask the user about each paused tool call: confirm a request, or supply a credential. Anything
    but an explicit yes means no. Returns {interrupt id: answer} so parallel calls can't be mixed up."""
    answers = {}
    for item in pending:
        ask = item.value
        try:
            if ask["kind"] == "confirm":
                print("\n  The agent wants to send this real request:")
                print(textwrap.indent(ask["preview"], "     "))
                answers[item.id] = input("  Send it? (y/N): ").strip().lower() in ("y", "yes")
                if not answers[item.id]:
                    print("  (not sent)")
            else:
                token = getpass.getpass(f"Provide token for {ask['host']} (blank to cancel): ")
                answers[item.id] = token.strip() or "__CANCEL__"
        except (KeyboardInterrupt, EOFError):
            # RESOLVE the pending call rather than abandoning it: a tool call with no result wedges
            # the thread, and every later turn fails with INVALID_CHAT_HISTORY.
            print("\n(cancelled)")
            answers[item.id] = False if ask["kind"] == "confirm" else "__CANCEL__"
    return answers


def _read_file_part(prompt: str) -> FilePart | None:
    path = input(prompt).strip().strip("\"'")
    if not path:
        return None
    import mimetypes
    with open(path, "rb") as f:
        data = f.read()
    return FilePart(os.path.basename(path), data,
                    mimetypes.guess_type(path)[0] or "application/octet-stream")


def _collect_body(info: dict) -> tuple[Any, dict[str, list[FilePart]]] | None:
    """Ask for each required body field, then optional ones as JSON. None means cancelled. A sample is
    only ever shown: it is never sent in place of a value the user didn't give."""
    schema = info["request"]
    mode = body_mode(info.get("content_type") or "", schema)
    files: dict[str, list[FilePart]] = {}
    try:
        if mode == "raw":
            part = _read_file_part("     file to send (path): ")
            if part is None:
                print("     (no file - call cancelled)")
                return None
            return None, {"file": [part]}
        wanted_files = file_fields(schema) if mode == "multipart" else {}
        required = _object_required(schema)
        for fname in wanted_files:
            part = _read_file_part(f"     {fname} (file path, "
                                   f"{'required' if fname in required else 'optional'}): ")
            if part:
                files[fname] = [part]
            elif fname in required:
                print("     (that one is required - call cancelled)")
                return None
    except OSError as ex:
        print(f"     (can't read that file: {ex} - call cancelled)")
        return None

    props = {k: _deref(v) or {} for k, v in _object_properties(schema).items()
             if k not in wanted_files}
    if not props:      # an array or free-form body has no named fields to ask for one at a time
        if files:
            return {}, files
        print(f"     sample body: {json.dumps(_example_from_schema(schema))}")
        raw = input("     paste the JSON body (Enter for none): ").strip()
        try:
            return (json.loads(raw) if raw else None), files
        except json.JSONDecodeError as ex:
            print(f"     (invalid JSON: {ex} - call cancelled)")
            return None
    body = {}
    notes = body_notes(schema)
    for fname in (name for name in required if name in props):
        for item in notes:
            about = describe_field(item["note"], item["sample"], item["choices"])
            if about and (item["field"] == fname
                          or (item["required"] and item["field"].startswith((f"{fname}.", f"{fname}[].")))):
                print(f"     ({item['field']}: {about})")
        sub = props[fname]
        t = sub.get("type") or ("object" if _object_properties(sub) else "?")
        nested = t in ("object", "array")
        if nested:
            print(f"     {fname} (required, {t}) - sample only: {json.dumps(_example_from_schema(sub))}")
        val = input(f"     {'paste JSON for ' if nested else ''}{fname} (required, {t}): ").strip()
        if not val:
            print("     (that one is required - call cancelled)")
            return None
        try:
            body[fname] = json.loads(val) if nested else _coerce(val, t)
        except json.JSONDecodeError as ex:
            print(f"     (invalid JSON: {ex} - call cancelled)")
            return None
    optional = [k for k in props if k not in required]
    if optional:
        print(f"     optional fields available: {', '.join(optional[:20])}"
              + (" ..." if len(optional) > 20 else ""))
        raw = input('     paste a JSON object of optional fields to add (e.g. {"start_time": "..."}), '
                    "or Enter for none: ").strip()
        if raw:
            try:
                body.update(json.loads(raw))
            except (json.JSONDecodeError, TypeError, ValueError) as ex:
                print(f"     (not a JSON object: {ex} - call cancelled)")
                return None
    return (body or None), files


_ADDRESSES: dict[str, str] = {}      # incomplete address in a spec -> the real one the user gave


def run_grounded_call(e: Endpoint, base_url: str) -> None:
    """Execute a REAL call to endpoint `e`, collecting every value from the USER, never the model.
    The model's only job was picking the endpoint; here Python asks for each required input (path +
    query params, then required body fields), lets the user add optional body fields as JSON, shows
    the fully assembled request, and fires only on explicit confirmation. This is the grounding
    guarantee for writes - the agent can't invent a meetingId or a required field, because it never
    supplies one. (Cancel any prompt with a blank line.)"""
    print(f"  -> preparing a real call to {e.method} {e.path}. I'll ask for the required values.")
    info = ENDPOINT_SCHEMAS.get((e.method.upper(), e.path)) or {}

    # 0. Where it goes, before asking for anything. Some APIs host uploads, downloads and OAuth on
    #    different hosts than the main base URL, and the credential prompt must name the real one.
    try:
        call_base = endpoint_base_url(e.method, e.path, base_url)
    except ValueError as exc:
        print(f"  ({exc}; cancelling)")
        return
    if not call_base:
        print("  (no base_url on this spec - can't build an absolute URL; cancelling)")
        return
    if incomplete_address(call_base):
        typed = _ADDRESSES.get(call_base) or input(
            f"     The spec gives an incomplete address ({call_base}). Your API's full address "
            "(https://...): ").strip().rstrip("/")
        if incomplete_address(typed):
            print("     (that isn't a complete address - call cancelled)")
            return
        _ADDRESSES[call_base] = call_base = typed
    elif call_base.rstrip("/") != (base_url or "").rstrip("/"):
        print(f"  [note] this endpoint is served from {call_base}, not the spec's {base_url}.")
    ctype = info.get("content_type") or ""
    if info.get("request") and not body_mode(ctype, info["request"]):
        print(f"  [!] this endpoint expects {ctype}, which this flow can't send. Cancelling.")
        return

    params = endpoint_params(e.method, e.path)
    by_name = {p["name"]: p for p in params}

    # 1. Path params: every {placeholder} in the path is required.
    path = url_path(e.path)
    for name in re.findall(r"{([^}]+)}", path):
        meta = by_name.get(name, {})
        if meta.get("desc"):
            print(f"     ({name}: {meta['desc']})")
        val = input(f"     {name} (path param, {meta.get('type') or 'string'}): ").strip()
        if not val:
            print("     (no value - call cancelled)")
            return
        path = path.replace("{" + name + "}", quote(val, safe=""))

    # 2. Query params: required must be filled; optional can be skipped with a blank line.
    # Headers and cookies are asked for only when required (`Notion-Version`), to keep this short.
    query, headers, cookies = {}, {}, {}
    destinations = {"query": query, "header": headers, "cookie": cookies}
    for p in params:
        if p["in"] not in destinations or p.get("credential") or (p["in"] != "query" and not p["required"]):
            continue
        tag = "required" if p["required"] else "optional, Enter to skip"
        extra = f", default={param_input_text(p['default'])}" if p.get("default") is not None else ""
        if (p["type"] or "").startswith("array"):
            extra += ", separate values with commas"
        if p.get("desc"):
            print(f"     ({p['name']}: {p['desc']})")
        if takes_object(p):
            extra += ", as JSON"
        typed = input(f"     {p['name']} ({p['in']}, {p['type'] or '?'}, {tag}{extra}): ").strip()
        if not typed and p["required"] and p.get("default") is not None:
            typed = param_input_text(p["default"])
        try:
            val = parse_param_input(p, typed)
        except ValueError as exc:
            print(f"     ({exc} - call cancelled)")
            return
        if val:
            destinations[p["in"]][p["name"]] = val
        elif p["required"]:
            print("     (that one is required - call cancelled)")
            return

    # 3. Body.
    body, files = None, {}
    if info.get("request"):
        collected = _collect_body(info)
        if collected is None:
            return
        body, files = collected

    # 4. Auth placement comes from the SPEC, not from a guess. An `apiKey in query` scheme has to go
    #    into the URL, so this is resolved before the URL is assembled.
    schemes = endpoint_auth_schemes(e.method, e.path)
    host = urlparse(call_base).netloc
    if schemes:
        print(f"     auth: {auth_instructions(e.method, e.path)}")
        try:
            option = next((o for o in credential_options(auth_choices(e.method, e.path))
                           if o["supported"]), None)
            if option is None:
                _credential_placement(schemes)       # raises, naming what is documented
            others = [_credential_placement([name])
                      for name in auth_companions(e.method, e.path, option["name"])]
            kind, cred_name, template = option["kind"], option["parameter"], option["template"]
        except ValueError as exc:
            print(f"  [!] {exc} Refusing to guess; call cancelled.")
            return
        # A credential belongs to the host it was entered for. Sending it anywhere else is the user's
        # decision, even when the same API documents both hosts.
        main_host = urlparse(base_url or "").netloc
        try:
            if host not in SECRETS and main_host in SECRETS:
                if input(f"     Send your {main_host} credential to {host}? (y/N): "
                         ).strip().lower() in ("y", "yes"):
                    SECRETS[host] = SECRETS[main_host]
            if host not in SECRETS:
                label = (f"{cred_name} {kind}" if cred_name != "Authorization" else
                         "username:password" if template.startswith("Basic") else
                         f"{template.split()[0]} token" if " " in template else "Authorization header")
                tok = getpass.getpass(f"     {label} for {host} (Enter to send without auth): ")
                if tok.strip():
                    SECRETS[host] = tok.strip()
            for position, (where, name, _) in enumerate(others, 2):
                if host in SECRETS and secret_slot(host, position) not in SECRETS:
                    tok = getpass.getpass(f"     {name} {where} for {host} (also needed): ").strip()
                    if not tok:
                        print("     (both credentials are needed - call cancelled)")
                        return
                    SECRETS[secret_slot(host, position)] = tok
        except (EOFError, KeyboardInterrupt):
            print("\n     (call cancelled)")
            return
        if host in SECRETS:
            # Placeholder only; the real token is substituted inside _do_http_call, at HTTP time.
            for position, (where, name, form) in enumerate([(kind, cred_name, template), *others], 1):
                destinations[where][name] = form.replace("{{TOKEN}}", token_placeholder(position))
    else:
        print("     (the spec documents no authentication for this endpoint)")
        # A spec with no login at all has usually just left it out. Ask; never assume.
        if not any(i.get("auth_schemes") or i.get("security_explicit_none")
                   for i in ENDPOINT_SCHEMAS.values()):
            try:
                if host not in SECRETS:
                    tok = getpass.getpass(f"     If {host} needs a Bearer token, paste it "
                                          "(Enter to send without): ").strip()
                    if tok:
                        SECRETS[host] = tok
            except (EOFError, KeyboardInterrupt):
                print("\n     (call cancelled)")
                return
            if host in SECRETS:
                headers["Authorization"] = "Bearer {{TOKEN}}"
    if cookies:
        headers["Cookie"] = "; ".join(f"{key}={value}" for key, value in cookies.items())

    # 5. Assemble the full URL (after any query-placed credential is in `query`).
    url = call_base.rstrip("/") + path + ("?" + encode_query(params, query) if query else "")
    content = None
    if body is not None or files:
        content = encode_body(ctype, body, files, info.get("encoding"), info.get("request"))
        if body_mode(ctype, info.get("request")) != "multipart":   # `requests` adds the boundary
            headers["Content-Type"] = ctype or JSON_TYPE

    # 6. Show the assembled request (token stays a placeholder) and require explicit confirmation.
    print("\n  Ready to send this real request:")
    print(f"     {e.method} {mask_placeholders(url)}")
    if headers:
        print(f"     headers: {mask_placeholders(headers)}")
    if body is not None:
        print(f"     body ({ctype or JSON_TYPE}): {json.dumps(body, indent=2)}")
    for fname, parts in files.items():
        print(f"     {fname}: {', '.join(p.label() for p in parts)}")
    if input("  Fire it? (y/N): ").strip().lower() not in ("y", "yes"):
        print("  (not sent)")
        return

    # 7. Fire. Grounding is guaranteed (path is spec-derived), so skip the corpus check.
    print_result(_do_http_call(url, e.method, headers, body, check_grounding=False,
                               response_limit=None, content=content))

if __name__ == "__main__":
    import sys
    # Docs pages and API response bodies can contain non-ASCII; the default Windows console
    # codec (cp1252) would crash pretty_print/print on them. Force UTF-8 output.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    config = {"configurable": {"thread_id": "session-1"}}   # session identity — reused every turn
    last_spec: ApiSpec | None = None   # most recent onboarding result, for the `extract` command
    last_endpoint: Endpoint | None = None   # endpoint the previous turn settled on, for follow-ups
    list_cursor = 0                    # how far the user has paged through the endpoint list

    # Confirm the backend before the first question, and SAY which one answered. A quiet
    # downgrade to the 7B local model would still produce confident-looking answers.
    verify_provider()
    print(provider.status_banner())

    print("Agent ready. Type 'end session' to quit.")
    replay = ""                        # a turn to run again after the model changed under it
    while True:
        try:
            user_text, replay = replay or input("you> "), ""
        except EOFError:                 # EOF (Ctrl+Z<Enter> on Windows, Ctrl+D on Unix): exit clean
            print()
            break
        except KeyboardInterrupt:        # Ctrl+C at the prompt: clear the line, keep the session
            print("\n(cancelled - back to prompt)")
            continue

        if user_text.strip() == "end session":
            break
        protect(SECRETS.values())
        if not _onboard_target(user_text):       # a docs link may need its own token to load
            user_text = redact_chat_text(user_text, SECRETS.values())

        # Per-turn safety net: no single turn (bad input, model/network error, Ctrl+C) should be
        # able to kill the session. onboard() keeps its own inner try/except for a specific message.
        try:
            if user_text.strip() == "extract":
                # Prefer the structured spec from onboarding; fall back to an LLM extraction.
                try:
                    spec = last_spec or extract_api_spec()
                except ValueError:       # nothing fetched yet -> extract_api_spec() raises
                    print("(nothing to extract yet - onboard a docs URL or spec first)")
                    continue
                print(spec.model_dump_json(indent=2))
                continue

            # New onboarding target -> run the OpenAPI-first router (clean parse if a spec exists,
            # else scrape+LLM). Deterministic gate: a URL (http/file) or a local spec path.
            target = _onboard_target(user_text)
            # Bug A: a URL under the already-loaded API's base is a REFERENCE to an existing endpoint
            # (e.g. "how does calling https://api.zoom.us/v2/... work"), not a new spec. Don't onboard
            # it -> fall through to the describe/discovery routes with the loaded spec intact.
            if target and _points_into_loaded_api(target, last_spec):
                target = None
            if target:
                # Bug B: snapshot session state so a failed / empty onboard can't wipe a good spec.
                # onboard() + the clear below mutate globals; restore them if nothing usable comes back.
                _prev = (last_spec, list(DOC_CORPUS), dict(ENDPOINT_SCHEMAS))
                def _restore():
                    DOC_CORPUS[:] = _prev[1]
                    ENDPOINT_SCHEMAS.clear(); ENDPOINT_SCHEMAS.update(_prev[2])
                DOC_CORPUS.clear()   # fresh evidence corpus so an earlier API can't leak in
                try:
                    new_spec = onboard(target)
                except provider.BackendSwitched:
                    last_spec = _prev[0]; _restore()
                    raise                                # replayed below, on the new model
                except Exception as e:
                    print(f"(onboarding failed: {e} - keeping the current spec)")
                    last_spec = _prev[0]; _restore()
                    continue
                if not new_spec.endpoints:
                    print(f"(no endpoints found at {target} - keeping the current spec)")
                    last_spec = _prev[0]; _restore()
                    continue
                last_spec = new_spec
                last_endpoint = None                     # new API -> old follow-up target is stale
                print("\n=== STRUCTURED API SPEC ===")
                print(_spec_summary(last_spec))          # capped view; 'extract' dumps the full spec
                # What the parse actually yielded. A zero here is the earliest possible warning that
                # the agent is about to describe an emptier API than the one that exists.
                print("\n=== COVERAGE ===")
                print(spec_coverage(last_spec))
                # The summary just showed the first 10; page 'next 10' onward from there.
                list_cursor = min(10, len(last_spec.endpoints))
                # Seed grounding evidence: make_api_call validates real calls against the docs
                # corpus, but onboard() doesn't fetch through fetch_url, so feed it the spec.
                DOC_CORPUS.append(last_spec.model_dump_json())
                # NB: the RAG index is built lazily (on the first discovery question), not here, so
                # onboarding stays instant — see ensure_endpoint_index() and the discovery route.
                # Hand the spec to the agent as ground truth so later "test X" turns can reason over
                # the real endpoints. CAP it: a full 900-endpoint list overflows num_ctx=8192, so the
                # model would only see a truncated fragment and behave erratically. Send a bounded
                # slice plus an explicit note so it doesn't loop trying to fetch the rest.
                HANDOFF_CAP = 40
                shown = last_spec.endpoints[:HANDOFF_CAP]
                ep_lines = "\n".join(f"{e.method} {e.path} - {e.description}" for e in shown)
                more = len(last_spec.endpoints) - len(shown)
                more_note = "" if more <= 0 else (
                    f"\n\nShowing {len(shown)} of {len(last_spec.endpoints)} endpoints - the full list "
                    f"is too large to include. If the user asks about an endpoint not listed here, ask "
                    f"them to name it; do NOT ask to re-send the full list, it will not fit in context."
                )
                handoff = (
                    f"Structured onboarding of {target} is complete. base_url={last_spec.base_url}; "
                    f"auth={last_spec.auth_method}. Treat these endpoints as ground truth - do NOT "
                    f"rediscover them by reading docs:\n{ep_lines}{more_note}\n"
                    f"Reply with a one-line confirmation and wait for my next instruction."
                )
                state, _ = run_turn({"messages": [("user", handoff)]}, config)
                state["messages"][-1].pretty_print()
                continue

            # ---- Grounded routing (spec loaded) ----------------------------------------------------
            # Keep decisions out of the weak tool-agent (bug C). Precedence:
            #   - explicit "test/call" -> the tool-agent (real HTTP), handled by falling through below.
            #   - a specific endpoint named/referenced in the message -> describe it (NO keyword needed;
            #     a path or an under-base_url URL is enough).
            #   - example/payload ask for that endpoint -> synthesize from schema.
            #   - any other request/question -> RAG discovery over the FULL spec, instead of dropping
            #     to the tool-agent with its capped 40-endpoint context and hallucinating.
            if last_spec and last_spec.endpoints:
                lower = user_text.lower()

                # 0. Enumerate/page the spec ("show me the next 10 endpoints") -> deterministic slice,
                #    no LLM. Checked first so a structural ask never leaks into semantic discovery.
                page = _listing_request(user_text, len(last_spec.endpoints), list_cursor)
                if page is not None:
                    start, end = page
                    if start >= len(last_spec.endpoints):
                        print(f"  -> that's past the end - the spec has {len(last_spec.endpoints)} "
                              f"endpoints. Say 'list endpoints' to start over.")
                        continue
                    print(f"  -> endpoints {start + 1}-{end} of {len(last_spec.endpoints)}:")
                    for e in last_spec.endpoints[start:end]:
                        print(f"  {e.method:<6} {e.path}")
                    list_cursor = end
                    if end < len(last_spec.endpoints):
                        print(f"  ... {len(last_spec.endpoints) - end} more. Say 'next 10 endpoints' "
                              f"to continue, or 'extract' for the full spec.")
                    continue

                EXAMPLE_INTENT = ("example", "sample", "payload", "request body", "response body",
                                  "response look like", "what does the response", "show me the response",
                                  "what fields", "json response", "shape of", "schema")
                DESCRIBE_INTENT = ("describe", "what does", "what is", "what's", "tell me about",
                                   "more about", "explain", "purpose of", "used for", "what are",
                                   "what do you know")
                # Broad "this is a request" signal so natural phrasings ("how would i", "how does")
                # reach RAG instead of the tool-agent; also gates the ~47s index build off chit-chat.
                QUESTION_SIGNALS = ("how ", "what ", "which ", "where ", "who ", "why ", "can i",
                                    "could i", "is there", "are there", "do i", "does ", "i want",
                                    "i need", "i'd like", "find ", "get ", "list ", "show ", "give me",
                                    "help me", "need to", "want to", "?")
                # Metadata an endpoint HAS. A subjectless question about one of these can only be
                # exact-only: a real named path, NOT a fuzzy keyword hit (which would pre-empt RAG).
                named = _named_endpoint(last_spec, user_text)
                anaphoric = last_endpoint is not None and _is_followup(user_text, last_endpoint)

                # test/execute -> deterministic grounded call: collect required inputs FROM THE USER
                # (path/query params + required body fields), confirm, then fire. The model never
                # supplies values, so it can't invent a meetingId or a required field. Needs a concrete
                # endpoint (named, or the one in focus).
                if wants_call(user_text, named, last_endpoint):
                    target = named or last_endpoint
                    try:
                        run_grounded_call(target, last_spec.base_url or "")
                    except (EOFError, KeyboardInterrupt):
                        print("\n  (call cancelled - back to prompt)")
                    last_endpoint = target
                    continue
                if is_bare_call_command(user_text):
                    print("  Name an endpoint first, for example: call "
                          f"{last_spec.endpoints[0].method} {last_spec.endpoints[0].path}")
                    continue

                # 0. Anaphoric follow-up about the last endpoint ("payload for THIS endpoint",
                #    "what scopes does THIS action need") -> answer about last_endpoint, resolved
                #    HERE before any fresh search. This is what stops a follow-up from (a) running
                #    an irrelevant semantic search and (b) overwriting the focus endpoint with that
                #    search's top off-topic hit. Crucially, it does NOT reassign last_endpoint - a
                #    follow-up asks *about* the current endpoint, it doesn't move the focus.
                if anaphoric and not named:
                    e = last_endpoint
                    if any(p in lower for p in EXAMPLE_INTENT):
                        emit_example(e, user_text)
                    else:
                        grounded = (
                            "Answer the user's question about THIS API endpoint using ONLY the "
                            "info below. Everything documented is there: the method, path, "
                            "description, response fields, every parameter (with its location, "
                            "type, description, example, and whether it is required or "
                            "optional), the required request-body fields, and the OAuth scopes. "
                            "Report required vs optional EXACTLY as marked - never call an "
                            "optional parameter required. The response/request shapes are given "
                            "in full, ALL nested levels - answer questions about nested fields "
                            "(what is inside an array or object) from that tree. " + SHORTENED_RULE +
                            "If the answer genuinely isn't below - "
                            "e.g. rate limits or error codes - say so plainly and do NOT guess. "
                            "Do NOT invent endpoints, paths, parameters, or fields.\n\n"
                            f"Endpoint:\n{endpoint_listing([e], param_detail=True)}"
                            f"\n\nUser question: {user_text}"
                        )
                        print(f"  -> answering about {e.method} {e.path} from the onboarded spec...")
                        grounded_answer(grounded, last_spec)
                    continue

                # 1. Example/payload for a NAMED endpoint -> synthesize from schema (no live call),
                #    honoring which DIRECTION the user asked about. (Anaphoric example asks were
                #    already handled above.)
                if named and any(p in lower for p in EXAMPLE_INTENT):
                    emit_example(named, user_text)
                    last_endpoint = named
                    continue

                # 2. A named endpoint, or a describe-style question -> describe it, grounded.
                if named or any(w in lower for w in DESCRIBE_INTENT):
                    matches = _find_endpoints(last_spec, user_text)
                    if matches:
                        listing = endpoint_listing(matches, param_detail=len(matches) == 1)
                        grounded = (
                            "Answer the user's question about these API endpoints using ONLY the "
                            "info below - the method, path, description, response fields, "
                            "parameters, required body fields and OAuth scopes listed there are "
                            "the ONLY documented facts. Report required vs optional EXACTLY as "
                            "marked - never call an optional parameter required. Where a full "
                            "nested response shape is given, use it to answer questions about "
                            "fields inside an array or object. " + SHORTENED_RULE +
                            "Do NOT invent "
                            "endpoints, paths, parameters, or response fields, and do NOT "
                            "suggest a live call.\n\n"
                            f"Endpoints:\n{listing}\n\nUser question: {user_text}"
                        )
                        print("  -> answering from the onboarded spec (no tool call needed)...")
                        grounded_answer(grounded, last_spec)
                        last_endpoint = matches[0]
                        continue

                # 3. Any other request/question -> RAG discovery over the FULL spec, grounded.
                if any(s in lower for s in QUESTION_SIGNALS):
                    if not endpoint_index_ready(last_spec):
                        print(f"  -> indexing {len(last_spec.endpoints)} endpoints for semantic "
                              f"search (one time, ~a minute)...")
                    try:
                        ensure_endpoint_index(last_spec)
                    except Exception as exc:
                        print(f"  (semantic index unavailable: {exc} - using keyword match)")
                    # search_endpoints() splits compound asks ("create a meeting THEN download the
                    # recording") so each intent retrieves; falls back to keyword if no index.
                    matches = search_endpoints(user_text) or _find_endpoints(last_spec, user_text)
                    if matches:
                        listing = endpoint_listing(matches)
                        grounded = (
                            f"The user is looking for an endpoint in the {last_spec.base_url or 'onboarded'} "
                            "API. Below are the closest-matching candidate endpoints (nearest matches, "
                            "NOT guaranteed relevant), each with its documented response fields. Tell "
                            "the user which one(s) do what they asked - and if they're after a specific "
                            "value, which endpoint's response field holds it - using ONLY these "
                            "candidates and their listed fields. Do not mention, imply, or recommend a "
                            "plausible endpoint that is not in the candidate list. "
                            + coverage_rule(len(matches), len(last_spec.endpoints)) + "Nested "
                            "response shapes are given in full where "
                            "available - use them when the user asks for a field inside an "
                            "object or array. " + SHORTENED_RULE +
                            "Do NOT invent endpoints, paths, parameters, or fields, "
                            "and do NOT make a live call.\n\n"
                            f"Candidates:\n{listing}\n\nUser request: {user_text}"
                        )
                        print(f"  -> semantic search over {len(ENDPOINT_INDEX) or len(last_spec.endpoints)} "
                              f"endpoints (no tool call needed)...")
                        grounded_answer(grounded, last_spec)
                        last_endpoint = matches[0]
                        continue
                # nothing matched -> fall through to the normal tool-agent

            state, pending = run_turn({"messages": [("user", user_text)]}, config)

            attempts = 0
            while pending:
                for m in state["messages"][-3:]:        # SHOW why it's asking (e.g. the 401)
                    m.pretty_print()
                attempts += any(item.value["kind"] == "token" for item in pending)
                if attempts > 3:                        # safety net against infinite re-auth
                    print(">>> Too many auth attempts - cancelling. Is the token valid?")
                    answers = {item.id: "__CANCEL__" if item.value["kind"] == "token" else False
                               for item in pending}
                else:
                    answers = answer_interrupts(pending)
                state, pending = run_turn(Command(resume=answers), config)

            for m in state["messages"][-3:]:            # final result
                m.pretty_print()

            # --- auto-extract: if this turn was an "understand the API" request, return a structured spec
            EXTRACT_INTENT = ("summarize", "summarise", "endpoints", "understand", "structure", "spec", "extract")
            if any(w in user_text.lower() for w in EXTRACT_INTENT) and DOC_CORPUS:
                try:
                    spec = last_spec or extract_api_spec()   # reuse onboarding spec if we have one
                    print("\n=== STRUCTURED API SPEC ===")
                    print(spec.model_dump_json(indent=2))
                except provider.BackendSwitched:
                    print(provider.status_banner())      # the answer is already printed; don't replay
                except Exception as e:
                    print(f"(extraction skipped: {e})")

        except KeyboardInterrupt:        # Ctrl+C mid-turn: abort this turn, keep the session alive
            print("\n(cancelled - back to prompt)")
            continue
        except provider.BackendSwitched:
            print(provider.status_banner())
            print("(answering again with the local model)")
            replay = user_text
            continue
        except Exception as e:           # model/network/other failure: report and stay alive
            hint = " - is the Ollama server running?" if "connect" in str(e).lower() else ""
            print(f"(turn failed: {e}{hint})")
            continue

    
