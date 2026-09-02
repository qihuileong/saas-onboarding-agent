# SaaS Onboarding Agent

**An agentic assistant that reads a SaaS product's API docs and bootstraps a real, grounded integration.**

Reasoning runs on the **[DeepSeek](https://platform.deepseek.com) API** by default, and falls back to a **local model via [Ollama](https://ollama.com)** whenever DeepSeek isn't reachable — announced loudly, never silently. Set no API key and it runs fully local, exactly as it originally did. Retrieval embeddings are always local.

Point it at a docs URL or an OpenAPI spec. It extracts a structured API spec (base URL, auth, endpoints), answers "which endpoint does X / what's the payload," and — on request — makes a **real, authenticated HTTP call** on your behalf.

> **The engineering focus:** making a model behave *reliably* — no hallucinated endpoints, no leaked secrets, no fabricated results, and no silent degradation. The guardrails were built against a 7B local model, where every one of those failures showed up in practice; they are backend-independent, and the 7B is still the fallback.

> **Privacy:** with DeepSeek configured, prompts leave your machine — documentation text, endpoint schemas, your questions, and (when a real API call fails and you ask for a diagnosis) a redacted excerpt of the **response body**, which may contain your own account data. **Credentials never leave**: tokens live in a module-level `SECRETS` dict, never enter message history, and are substituted only inside the HTTP boundary. Run with `LLM_PROVIDER=ollama` — or simply no API key — to keep everything on the machine.

---

## Problem

Every new SaaS tool means someone technical manually reading API docs: *base URL? auth? which endpoints? shape of a first request?* — the same read → parse → try loop before your first successful call. This automates that discovery step.

---

## Architecture

Onboarding is **OpenAPI-first**: a machine-readable spec is parsed deterministically (no LLM); scraping is the fallback.

```mermaid
flowchart LR
    U[Docs URL / spec] --> W{URL points into<br/>a spec?}
    W -->|Yes| A[_spec_ancestors<br/>walk up to the spec]
    A --> R{OpenAPI spec?}
    W -->|No| R
    R -->|Yes| P[parse_openapi<br/>deterministic, no LLM]
    R -->|No| E{literal METHOD /path<br/>in the page?}
    E -->|No| X[refuse to onboard]
    E -->|Yes| C[crawl + extract<br/>Pydantic-constrained LLM]
    P --> S[Structured ApiSpec<br/>base_url · auth · endpoints]
    C --> S
    S --> V[spec_coverage:<br/>report what parsing yielded]
```

Each **conversation turn** is routed by intent — deterministic decisions taken *out* of the weak model:

```mermaid
flowchart TD
    Q[User turn] --> K{intent?}
    K -->|list/page spec| L[deterministic slice]
    K -->|named endpoint / describe| D[spec lookup → bare LLM<br/>no tools = can't hallucinate a call]
    K -->|payload/response example| X[synthesize from schema]
    K -->|which endpoint does X?| G[RAG: embed endpoints,<br/>retrieve top-k, LLM phrases]
    K -->|test / call it| A[ReAct agent → real HTTP]
    A -->|needs auth| Z[authorize: human-in-the-loop token]
    Z --> A
```

---

## Design decisions (the reliability layer)

| # | Decision | Why it matters |
| :- | :--- | :--- |
| 🔐 | **Secrets never reach the model** | Token flows `human → interrupt() → SECRETS dict → HTTP headers`. The model only ever emits `Bearer {{TOKEN}}`; the real value is substituted inside `make_api_call`, never in message history. |
| 🎯 | **Structured output > bigger model** | Extraction is constrained decoding via Pydantic (`with_structured_output`), so the model *can't* return anything but schema-valid JSON. Killed hallucinated endpoints on 7B — no extra VRAM. |
| 🚧 | **Evidence gate before extraction** | Structured output constrains the *shape* of an answer, never whether there was anything to answer. Handed a Stoplight **model export** (a bare JSON-Schema fragment — no `paths:`, zero HTTP verbs), extraction returned **12 confident endpoints** assembled from nouns in the schema: every noun real, every method and path parameter invented, every one schema-valid. `_has_endpoint_evidence` now requires a literal `METHOD /path` pair before a chunk ever reaches the model, and `extract_from_pages` **raises** rather than onboarding from guesses. |
| 🧱 | **Grounding guards** | `make_api_call` refuses any path whose segments never appeared in fetched docs. The system prompt treats only real Tool Messages as truth. |
| 🔎 | **Verify the model's *output*, not just its input** | The 7B obeyed the grounding prompt for four turns, then emitted `POST /scheduled_events` — inventing a verb because the collection existed, and attaching another endpoint's required fields to it. Retrieval was correct; the model added a fact that was never in context, so no prompt wording fixes it. `verify_endpoint_mentions` re-extracts every `METHOD /path` from the answer and checks it against the spec; all three spec-answering routes go through `grounded_answer`, so the check can't be forgotten at one call site. |
| 📉 | **Report coverage — extraction fails silently** | An unresolved `$ref` renders as `{}`; a `$ref` parameter is skipped; scopes in prose come back `[]`. Nothing raises — the agent just describes a smaller, emptier API than the real one, and you find out several turns later via a confidently wrong answer. `spec_coverage()` prints what the parse actually *yielded* (endpoints, how many carry auth/params/schemas, plus a `$ref` audit: resolved / broken / remote). A scraped spec is labelled `SCRAPED, NOT PARSED` — its zeros are structural, not a parser bug. |
| 🗺️ | **OpenAPI-first — and *find* the spec** | If a spec exists, parse it deterministically (URL or local file, JSON **or** YAML). Doc portals export *pieces* of a spec by appending a pointer to its own path (`…/openapi.yaml/components/schemas/Event`); `_spec_ancestors` walks structurally back up to the spec itself, and every candidate is still validated. On that URL it's the difference between 12 fabricated endpoints and the real **61**. |
| 🧭 | **Intent routing + RAG** | A 7B can't be trusted to pick tools, so the REPL routes per turn. Discovery uses embeddings (`nomic-embed-text`, in-memory cosine) to retrieve the real endpoints instead of letting the model confabulate from a truncated context. |
| 🌐 | **One spec can mean several hosts** | OpenAPI lets an operation override `servers[]`, and dropping that builds a URL that looks right and 404s for a reason the request doesn't show. Box's top-level server is `api.box.com/2.0`, but uploads live on `upload.box.com/api/2.0` and OAuth on `account.box.com/api/oauth2` — 14 operations across four other hosts. `endpoint_base_url()` is the single resolver both call paths use; a server template with no documented default is **refused, not guessed**, because a plausible wrong host is worse than a stopped call. |
| 🔀 | **Swappable backend, announced fallback** | DeepSeek by default, local Ollama when it isn't reachable. A silent downgrade would be the worst failure here — both backends answer in the same authoritative voice — so the fallback is sticky, logged, and shown in the CLI banner and the sidebar. Embeddings stay local: DeepSeek has no embedding endpoint. |

The routing is an honest *reliability substitute* for a weak model — with a frontier model you'd delete most of it and give the agent a `search_endpoints` tool.

---

## Quickstart

**Prereqs:** Python ≥ 3.14 · [uv](https://docs.astral.sh/uv/) · [Ollama](https://ollama.com) with models pulled:
```bash
ollama pull qwen2.5:7b        # chat fallback when DeepSeek is unavailable
ollama pull nomic-embed-text  # embeddings for discovery RAG — always local (falls back to keyword if absent)
```

**Choosing a backend.** Create a gitignored `.env` in the repo root:
```bash
DEEPSEEK_API_KEY=sk-...       # omit entirely to run local-only on Ollama
```
| var | default | meaning |
|---|---|---|
| `LLM_PROVIDER` | `auto` | `auto` prefers DeepSeek and falls back to Ollama; `deepseek` / `ollama` pin one |
| `DEEPSEEK_MODEL` | `deepseek-v4-flash` | any DeepSeek chat model |
| `OLLAMA_MODEL` | `qwen2.5:7b` | the local fallback model |

With no key, it runs entirely local exactly as before — and *says* it is doing so.
```bash
uv run python agent.py        # interactive agent — the main program
#   type a docs URL or local spec path (JSON/YAML); ask it to describe / find / test endpoints
#   commands:  extract  (dump full spec)   |   end session  (quit)
```

Prefer a browser UI:

```bash
uv run streamlit run streamlit_app.py
```

The local Streamlit app includes staged onboarding and chat progress, grounded chat, a searchable
endpoint/schema explorer, a two-step real-call builder with a credential-safe preview, and
an event log plus local detailed traces. The call builder exposes every templated path parameter,
reads credentials from an always-available sidebar manager labelled from the selected OpenAPI
scheme (PAT, OAuth access token, API key, or Basic credential), and disables sending when
authentication is missing or cannot be placed safely. Chat checks that same store when a call is
requested. An explicit Chat command such as `run this: POST /one_off_event_types` adds an expandable
request directly to Chat with that endpoint's documented inputs prepopulated. Calls selected from
Chat return their results beneath the request automatically. For a failed HTTP
response, the local agent reviews the masked request, the actual response, and that endpoint's
schema, then drafts a corrected next request without sending it. Calls prepared independently in
API Call stay there; a failed manual call has an explicit **Ask agent to diagnose this response**
action. It never guesses Bearer authentication. The Debug & Traces tab separates the chat
transcript, detailed traces, and event log;
traces can be filtered, copied, or downloaded individually without including the transcript. A
complete bundle remains available when the entire session is needed.

Credentials stay in local session memory, never enter the model prompt, and are redacted from logs
and traces. One credential is reused across endpoints with the same API host and auth scheme during
the browser session; it is not written to disk or retained in the process-global HTTP cache after a
request. Trace bundles can contain API response data and should be reviewed before sharing.
Failed response bodies can also be sent to the chat model for correction guidance, so they may
contain API/user data even though credentials remain excluded. **When the backend is DeepSeek that
excerpt leaves your machine**, along with the documentation text and endpoint schemas in every
prompt; credentials still never do. Run with `LLM_PROVIDER=ollama` (or no `DEEPSEEK_API_KEY`) to
keep everything local.
Langfuse remains a useful later persistence/evaluation backend for these same spans, while the local
bundle makes a user session debuggable now without another service.

**Try it:** onboard a spec, then ask natural questions —
```
you> read: ./openapi.json
you> which endpoint lets me update a meeting?      # → RAG discovery
you> what's the payload for PATCH /meetings/{id}?  # → example synthesized from schema
you> test the list endpoint                        # → real, grounded HTTP call
```

---

## Testing

The regression suite is split by failure boundary:

```bash
uv run python tests/test_call_fidelity.py
uv run python tests/test_mention_check.py
uv run python tests/test_onboard_evidence.py
uv run python tests/test_provider_fallback.py
uv run python tests/test_ui_service.py
uv run python tests/test_streamlit_workflows.py
```

Those checks are network-free and cover parsing fidelity, grounding, onboarding recovery,
authentication placement, request validation, credential isolation/redaction, backend selection and
the announced fallback, and complete Streamlit prepare/confirm/result/diagnosis journeys. They stay
network-free by design: `AppTest` runs the real app, so `LLM_SKIP_PROBE=1` stops its startup backend
check from firing a live API call on every simulated app run. To exercise the installed Ollama
embedding and chat models as well—without making an external API call—run:

```bash
uv run python tests/test_live_agent_journeys.py
```

---

## Scope & limitations

Deliberately scoped as a **bootstrapping accelerator and portfolio piece, not a production tool.**

- **Spec size is handled by retrieval, not by context.** A discovery turn sends the top-`k` retrieved endpoints, never the whole API, so per-turn cost is a function of `k` rather than of the spec: Stripe's **594 operations** parse in 5.9s and cost ~6k tokens a turn, where sending all of them would be ~394k. What *does* have to fit is a single endpoint's full documentation — every parameter plus request and response schemas expanded to all nested levels — and across Calendly's 61 endpoints a complete nested response tree is ~600 chars at the median, ~2.4 KB at the worst. Budgets follow the active backend (DeepSeek 1M vs the fallback's 8192), so a downgrade tightens them instead of overflowing the local model. When a schema genuinely doesn't fit, it degrades rather than breaks: cut to fit and **labelled `[!] TRUNCATED`** in the same breath, so the model states plainly that it is not the full schema and points you at the vendor's docs, instead of presenting a partial API as a complete one.
- **Output grounding assumes the spec is ground truth.** `verify_endpoint_mentions` validates an answer *against the parsed spec*, so it is useless when the spec itself is the fabrication — a scraped `POST /scheduled_events` gets certified as real. That assumption is precisely what the upstream evidence gate exists to protect, and why a scraped spec is labelled as uncorroborated rather than merely under-annotated.
- **Discovery is only as good as a small local embedder** — vocabulary-overlap queries land; hard synonym leaps ("set up a video call" → *meeting*) can miss.
- **Session state is in-memory** (`MemorySaver`) — a restart loses history; the RAG index rebuilds once per spec per session (~45s, no disk cache yet).
- **Large *scraped* doc sets are front-truncated** before extraction; the clean lane is OpenAPI. Scrape fallback is noisy on sprawling hypermedia docs (e.g. GitHub) — an accepted trade-off.
- **Verified against:** deterministic OpenAPI parse (Swagger Petstore 2.0 **and** 3.0, Calendly 61-endpoint spec, Zoom 184-endpoint spec); secret-handling proven end-to-end on `httpbingo.org/bearer`. Real third-party `200`s shown on public/no-auth endpoints.
- **Call-fidelity audit:** `tests/test_call_fidelity.py` asserts the parser keeps every fact an HTTP request depends on — where the credential goes (`apiKey in header api_key` ≠ `Bearer`), request bodies in both OpenAPI 3 and Swagger 2.0 layouts, media types, nested required fields, validation constraints, `deprecated`. Runs against pinned specs in `tests/fixtures/` (pinned deliberately — a hosted spec that gains endpoints between runs makes a vendor release look like a regression): Calendly (prose scopes, ~500 `$ref`s), Box (OAuth2, multi-host per-operation servers, 296 operations), both Petstores (Swagger 2.0 vs OpenAPI 3 layouts), and `auth_variants.yaml` (credential placements).

**Shipped:** local JSON/YAML specs · intent routing + RAG discovery · method-aware matching (`update`→PATCH) · endpoint pagination · last-endpoint memory for follow-ups · fully-nested schema expansion with announced truncation · evidence gate before extraction · spec walk-up from a pointer URL · output-side endpoint verification · scraped-vs-parsed provenance in the coverage report · per-turn error safety net.

**Next:** persist the RAG index to disk · optional Langfuse tracing · code-snippet generation built from *real tool results*.

---

## Tech stack

**Python 3.14** · **Streamlit** · **LangGraph** (`create_react_agent`, `interrupt`, `MemorySaver`) · **DeepSeek** (`deepseek-v4-flash`) with **Ollama** fallback (`qwen2.5:7b`, `nomic-embed-text`) · **Pydantic** (constrained extraction) · **requests + BeautifulSoup** (scraping) · **pyyaml** · **uv** (packaging).

| File | Role |
| :--- | :--- |
| **`agent.py`** | The project. ReAct agent + tools (`fetch_url`, `make_api_call`, `authorize`), OpenAPI-first `onboard()`, intent-routing REPL, RAG discovery index. |
| **`streamlit_app.py`** | Browser UI: progress, grounded chat, endpoint explorer, safe real-call builder, event log, and downloadable traces. |
| **`ui_service.py`** | Non-terminal chat routing, trace spans, request preparation/execution, safe previews, and redaction. |
| **`provider.py`** | Owns every model construction: DeepSeek-or-Ollama selection, the live probe, and the sticky, announced fallback. |
| **`scraper.py`** | `fetch_text` (strips boilerplate, returns text + links) and `crawl` (BFS over doc pages). |

---

*A hands-on study in agentic workflow design, local-LLM reliability, and safe credential handling.*
