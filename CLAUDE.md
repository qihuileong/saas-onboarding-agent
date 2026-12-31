# SaaS Onboarding Agent

An agent that reads a SaaS product's API documentation and bootstraps an integration:
it explores the docs, extracts a **structured API spec** (base URL, auth method, endpoints),
and can make **real, grounded API calls** on the user's behalf. Reasoning runs on the DeepSeek API
by default and falls back to a local Ollama model; retrieval embeddings are always local.

## How to run
- `uv run streamlit run streamlit_app.py` — the browser UI: onboard with staged progress, chat
  against the spec, inspect endpoints, prepare/confirm real calls, and view/download redacted logs.
- `uv run python tests/run.py` — **use this while working**: only the suites for files changed since they last
  passed, side by side, printing only failures. `full` before a commit or push, `live` before a release or after
  changing a prompt (paid DeepSeek calls). Every new suite must be listed in its `COVERS`; it refuses to run
  otherwise. Read a log only when a suite fails.
- `uv run python tests/test_call_fidelity.py [spec ...]` — audit that the parser keeps everything a
  real HTTP call needs (auth placement, bodies, media types, constraints). Defaults to
  `tests/fixtures/`; non-zero exit on a HIGH finding.
- `uv run python tests/test_onboard_evidence.py [--live]` — the onboarding guards: the evidence gate,
  spec-ancestor walk-up, and scraped-vs-parsed coverage wording. Network-free without `--live`.
- `uv run python tests/test_provider_fallback.py` — backend selection and the announced fallback
  (sticky downgrade, explicit-choice vs degrade, local embeddings). Network-free; invokes no model.
- `uv run python tests/test_ui_service.py` and
  `uv run python tests/test_streamlit_workflows.py` — network-free service and browser-journey
  regressions, including auth variants, credential lifecycle/redaction, reruns, and call handoff.
- `uv run python tests/test_mention_check.py` — output-side endpoint verification. Network-free.
- `uv run python tests/test_conversation.py` — Chat memory, intent, values read from Chat, remembered
  IDs, redaction, and DeepSeek failing mid-session. Network-free; model answers are scripted.
- `uv run python tests/test_request_building.py` — `#` paths, list styles, forms/uploads, web-page
  responses, and the terminal's confirmation. Network-free.
- `uv run python tests/test_general_apis.py` — conventions Box and Calendly don't use (OpenAPI 3.1,
  several credentials, Basic, no documented login, company addresses, filter objects, other ID styles)
  and the time limits. Network-free apart from a fake Ollama on localhost.
- `uv run python tests/test_streamlit_sessions.py` — the same features as browser journeys. Network-free.
  The suites are independent, so run them at the same time.
- `uv run python tests/test_live_agent_journeys.py` — local embeddings + real model answers against the pinned Calendly and Box specs. Passed on both backends 2026-12-31. It uses whichever chat backend is configured, so with a DeepSeek key it
  makes paid DeepSeek calls; set `LLM_PROVIDER=ollama` to exercise the local model.
- `uv run python agent.py` — the interactive agent (the main program). Type a docs URL **or a local
  spec path** (`C:\...\openapi.json`, `./spec.yaml`, `file://...`; JSON or YAML), ask it to
  read/describe/find/test endpoints. Commands: `extract` (dump structured spec), `end session` (quit).
- Deps are managed with **uv** (`pyproject.toml` + `uv.lock`), Python >= 3.14.
- Ollama serves the embeddings and the fallback chat model (see Models). With DeepSeek configured the
  app still runs without it, but discovery drops to keyword matching.

## Key files
- **streamlit_app.py** — browser UI and Streamlit session state. It deliberately uses a two-step
  prepare/confirm flow for real calls; credentials are session-scoped by API host + auth scheme, so
  they follow endpoint changes without being shared across browser sessions or written to disk. The
  sidebar credential manager is the single edit/replace/clear surface; Chat and API Call only check
  that shared store and direct the user there when the required scheme is missing. Explicit call
  commands in Chat add a namespaced, expandable request composer beneath the relevant assistant
  message with a field for each documented input. Chat never switches tabs for these calls. Calls
  selected from Chat append their results beneath the composer. Failed responses in that linked flow
  are reviewed against the selected endpoint's schema and masked request, and the active chat model
  drafts a corrected next request; the user must still prepare, inspect, and explicitly send it.
  Calls prepared directly in API Call remain standalone unless the user explicitly selects **Ask
  agent to diagnose this response** after a failure. The Debug & Traces tab separates transcript,
  detailed traces, and event log, with per-trace and filtered-trace downloads in addition to the
  complete local debug bundle.
- **ui_service.py** — UI-safe reusable workflows: deterministic chat routing, call preparation and
  execution, Langfuse-shaped trace spans, credential-safe previews, and redaction. It contains no
  Streamlit imports.
- **agent.py** — the heart of the project. A LangGraph ReAct agent (`create_react_agent`) with three
  tools: `fetch_url` (read a docs page), `make_api_call` (real HTTP request), `authorize`
  (human-in-the-loop credential prompt). Also holds the structured-extraction pipeline and the
  OpenAPI-first onboarding flow (`onboard` -> `find_openapi_spec`/`parse_openapi`, else scrape). The
  REPL loop routes each turn by **intent** (see Patterns): describe -> spec lookup, discovery -> RAG
  search, test/call -> `run_grounded_call`. The tool-agent handles only what no route claims. The
  whole per-turn body is wrapped in a safety net so no single turn (bad input, model/network error,
  Ctrl+C) can kill the session.
- **scraper.py** — `fetch_text` (requests + BeautifulSoup, strips nav/footer boilerplate, returns
  text **and** same-host links) and `crawl` (BFS over same-section doc pages).
- **provider.py** — owns every model construction: DeepSeek-or-Ollama selection, the live probe,
  and the sticky, announced fallback. No other module builds a model.
- **session_memory.py** — what one browser session remembers: the conversation (sent to the model) and
  IDs from successful responses (the list is never sent). Plain dicts in Streamlit session state, never on disk.
- **redaction.py** — every credential-redaction rule, for logs, traces, prompts and Chat messages.

## Models
**`provider.py` owns every model construction** — no other module builds one. Chat goes to DeepSeek
when configured and to local Ollama otherwise; embeddings are always local. The live check runs once at
startup. If DeepSeek fails later, `agent._with_failover()` retries a temporary failure once, then moves
to Ollama for the rest of the process (see "A model fallback must announce itself").
- Env: `LLM_PROVIDER` (`auto` default | `deepseek` | `ollama`), `DEEPSEEK_API_KEY`,
  `DEEPSEEK_MODEL` (default `deepseek-v4-flash`), `OLLAMA_MODEL` (default `qwen2.5:7b`).
  Read from `.env` at the repo root, which is gitignored.
- `LLM_SKIP_PROBE=1` makes `provider.probe()` a no-op. `AppTest` runs the real app, so without it
  `tests/test_streamlit_workflows.py` would fire ~12 live API calls and stop being network-free.
  It leaves `probed` False, so the status honestly reads `unverified` rather than `confirmed`.
- **`nomic-embed-text` stays on Ollama** for endpoint-discovery RAG — DeepSeek has no embedding
  endpoint. Local retrieval + remote reasoning is deliberate, not a leftover. Pull it with
  `ollama pull nomic-embed-text`; without it, discovery degrades to keyword matching (no crash).
- `extract.py`, `llm.py` and `main.py` were deleted (2026-09-01): a pre-agent prose-summary path and
  an Ollama smoke test, both superseded. The smoke test's job is now `provider.probe()` plus the
  startup banner. This is why `qwen2.5-coder:7b` no longer appears anywhere.
- Do **not** pull the 14b models — the machine has 8GB VRAM and won't fit them.
- **Thinking mode must stay off.** DeepSeek V4 enables it by default at effort `high`, and it both
  rejects the forced `tool_choice` that `with_structured_output()` needs (HTTP 400) and *silently*
  ignores `temperature`/`top_p`/penalties. The first breaks the extractor loudly; the second breaks
  determinism quietly, which is worse. `provider._THINKING_OFF` is passed at every construction.

## Patterns that matter here
- **Event logs and detailed traces are different layers.** Event logs record concise
  INFO/WARNING/ERROR events and exclude response bodies. Local traces capture full chat turns,
  routing, retrieval candidates, LLM prompt/output, timings, masked HTTP requests, and API results;
  the UI can copy/download a single trace, export only the current filtered trace set, or export the
  entire session with its transcript. Credentials are redacted from both, but trace bundles can
  contain API/user data and must be reviewed before sharing. Langfuse can later persist/evaluate the
  same spans; it does not replace application progress/error logs.
- **Response truncation is a model-context boundary, not a browser boundary.** The tool-agent gets at
  most 500 redacted characters of a failure, and only the status of a success. The
  Streamlit call builder passes `response_limit=None`: the full result is rendered locally, must
  remain valid JSON for pretty rendering, and may be inspected in full. A failed-call review sends the
  endpoint's documentation, the masked request and a redacted response excerpt (max 6,000 characters)
  to the active chat model, so **on DeepSeek that excerpt leaves the machine**. The full result stays
  in Pretty/Raw response and the local trace. Do not reapply the tool excerpt limit to UI calls.
- **UI progress must reflect real stages.** `onboard(..., progress=callback)` and
  `find_openapi_spec(..., progress=callback)` report discovery, validation, parsing/scraping, and
  completion. Do not fake a timer-based progress bar; long embedding/LLM stages report before and
  after the blocking operation.
- **A Streamlit rerun must restore the whole parsed runtime, not only `ApiSpec`.** Endpoint names live
  in `ApiSpec`, but request/response schemas, auth placement, `$ref` roots, and the RAG index live in
  `agent.py` globals. Hot reload can preserve `st.session_state.spec` while reinitializing those
  globals, producing plausible falsehoods such as `POST /one_off_event_types [no request body]`.
  `agent_runtime` snapshots and `_restore_agent()` rehydrate them before every UI render.
- **Streamlit can retain stale imported modules during a hot rerun.** `ui_service.API_VERSION` and
  the guarded reload at the top of `streamlit_app.py` keep a newer page from calling an older
  service signature. API-call preparation catches unexpected exceptions locally so one broken tab
  never replaces the entire app with Streamlit's traceback page.
- **Spec-grounded is weaker than retrieval-grounded.** `verify_endpoint_mentions()` proves that a
  named endpoint exists somewhere in the full spec. During RAG discovery, the model must also be
  checked against the candidate block it actually received; otherwise a real but unretrieved
  endpoint is prior-knowledge leakage. `ui_service.verify_candidate_mentions()` enforces that
  narrower evidence boundary.
- **Report coverage, because extraction fails silently.** Every extraction bug here has failed
  without raising: an unresolved `$ref` renders as `{}`, a `$ref` parameter gets skipped, scopes in
  prose come back `[]`. Nothing errors — the agent just describes a smaller, emptier API than the
  real one, and you find out several turns later via a confidently wrong answer. `spec_coverage()`
  prints what the parse actually YIELDED right after onboarding (endpoints, how many carry
  auth/params/schemas, and a `$ref` audit: resolved / broken / remote), and flags zero auth or zero
  response schemas with the usual cause. Treat a zero in that report as a parser bug until proven
  otherwise —
  **unless the spec was scraped**, where the zeros are structural and mean something else entirely
  (next bullet but two).
- **Structured output beats fabrication — of FIELDS, not of EXISTENCE.** Extraction uses a Pydantic
  schema (`ApiSpec`/`Endpoint`) via `llm.with_structured_output(...)`; keep it. But know its limit:
  it constrains the shape of the answer, never whether there was anything to answer. Handed a
  Stoplight *model export* (`.../openapi.yaml/components/schemas/Event` — a bare JSON-Schema
  fragment, 24KB with no `paths:` and **zero** HTTP verbs), it returned 12 confident endpoints built
  out of nouns in the schema: `POST /google_conference`, `GET /conferences/gotomeeting/{conference_id}`.
  Every noun was real (`gotomeeting` ×7 in the doc); every **method** and every **path parameter**
  was invented. `_clean` can't help — the output is schema-valid. So the guard has to sit upstream.
- **Check the EVIDENCE before the model sees it.** `_has_endpoint_evidence` requires a literal
  `METHOD /path` pair (`_METHOD_PATH_RE`; tolerates markdown between the two — `**POST** \`/invitees\``
  is one pair — but bounded and word-char-free, so "the POST body described in /docs" can't bridge
  it). `extract_from_pages` skips chunks without it and **raises** if none qualify, rather than
  returning a spec made of guesses. Conservative in the safe direction on purpose: a miss refuses to
  onboard (loud, recoverable), a false pass fabricates silently and reads as authoritative for the
  rest of the session.
- **A scraped spec must announce that it is scraped.** `SPEC_PROVENANCE` ("openapi" | "scraped") is
  set by `onboard`. It matters because the scrape path *never* populates params/schemas/scopes, so
  it always reports `0/N` across the board — and the parsed-path hint ("the spec may document them
  in prose this parser doesn't recognise") then sends you hunting a parser bug that doesn't exist,
  while implying the endpoints themselves are solid and merely under-annotated. They aren't.
  `spec_coverage` says `SCRAPED, NOT PARSED`, that the zeros are expected, and that nothing is
  corroborated; it also drops the `$ref` tally, which is vacuous when `_SPEC_ROOT` is `{}`.
- **A model fallback must announce itself, like a scraped spec does.** DeepSeek and a local 7B answer
  in the same authoritative voice, so a silent downgrade is this project's worst failure: every
  guard still passes, every answer still reads as confident, and the capability behind it quietly
  collapsed. `provider.chat_model()` resolves from config only (network-free, so the offline suites
  stay offline); `provider.probe()` makes one tiny live call and may downgrade. Both record a
  `reason`. `agent.verify_provider()` re-binds `llm`/`extractor`/`agent` after a downgrade — a stale
  `agent` would keep calling the backend just proven dead. Entry points must surface it: the CLI
  prints `status_banner()` before the first prompt, the UI logs WARNING once per browser session and
  keeps a sidebar badge. **The downgrade is sticky** (`_DEEPSEEK_DISABLED`) — without that,
  `chat_model()` re-resolves, sees a key present, and hands back a client on the dead backend,
  erasing the fallback it just recorded. An explicit `LLM_PROVIDER=ollama` is a *choice*, not a
  degrade, and is reported without the warning.
  **Mid-session:** every model call goes through `agent._with_failover()`. `provider.failure_kind()`
  separates temporary, unavailable and our-own-bad-request errors; the last is raised, because a
  fallback would hide the bug. After switching it raises `BackendSwitched` instead of re-sending, since
  the prompt was sized for 1M tokens: `answer_question()` and the REPL run the whole turn again, so
  candidates, trees and history are all rebuilt smaller. Answering has no side effects, so that is safe.
  The tool-agent does have side effects, so `run_turn` resumes from its last checkpoint instead.
- **Chat remembers the conversation; code remembers the facts.** Recent messages go to the model word
  for word. Past `history_chars` for the active model, `session_memory.compact()` folds older ones into a
  running summary. Documentation is measured first and history gets what is left. The endpoint in focus,
  endpoints discussed, IDs and values never come from the summary. Messages are redacted before they are
  stored.
- **The model reads intent; code decides.** Plain commands ("call it", "yes, do it") are matched by
  `agent.wants_call()`, which ignores values, so a folder called "new test folder" is not a command.
  Anything unclear goes to `_understand()`. An endpoint it names must exist in the spec AND have come up
  in the conversation before a form opens; otherwise Chat asks. If that call fails, phrase matching
  still routes the turn.
- **Values from Chat are quoted, not trusted.** The model proposes field values, and `check_values()`
  keeps only those that appear in the user's own messages. Required fields with no value start blank
  (`null` for non-strings, because 0, false and [] are real values) and blanks stop preparation.
  Credential fields are never offered to the model.
- **Remembered IDs stay local.** The last 50 successful calls, 50 items each: ID, type, name and source
  call only. They are offered where the type fits. One is filled in only when the user points at it ("this folder", "the
  dec testing folder") and exactly one item fits (`session_memory.referred_items`); the form says so, and Chat
  text never carries the ID. After a successful call, `finish_task()` retires the values said before it.
  "Ask AI about this result" is the only way a successful response reaches the model. Without it the model
  gets one line (`session_memory.result_note`): type and count, plus a name only if the user already typed it.
  That button also sends the masked request and the endpoint's docs, so the model can
  compare them and add a line marked as a guess. Give it evidence, never hard-coded causes: a check for one
  known problem was added and removed the same day.
- **Context budgets follow the ACTIVE backend, and retrieval is what makes them scale.**
  `provider.CONTEXT_PROFILES` holds one row per backend; `agent._apply_context_profile()` re-reads it
  inside `_bind_llm()`, so a downgrade TIGHTENS the budgets instead of handing an 8k model a prompt
  sized for 1M. The `ollama` row is exactly the pre-DeepSeek values, so the local path never
  regressed. Anything that consumed a budget as a **default argument** had to stop: defaults bind at
  `def` time, so `_fit_prompt`, `response_tree`, `request_tree` and `_chunks` now take `None` and
  read the module value at CALL time. Measured effect of the retune on the pinned Calendly spec:
  `TREE_BUDGET_MULTI` 900 -> 3000 took an 8-candidate discovery prompt from **6 of 8 candidates
  truncated to 0**, for 11,906 -> 16,969 chars (~4.2k tokens, 0.4% of DeepSeek's context).
  **Retrieval stays even though the whole spec now fits.** All 61 Calendly endpoints at full detail
  are ~28k tokens — 2.8% of context — so sending everything is affordable *here*. It is not the
  design: retrieval makes per-turn cost a function of `k`, not of spec size, so a 1000-endpoint API
  costs the same per turn as a 60-endpoint one. Sending the whole spec scales input tokens and
  needle-in-a-haystack risk linearly with the API. Keep the index.
- **Grounding guards.** `make_api_call` refuses paths whose segments never appeared in fetched docs
  (`DOC_CORPUS`); the system prompt forbids inventing endpoints or fabricating tool results.
- **Check the model's OUTPUT, not just its input.** The grounding prompts forbid inventing
  endpoints, and the 7B complied for four turns and then didn't: handed a candidate list containing
  `GET /scheduled_events`, it produced **`POST /scheduled_events`** — inventing a verb because the
  collection existed — and attached `POST /invitees`' required fields to it. Retrieval was correct;
  the model added a fact that was never in context, so no amount of prompt wording fixes it.
  `verify_endpoint_mentions()` regexes every `METHOD /path` out of the answer, normalises it
  (host and base path stripped, `{uuid}`/`{id}` collapsed to `{}`, markdown punctuation trimmed —
  collapse templates BEFORE trimming, or a trailing `}` is eaten and nothing matches) and checks it
  against the spec, printing what's real on that path when it isn't. Every spec-answering route
  goes through `grounded_answer_text()` (the REPL via `grounded_answer()`, the UI via `_ask_grounded()`)
  so the check can't be forgotten at one call site. It appends a warning; it does not block the answer.
  Free-form replies from the REPL's tool-agent are not checked.
  **Its blind spot:** it validates answers *against the spec*, so it is useless when the spec itself
  is the fabrication — a scraped `POST /scheduled_events` gets certified as real. Output-side
  grounding assumes the spec is ground truth; that assumption is what the evidence gate protects.
- **What reaches the chat model.** `ui_service.PRIVACY_DETAILS` is the full, user-facing list; the sidebar and
  README summarise it. Change a prompt's inputs and you must change all three.
  - Always: Chat messages (redacted best-effort) and answers, and the API docs needed for the question.
  - A failed call made from Chat: the masked request and a redacted excerpt of the response. From the API Call
    tab, only when the user asks for a diagnosis.
  - A successful call: one line, `session_memory.result_note()`. The response only through "Ask AI about this
    result", which also sends the masked request.
  - Never: saved credentials, uploaded file contents, the remembered-ID list. Endpoint search is always local.
  - The terminal's tool-agent sees at most 500 characters of a failure and only the status of a success.
  - Two layers keep credentials out. `PreparedCall.model_view()` hides secret-named fields, typed ones included;
    `preview()` shows them and is for the page only. Then `redaction.scrub()` removes every credential held right
    now, in raw, URL, JSON and Base64 form, inside `ask_model`, `ask_structured`, the extractor and the
    tool-agent's prompt. A new model call must go through one of those.
- **Hard-code standards, not vendors.** Fine in code: HTTP methods, media types, OpenAPI rules, ID and
  credential naming conventions, limits, and phrase lists that route plain commands. Not fine: a vendor's
  vocabulary, one API's endpoints in examples, or the answer to one known problem. Take those from the loaded
  spec (`sample_call()`, notes, field descriptions) or give the model evidence. A rule earned from one API must
  be checked on unrelated ones before it stays.
- **Secrets never reach the model.** Requests carry the literal placeholder `{{TOKEN}}`; the real
  value is substituted only inside `_do_http_call`, at send time. In the REPL, tokens live in the
  module-level `SECRETS` dict (host -> token), never in `messages`, and come from a hidden prompt
  (`run_grounded_call`) or from `authorize` via LangGraph `interrupt`. In the UI they live in
  Streamlit session state, and `execute_call` puts one in `SECRETS` only for the duration of the
  request.
- **OpenAPI-first.** If a machine-readable spec exists, parse it deterministically (no LLM);
  only fall back to LLM scraping when there's no spec. `parse_openapi`/`_load_spec` accept an
  http(s) URL **or a local file** (`file://` or a bare path), JSON **or YAML** (`yaml.safe_load`).
  A URL may also point *into* a spec rather than at one: doc portals export a piece by appending a
  pointer to the spec's own path (`.../calendly-api/openapi.yaml/components/schemas/Event`).
  `_spec_ancestors` truncates at any `.json`/`.yaml`/`.yml` path segment that has more path after it,
  innermost first, and `find_openapi_spec` tries those at step 0.5 — purely structural, so it covers
  any portal with that shape, and `_is_openapi` still validates every candidate. On the URL above
  that's the difference between 12 fabricated endpoints and the real 61.
- **`$ref` resolution is not optional.** Specs vary wildly in how much they inline: Zoom's file is
  fully expanded, Calendly's has ~500 `$ref`s. `_deref` resolves same-document pointers lazily
  against `_SPEC_ROOT` (set by `parse_openapi`), and every schema walker (`_example_from_schema`,
  `_object_properties`, `_object_required`, `_params_list`, `response_fields`) derefs on entry.
  Skipping it doesn't error — it silently degrades: nested arrays render `[]`, shared parameters
  vanish, and the agent confidently reports an emptier API than the one that exists.
- **Expand nested schemas ALL the way, and announce every cut.** A top-level-only view of a response
  (`collection (array)`) made the agent answer "the exact fields are not specified" about an item
  schema sitting right there in the spec — the same silent-starvation shape as the dropped param
  descriptions. `_schema_tree` walks every level; `endpoint_listing` embeds the full tree
  (`TREE_BUDGET_SINGLE` when one endpoint is in focus, `TREE_BUDGET_MULTI` per candidate otherwise).
  Two guards, and **both report rather than apply silently**: a char budget, and a cycle guard keyed
  on `$ref` NAMES along the current branch (`_deref` only breaks ref→ref chains within one call, so
  `User -> Organization -> User` would otherwise recurse forever). When either fires, `_tree_block`
  appends a `[!] TRUNCATED` marker phrased for the model to relay, and the spec-answering prompts
  instruct it to (`SHORTENED_RULE`, in every prompt that carries spec text). `_fit_prompt` is the last line of
  defence before each `llm.invoke`: it measures the assembled prompt against `MODEL_PROMPT_CHARS`
  and, if over, cuts it, tells the model to say so, **and prints a warning itself** — never rely on
  the 7B to volunteer that its context was clipped. This is the whole project's rule applied to
  context: a partial answer is fine, a partial answer presented as complete is not.
- **Keep everything a real CALL depends on, and audit that you did.** `tests/test_call_fidelity.py`
  walks each fact an HTTP request needs and asserts the parser CAPTURED it, comparing the raw
  document against `ENDPOINT_SCHEMAS`/`AUTH_SCHEMES` — not against the parser's own opinion. Run it
  against any spec (`uv run python tests/test_call_fidelity.py [spec ...]`); it defaults to the
  pinned specs in `tests/fixtures/` and exits non-zero on a HIGH finding. Pin fixtures rather than
  auditing a live URL: Calendly's hosted spec grew 56→61 endpoints between two sessions, and a
  moving target makes a vendor's feature launch look like a parser regression. Fixtures:
  `calendly.yaml` (prose scopes, ~500 `$ref`s), `box-openapi3.json` (OAuth2, multi-host
  per-operation servers, 296 ops), both Petstores (Swagger 2.0 vs 3.0 layouts), `auth_variants.yaml`
  (credential placements).
  It found two bugs that produced confident falsehoods:
  - **Swagger 2.0 layouts differ, and missing them reads as an assertion.** In 2.0 the request body
    is a `parameters` entry (`in: body` / `in: formData`), and the response schema hangs straight
    off the response (`responses.200.schema`), not under `content`. `_op_request_schema` /
    `_op_response_schema` handle both. Before: every Petstore 2 body was `None`, which by the
    `request_required()` contract *asserts* "this endpoint takes no body" — so the agent said
    `POST /pet` needs no payload; and all 20 endpoints appeared to return nothing.
  - **The credential's type is not its location.** `apiKey` is unsendable until you also know
    `in: header` and `name: api_key`. `AUTH_SCHEMES` + `_credential_placement` parse that, and
    `run_grounded_call` builds the header, query parameter, or cookie from it instead of hardcoding
    `Authorization: Bearer`. `credential_options` drives scheme-specific UI labels for PAT/bearer,
    OAuth/OpenID access tokens, API keys, and Basic credentials. Missing or unsupported placement
    must stop request preparation; never guess Bearer. A query-placed key is substituted in
    `_do_http_call`, which matches the percent-encoded placeholder too because `urlencode` mangles
    it on the way in.
  Also carried now, each because its absence turns a documented rejection into a mystery: request
  media type (`encode_body` sends JSON, form, multipart or a raw file to match; anything else is refused), `deprecated`, param constraints (`min`/`max`/
  `pattern` — what a 422 is made of), array `explode` and `style` (`?t=a,b`, `?t=a&t=b`, space- or pipe-separated, and Swagger 2's `collectionFormat`; all applied by `encode_query`), `readOnly`
  (must NOT be sent), prose-only cross-parameter requirements such as "either `organization` or
  `user` is required", and **nested** required fields — `request_required()` is top-level by
  contract, so `_schema_tree` marks `required` per object, which is the only place `invitee.email`
  shows up.
- **Box and Calendly are not "an API".** Both fixtures passed while other public specs crashed or could
  not be called. Before calling a parser or form change done, run the fidelity audit on a few unrelated
  specs too (Stripe, Twilio, Slack, GitHub, Jira, Trello and PagerDuty each differ). The rules that came out of it:
  - `_normalise_schemas()` rewrites 3.1 nullables into 3.0's form once, at parse time.
  - Schemes inside one `security` entry are needed TOGETHER; separate entries are alternatives.
    `auth_requirements` keeps that, and `{{TOKEN2}}` onwards carry the extra credentials.
  - A spec may document no login (GitHub) or an address with a blank (`{company}`). The user supplies
    both in the sidebar; `CHOSEN_SCHEME` keeps their choice from being presented as documented.
  - `page_token` is a paging marker, not a secret.
- **Every wait has a limit.** Ollama gets 3 minutes per answer and 5 for document search
  (`provider.OLLAMA_*_SECONDS`), DeepSeek 120 seconds of silence per try, and a terminal turn 25 steps.
  Each limit gives the user a message. The index is built in batches because Ollama's embedding process
  died on 1,300 endpoints in one request.
- **One spec can mean several HOSTS.** OpenAPI lets an operation (or a path item) override
  `servers[]`, and dropping that builds a URL that looks right and 404s for a reason the request
  does not show. Box's top-level server is `api.box.com/2.0`, but 14 operations live elsewhere:
  uploads on `upload.box.com/api/2.0`, OAuth on `api.box.com` and `account.box.com/api/oauth2`, zip
  content on `dl.boxcloud.com/2.0`. `_server_url` resolves an entry (substituting server-variable
  `default`s — Box's `{box-upload-server}` defaults to `upload.box.com`), `parse_openapi` stores it
  per endpoint, and `endpoint_base_url()` is the single resolver both call paths use. A template
  with no default is NOT guessed: it is stored as `server_template` and the call is refused, because
  a plausible wrong host is worse than a stopped call. The fidelity audit now checks each override
  was CAPTURED (HIGH if dropped) rather than merely that the document has them.
  **Credentials belong to one host.** A call to another
  host needs its own credential, or the user's explicit approval to use the main one there. Both the UI
  and the REPL ask; neither shares one silently.
- **A `#` in a path is part of the name, not of the URL.** Box separates operations with it
  (`GET /shared_items#folders`). Matching uses the whole path; `url_path()` drops the fragment when
  sending, because left in it would swallow the query string.
- **Form text is not wire format.** Streamlit inputs hold strings, so a list default rendered with
  `str()` was sent as `fields=['id', 'type']`. `ui_service.param_input_text()` renders defaults the way
  they are sent (`id,type`, `false`), and `parse_param_input()` turns query-array text back into a list
  so `prepare_call` can apply `explode`. Only documented **defaults** are prefilled; samples
  (`example`) are placeholder hints, because a prefilled sample is sent as if the user chose it. JSON
  body starters follow the same rule: blanks, with samples as hints. The REPL shares both helpers.
- **A prose fallback that fires everywhere will eventually match nothing-in-particular.**
  `_doc_scopes` only runs when `security[]` yields nothing — on Calendly that is every endpoint and
  the prose is real. On Box no operation declares `security` at all, so the fallback ran against all
  296 and invented two scopes: `` `scope` and `templateKey` `` matched because the CLOSING backtick
  of one code span pairs with the OPENING backtick of the next (capturing `and`), and a prose phrase
  was read as an identifier (`manage enterprise properties`). Two guards, both conservative: the
  colon is mandatory (every real form has one — Calendly `Required scopes: \`x\``, Zoom
  `**Scope:** \`x\``), and a scope must be a TOKEN, so any capture containing whitespace is dropped.
  Note the shape of this bug relative to the coverage rule below: there the danger is a zero that
  looks like data; here it was a NON-zero that looked like data. `2/296` was worse than `0/296`.
- **Distinguish "absent" from "empty".** `request_required` returns `None` (no body) vs `[]` (body,
  nothing required); `_op_security` returns scopes *and* scheme names, so a spec that names
  `{oauth2: []}` can still answer "oauth2 authenticates this" instead of "no auth documented".
  Collapsing either pair produces an answer that is wrong in a way that reads as authoritative.
- **An empty structured field does not mean undocumented — check the prose.** Calendly's
  `security[]` is a bare `{oauth2: []}`, yet all 61 endpoints state their scope inside the operation
  `description`: `> #### Required scopes: \`availability:read\``. `_doc_scopes` regexes that out
  (also matching Zoom's `**Scope:** \`...\`` form) and `_op_security` uses it **only as a fallback**
  when `security[]` yields nothing — so a spec that declares scopes properly is never polluted by a
  loose match on the word "scope". Same root cause: `description` was being dropped whenever
  `summary` existed, so per-endpoint constraints ("date range can be no greater than 1 week", "does
  not support keyset pagination") were invisible. They're kept as `notes`, shown in full for a
  single endpoint (`param_detail=True`) and cut to `notes_multi` for the
  active model in UI discovery (`include_notes=True`), always saying so. Their first 200 characters are part of
  what search embeds: that put the right endpoint in the top 4 for 19 of 23 test questions across Calendly, Box
  and Stripe, against 17 before, and replaced a Calendly-only synonym list.
- **Intent routing keeps decisions out of the weak model.** The 7B is unreliable at choosing tools
  and at grounding discipline, so Python decides per turn instead of trusting it. The REPL and
  `ui_service.answer_question()` share most routes:
  - **list/page** (`_listing_request`) -> deterministic slice of the spec ("show me the next 10
    endpoints"), tracked by a `list_cursor`. Kept narrow so a discovery ask ("show me the endpoint
    that creates a meeting") does NOT match and still reaches RAG.
  - **describe** (`DESCRIBE_INTENT`, "what does X do") -> `_find_endpoints` keyword lookup over the
    full spec, phrased by the **bare `llm`** (no tools bound, so it *can't* hallucinate a URL or fire
    a call).
  - **example/payload** (`EXAMPLE_INTENT`) -> synthesize a grounded request/response example from the
    endpoint's stored schema. Honors **direction**: "payload"/"send" -> request body only,
    "response"/"returns" -> response only.
  - **discovery** ("which endpoint lets me…"; the REPL gates it on `QUESTION_SIGNALS`, the UI uses it
    for anything no earlier route claims) -> **RAG**: `nomic-embed-text`
    embeddings of every endpoint (lazy-built on first search via `ensure_endpoint_index`, ~47s once
    per spec, in-memory cosine, no vector DB), retrieve top-k, bare `llm` phrases from ONLY those.
    There's no relevance threshold — an off-topic ask still returns the k nearest, and the prompt
    tells the model to say plainly when none fit (so "create an invoice" vs Zoom -> "no such
    endpoint"). Degrades to keyword search if the embed model is missing.
  - **test/call** -> a real request built from the spec and the user's values, never the model's.
    The REPL uses `run_grounded_call` (prompts for each input, then asks `y/N`); the UI adds an
    inline call builder with prepare, preview and confirm. In the REPL, "test it" with nothing in focus
    asks for an endpoint. If the tool-agent calls `make_api_call` itself, the tool pauses for a preview
    and `y/N` before sending, and the model sees only the status of a successful call.
  - **UI only:** a multi-step ask ("create X, then Y") -> `workflow-brief`, which lists the documented
    operations without the LLM and refuses to claim an order; a question about a failed call ->
    `api-error-follow-up`, answered from the masked request, the response and the endpoint's schema.
  Three routing rules make this reliable:
  - **Method-aware matching.** `_query_methods` maps an explicit token (`patch`) or a CRUD verb
    (`update`->PATCH/PUT, `create`->POST, `delete`->DELETE) to method(s); `_find_endpoints` uses it to
    disambiguate endpoints sharing a path and to break tied segment scores (REST puts the verb in the
    method, not the path). A specificity tiebreak favors the more general path on ties.
  - **`named` is exact-only** (`_named_endpoint`) — true ONLY when the user typed a real path, never a
    fuzzy keyword hit. A fuzzy hit must not masquerade as "user named this endpoint" and pre-empt RAG.
  - **Follow-ups** (`_is_followup`) resolve to `last_endpoint` (the endpoint the previous turn
    settled on) when the message names no path. Three ways to qualify: an explicit back-reference
    ("the response schema of **this endpoint**"); a short subjectless **attribute** question ("what
    scope is needed") — gated on an attribute noun from `ENDPOINT_ATTRS`, because a tersely typed
    *new* search ("cancel an event") carries none and must still reach RAG; or a **nested-field**
    ask ("what's inside `collection`") — a `NESTING_PHRASES` word **plus** a whole-token match
    against `_schema_field_names(focus)`. Both halves are required there: field names are ordinary
    words (`user`, `email`, `status`), so matching the name alone would hijack "which endpoint
    returns a user email" away from discovery. `FRESH_SEARCH` phrasings override all three. This
    routing began as a *reliability substitute* for a weak local model. With a frontier model you
    could delete most of it and give the agent a `search_endpoints` tool. It stays because the
    fallback is still that 7B.

## Session continuity
**At the start of a session:** if a `./sessions/` folder exists, read the most recent file in it
to see where the last session left off before starting new work. Files are named by date-time.
(The SessionStart hook also auto-injects the newest one, cut to its first 6,000 characters, so open
the file itself for the full next steps.)

**At the end of a session:** when the user says **"wrap up and save the summary"**, write a new
file `./sessions/session_<YYYY-MM-DD_HHmmss>.md` yourself (use the Write tool). Cover: what we
worked on, decisions made, current state, and concrete next steps. Use ONLY what actually happened
this session — do not invent files, commands, or results. A Claude-written summary is preferred
over the hook's automatic raw-excerpt fallback.
