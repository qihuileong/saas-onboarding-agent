# SaaS Onboarding Agent

Reads a SaaS product's API docs, extracts a structured API spec, answers questions about it, and helps
the user send real, reviewed API calls. See [README.md](README.md) for the overview and design decisions.

## Commands
- `uv run streamlit run streamlit_app.py`: browser UI
- `uv run python agent.py`: terminal version
- `uv run python tests/run.py`: test suites affected by your changes
- `uv run python tests/run.py full`: everything offline; run before a commit or push
- `uv run python tests/run.py live`: real model answers (makes paid DeepSeek calls if a key is set)

Dependencies are managed with uv. Python 3.14+.

## Key files
- `streamlit_app.py`: browser UI and session state
- `ui_service.py`: chat routing, call preparation and execution, traces; no Streamlit imports
- `agent.py`: LangGraph agent, OpenAPI parsing, endpoint search, terminal loop
- `endpoint_index.py`: builds the search index in the background, with a time limit
- `provider.py`: the only place models are built; DeepSeek with an announced Ollama fallback
- `session_memory.py`: conversation memory and remembered IDs, never written to disk
- `redaction.py`: every credential-redaction rule
- `scraper.py`: docs-page fetching and crawling

## Rules
- **Parse before you prompt.** If an OpenAPI spec exists, plain code reads it. The LLM extracts only from pages
  that contain real `METHOD /path` evidence; otherwise onboarding stops.
- **Search in the API's own words.** DeepSeek rewords each question before search, which is always local and only
  returns endpoints from the loaded spec.
- **Check the output.** Endpoints named in a spec-based answer are checked against the spec.
- **Never fail silently.** Truncated context, scraped specs and model fallbacks must all be announced.
- **A person approves every real request.** Keep the prepare, review, send flow.
- **Secrets never reach the model.** Requests carry a placeholder until send time, and every new model call must
  go through the redaction layer.
- **Say what leaves the machine.** If a prompt's inputs change, update `ui_service.PRIVACY_DETAILS`, the sidebar
  and the README.
- **Hard-code standards, not vendors.** Test parser changes against several unrelated APIs.
