"""Which LLM backend is in play, and whether we got the one we asked for.

The agent prefers the DeepSeek API and falls back to local Ollama when DeepSeek isn't
usable. The fallback is the whole point of this module: a 7B local model and a frontier
hosted model produce answers that look equally authoritative, so a SILENT downgrade is
the most dangerous failure this project can have. Every fallback records a reason, and
`status_banner()` exists so no entry point can forget to say so.

Resolution is deliberately split in two:

  * `chat_model()` decides from CONFIG ONLY (env vars, key presence). No network. Safe at
    import time, so the network-free test suites stay network-free.
  * `probe()` makes one real (tiny) call to prove the backend actually answers. Entry
    points call it; tests don't. It can downgrade a config-level "deepseek" to ollama.

Env vars:
  LLM_PROVIDER      auto (default) | deepseek | ollama
  DEEPSEEK_API_KEY  required for deepseek
  DEEPSEEK_MODEL    default deepseek-v4-flash
  OLLAMA_MODEL      default qwen2.5:7b
"""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Load .env from the repo root regardless of the caller's working directory: Streamlit,
# pytest and `uv run` all start from different places.
load_dotenv(Path(__file__).resolve().parent / ".env")

DEEPSEEK_DEFAULT_MODEL = "deepseek-v4-flash"
OLLAMA_DEFAULT_MODEL = "qwen2.5:7b"
EMBED_MODEL = "nomic-embed-text"

# DeepSeek V4 enables "thinking mode" by default at effort high. Two problems: it REJECTS the
# forced tool_choice that `with_structured_output()` relies on (HTTP 400), and it silently
# ignores temperature/top_p/penalties — the docs say setting them "will not trigger an error
# but will also have no effect". The first breaks the extractor loudly; the second would break
# determinism quietly, which is worse. Keep it off.
_THINKING_OFF = {"thinking": {"type": "disabled"}}

# Set when a live probe proves DeepSeek unusable. STICKY for the life of the process: without it
# `chat_model()` re-resolves from config, sees a key present, and hands back a DeepSeek client
# again — silently undoing the fallback and rebuilding on the backend we just proved is dead.
_DEEPSEEK_DISABLED = ""   # empty = usable; otherwise the reason it was ruled out

PROVIDER_STATUS: dict[str, Any] = {
    "requested": "",     # what config asked for
    "active": "",        # what we actually got
    "model": "",         # active chat model id
    "fell_back": False,  # True only when we wanted deepseek and ended on ollama
    "reason": "",        # why, in a sentence the user can act on
    "probed": False,     # has a live call confirmed the backend answers?
    "resolved_at": "",
}


def _requested_provider() -> str:
    choice = (os.getenv("LLM_PROVIDER") or "auto").strip().lower()
    return choice if choice in {"auto", "deepseek", "ollama"} else "auto"


def _deepseek_key() -> str:
    key = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
    return "" if not key or "REPLACE_ME" in key else key


def deepseek_model_name() -> str:
    return (os.getenv("DEEPSEEK_MODEL") or DEEPSEEK_DEFAULT_MODEL).strip()


def ollama_model_name() -> str:
    return (os.getenv("OLLAMA_MODEL") or OLLAMA_DEFAULT_MODEL).strip()


def _build_deepseek(temperature: float, model: str):
    from langchain_deepseek import ChatDeepSeek
    return ChatDeepSeek(
        model=model,
        temperature=temperature,
        api_key=_deepseek_key(),
        extra_body=_THINKING_OFF,
    )


def _build_ollama(temperature: float, model: str, num_ctx: int):
    from langchain_ollama import ChatOllama
    return ChatOllama(model=model, temperature=temperature, num_ctx=num_ctx)


def _record(active: str, model: str, *, fell_back: bool, reason: str) -> None:
    PROVIDER_STATUS.update(
        requested=_requested_provider(),
        active=active,
        model=model,
        fell_back=fell_back,
        reason=reason,
        resolved_at=datetime.now().astimezone().isoformat(timespec="seconds"),
    )


def chat_model(temperature: float = 0, num_ctx: int = 8192, model: str | None = None):
    """The chat model for this process, decided from configuration alone (no network)."""
    requested = _requested_provider()

    if requested == "ollama":
        name = model or ollama_model_name()
        # An explicit choice is not a degrade: no fallback flag, no warning.
        _record("ollama", name, fell_back=False, reason="LLM_PROVIDER=ollama was requested.")
        return _build_ollama(temperature, name, num_ctx)

    if _DEEPSEEK_DISABLED:
        name = model or ollama_model_name()
        _record("ollama", name, fell_back=True, reason=_DEEPSEEK_DISABLED)
        return _build_ollama(temperature, name, num_ctx)

    if not _deepseek_key():
        name = model or ollama_model_name()
        _record(
            "ollama", name, fell_back=True,
            reason=("DEEPSEEK_API_KEY is not set, so the local Ollama model is being used "
                    "instead. Answers come from a 7B local model, not DeepSeek."),
        )
        return _build_ollama(temperature, name, num_ctx)

    name = model or deepseek_model_name()
    _record("deepseek", name, fell_back=False, reason="")
    return _build_deepseek(temperature, name)


def probe(timeout_note: str = "") -> dict[str, Any]:
    """Prove the active backend actually answers. May downgrade deepseek -> ollama.

    Returns PROVIDER_STATUS. Costs one token of output on DeepSeek; call it from entry
    points (CLI, Streamlit), never from network-free tests.
    """
    # `streamlit.testing.AppTest` executes the whole app, so the UI's startup probe would fire a
    # real API call on every run of a suite documented as network-free. Tests set this; it leaves
    # `probed` False, so the status honestly reads "unverified" rather than claiming confirmation.
    if (os.getenv("LLM_SKIP_PROBE") or "").strip().lower() in {"1", "true", "yes"}:
        return PROVIDER_STATUS

    if PROVIDER_STATUS["active"] != "deepseek":
        PROVIDER_STATUS["probed"] = True
        return PROVIDER_STATUS

    try:
        _build_deepseek(0, PROVIDER_STATUS["model"]).invoke(
            "Reply with the single character: k", config={"max_tokens": 1}
        )
        PROVIDER_STATUS["probed"] = True
        return PROVIDER_STATUS
    except Exception as exc:  # noqa: BLE001 - any failure means "not usable", and we say which
        global _DEEPSEEK_DISABLED
        detail = f"{type(exc).__name__}: {exc}"
        if len(detail) > 300:
            detail = detail[:300] + "..."
        # Sticky, so a later chat_model() call cannot quietly resurrect the dead backend.
        _DEEPSEEK_DISABLED = (
            f"DeepSeek did not respond, so the local Ollama model is being used instead. "
            f"Answers come from a 7B local model, not DeepSeek. Cause -> {detail}{timeout_note}"
        )
        _record("ollama", ollama_model_name(), fell_back=True, reason=_DEEPSEEK_DISABLED)
        PROVIDER_STATUS["probed"] = True
        return PROVIDER_STATUS


def status_line() -> str:
    """One-line summary, safe for a UI badge."""
    s = PROVIDER_STATUS
    if not s["active"]:
        return "LLM provider: not initialised"
    confirmed = "confirmed" if s["probed"] else "unverified"
    label = f"{s['active']} ({s['model']}, {confirmed})"
    return f"[!] FELL BACK to {label}" if s["fell_back"] else f"LLM provider: {label}"


def status_banner() -> str:
    """Multi-line banner for the CLI. Loud when it is a fallback, quiet when it isn't."""
    s = PROVIDER_STATUS
    if not s["fell_back"]:
        return status_line()
    rule = "!" * 78
    return "\n".join([
        rule,
        "[!] LLM PROVIDER FELL BACK",
        f"    requested : {s['requested']}",
        f"    active    : {s['active']} ({s['model']})",
        f"    reason    : {s['reason']}",
        rule,
    ])


# How much text may be assembled for the ACTIVE backend. DeepSeek carries 1M tokens; the Ollama
# fallback carries 8192 (~32k chars) — a 120x gap, so one static set of budgets cannot serve both.
# Sized for DeepSeek, the local model would receive a prompt it silently could not hold; sized for
# Ollama, DeepSeek is starved for no reason. The ollama row is exactly the pre-DeepSeek behaviour.
#
# NOTE these are per-PROMPT budgets, not per-spec. Retrieval is what keeps them independent of spec
# size: a discovery turn sends k candidates, never the whole API, so a 1000-endpoint spec costs the
# same per turn as a 60-endpoint one. That is why the embedding index stays.
CONTEXT_PROFILES: dict[str, dict[str, int]] = {
    "deepseek": {
        "prompt_chars": 120_000,   # ~30k tokens: 3% of context, still catches a runaway prompt
        "tree_single": 12_000,     # one endpoint in focus — a full tree is ~2.9k, so rarely cut
        "tree_multi": 3_000,       # per candidate; 900 was truncating ordinary Calendly endpoints
        "chunk": 28_000,           # scrape-path extraction chunk (~7k tokens)
        "chunk_overlap": 4_000,
        "search_k": 8,             # UI discovery candidates
    },
    "ollama": {
        "prompt_chars": 18_000,
        "tree_single": 4_000,
        "tree_multi": 900,
        "chunk": 7_000,
        "chunk_overlap": 1_500,
        "search_k": 4,             # measured: more candidates made the 7B ignore operation notes
    },
}


def context_profile() -> dict[str, int]:
    """Budgets for whichever backend is actually active. Default to the conservative local row:
    an unresolved provider must never hand a 1M-sized prompt to an 8k model."""
    return dict(CONTEXT_PROFILES.get(PROVIDER_STATUS["active"] or "ollama",
                                     CONTEXT_PROFILES["ollama"]))


def embeddings():
    """Embeddings stay local: DeepSeek has no embedding endpoint. This is deliberate, not
    a leftover — retrieval is local, reasoning is remote."""
    from langchain_ollama import OllamaEmbeddings
    return OllamaEmbeddings(model=EMBED_MODEL)
