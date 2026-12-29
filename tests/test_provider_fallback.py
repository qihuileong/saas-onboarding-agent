"""Backend selection and the announced fallback. Network-free: no model is ever invoked.

The thing under test is not "does DeepSeek work" — it is "when DeepSeek does NOT work, does the
process say so and stay said". A silent downgrade to the local 7B is this project's worst failure
mode: every grounding guard still passes and every answer still reads as authoritative.
"""
import importlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ok = True


def check(label, cond):
    global ok
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}")
    ok = ok and bool(cond)


def fresh(**env):
    """Reimport provider under a specific environment, so no test inherits sticky state."""
    # LLM_SKIP_PROBE is cleared too: this suite exercises probe() directly with a stubbed backend,
    # so an ambient skip flag (set by the Streamlit suite, or exported in a shell) would silently
    # turn the downgrade cases into no-ops that still "pass" the early checks.
    for key in ("LLM_PROVIDER", "DEEPSEEK_API_KEY", "DEEPSEEK_MODEL", "OLLAMA_MODEL",
                "LLM_SKIP_PROBE"):
        os.environ.pop(key, None)
    os.environ.update({k: v for k, v in env.items() if v is not None})
    sys.modules.pop("provider", None)
    mod = importlib.import_module("provider")
    # `.env` on disk would otherwise reintroduce a real key and make these cases untestable.
    mod.load_dotenv = lambda *a, **k: None
    # LLM_SKIP_PROBE is cleared too: this suite exercises probe() directly with a stubbed backend,
    # so an ambient skip flag (set by the Streamlit suite, or exported in a shell) would silently
    # turn the downgrade cases into no-ops that still "pass" the early checks.
    for key in ("LLM_PROVIDER", "DEEPSEEK_API_KEY", "DEEPSEEK_MODEL", "OLLAMA_MODEL",
                "LLM_SKIP_PROBE"):
        os.environ.pop(key, None)
    os.environ.update({k: v for k, v in env.items() if v is not None})
    return mod


print("=== 1. a key present selects DeepSeek ===")
P = fresh(DEEPSEEK_API_KEY="sk-test-not-used-offline")
model = P.chat_model()
check("active backend is deepseek", P.PROVIDER_STATUS["active"] == "deepseek")
check("not reported as a fallback", P.PROVIDER_STATUS["fell_back"] is False)
check("model object is ChatDeepSeek", type(model).__name__ == "ChatDeepSeek")
check("thinking mode is disabled at construction",
      P._THINKING_OFF == {"thinking": {"type": "disabled"}})

print("\n=== 2. no key falls back to Ollama, and SAYS it fell back ===")
P = fresh()
model = P.chat_model()
check("active backend is ollama", P.PROVIDER_STATUS["active"] == "ollama")
check("flagged as a fallback", P.PROVIDER_STATUS["fell_back"] is True)
check("model object is ChatOllama", type(model).__name__ == "ChatOllama")
check("reason names the missing key", "DEEPSEEK_API_KEY" in P.PROVIDER_STATUS["reason"])
check("reason warns the answers are from a 7B local model",
      "7B local model" in P.PROVIDER_STATUS["reason"])
check("banner is loud", "[!] LLM PROVIDER FELL BACK" in P.status_banner())

print("\n=== 3. an explicit ollama choice is NOT a degrade ===")
P = fresh(LLM_PROVIDER="ollama", DEEPSEEK_API_KEY="sk-test-not-used-offline")
P.chat_model()
check("active backend is ollama", P.PROVIDER_STATUS["active"] == "ollama")
check("not flagged as a fallback", P.PROVIDER_STATUS["fell_back"] is False)
check("banner is quiet", "FELL BACK" not in P.status_banner())

print("\n=== 4. a failed probe downgrades, and the downgrade STICKS ===")
# Regression: chat_model() re-resolves from config. Without a sticky disable it sees a key,
# hands back a DeepSeek client again, and erases the fallback it just recorded — leaving the
# process pointed at a backend already proven dead, with fell_back reset to False.
P = fresh(DEEPSEEK_API_KEY="sk-test-not-used-offline")
P.chat_model()
check("starts on deepseek", P.PROVIDER_STATUS["active"] == "deepseek")


class _Dead:
    def invoke(self, *a, **k):
        raise RuntimeError("connection refused")


P._build_deepseek = lambda *a, **k: _Dead()      # no network; simulate an unreachable backend
P.probe()
check("probe downgraded to ollama", P.PROVIDER_STATUS["active"] == "ollama")
check("flagged as a fallback", P.PROVIDER_STATUS["fell_back"] is True)
check("reason carries the cause", "connection refused" in P.PROVIDER_STATUS["reason"])
check("probe is recorded", P.PROVIDER_STATUS["probed"] is True)

rebuilt = P.chat_model()   # what agent._bind_llm() does after a downgrade
check("a later chat_model() does NOT resurrect deepseek", type(rebuilt).__name__ == "ChatOllama")
check("fallback flag survives the rebuild", P.PROVIDER_STATUS["fell_back"] is True)
check("status line still warns", "FELL BACK" in P.status_line())

print("\n=== 5. embeddings are always local ===")
P = fresh(DEEPSEEK_API_KEY="sk-test-not-used-offline")
P.chat_model()
check("embedder is Ollama even on deepseek", type(P.embeddings()).__name__ == "OllamaEmbeddings")

print("\n=== 6. context budgets follow the active backend ===")
P = fresh(DEEPSEEK_API_KEY="sk-test-not-used-offline")
P.chat_model()
big = P.context_profile()
P2 = fresh()          # no key -> ollama
P2.chat_model()
small = P2.context_profile()
check("deepseek gets a larger prompt ceiling", big["prompt_chars"] > small["prompt_chars"])
check("deepseek gets a larger per-candidate tree", big["tree_multi"] > small["tree_multi"])
check("deepseek gets larger scrape chunks", big["chunk"] > small["chunk"])
check("ollama row preserves the pre-DeepSeek values",
      (small["prompt_chars"], small["tree_single"], small["tree_multi"], small["chunk"])
      == (18_000, 4_000, 900, 7_000))
# An unresolved provider must not hand a 1M-sized prompt to an 8k model.
P3 = fresh()
P3.PROVIDER_STATUS["active"] = ""
check("an unresolved provider defaults to the CONSERVATIVE budgets",
      P3.context_profile()["prompt_chars"] == small["prompt_chars"])

print("\n=== 7. agent exposes the rebinding entry point ===")
P = fresh(DEEPSEEK_API_KEY="sk-test-not-used-offline")
import agent as A  # noqa: E402
check("agent.verify_provider exists", callable(getattr(A, "verify_provider", None)))
check("agent._bind_llm exists", callable(getattr(A, "_bind_llm", None)))

print("\n" + ("ALL PASS" if ok else "FAILURES ABOVE"))
sys.exit(0 if ok else 1)
