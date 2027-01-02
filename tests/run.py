"""Run the test suites side by side and print only what matters.

    uv run python tests/run.py          while working: suites for files changed since they last passed
    uv run python tests/run.py full     before a commit or push: every offline suite
    uv run python tests/run.py live     before a release: every offline suite, then real answers from both
                                        models (makes a few paid DeepSeek calls)

A passing suite is one line. A failing one shows its failed checks; its full output is in the log named.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(tempfile.gettempdir()) / f"onboarding-agent-tests-{hashlib.sha1(str(ROOT).encode()).hexdigest()[:8]}"
PASSED = WORK / "passed.json"
LIMIT_SECONDS = 300

# The files each suite mainly checks. Quick mode trusts this list, so it can miss a side effect between
# files; `full` never uses it.
COVERS = {
    "call_fidelity": ["agent.py"],
    "onboard_evidence": ["agent.py", "scraper.py"],
    "mention_check": ["agent.py"],
    "provider_fallback": ["provider.py"],
    "credentials": ["agent.py", "ui_service.py", "session_memory.py", "redaction.py", "streamlit_app.py"],
    "request_building": ["agent.py", "ui_service.py", "redaction.py"],
    "endpoint_index": ["endpoint_index.py", "agent.py", "ui_service.py", "streamlit_app.py"],
    "general_apis": ["agent.py", "provider.py", "session_memory.py", "redaction.py"],
    "ui_service": ["agent.py", "ui_service.py"],
    "conversation": ["ui_service.py", "session_memory.py", "redaction.py", "provider.py"],
    "streamlit_sessions": ["streamlit_app.py", "ui_service.py", "session_memory.py"],
    "streamlit_workflows": ["streamlit_app.py"],
}
SHARED = ["pyproject.toml", "uv.lock"]


def fingerprint(suite: str) -> str:
    files = [ROOT / name for name in [*COVERS[suite], *SHARED]]
    files += [Path(__file__), ROOT / "tests" / f"test_{suite}.py", *sorted((ROOT / "tests/fixtures").iterdir())]
    digest = hashlib.sha1()
    for path in files:
        digest.update(path.read_bytes() if path.exists() else b"-")
    return digest.hexdigest()


def run(suite: str, label: str = "", **env: str) -> tuple[bool, str]:
    log, started = WORK / f"{label or suite}.log", time.monotonic()
    with log.open("w", encoding="utf-8") as out:
        try:
            code = subprocess.run(
                [sys.executable, str(ROOT / "tests" / f"test_{suite}.py")], cwd=ROOT, stdout=out,
                stderr=subprocess.STDOUT, timeout=LIMIT_SECONDS,
                env={**os.environ, "PYTHONIOENCODING": "utf-8", **env}).returncode
        except subprocess.TimeoutExpired:
            code = f"stopped after {LIMIT_SECONDS} seconds"
    seconds = f"{time.monotonic() - started:.0f}s"
    if code == 0:
        return True, f"ok    {label or suite} ({seconds})"
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    shown = [line.strip() for line in lines if "[FAIL]" in line] or lines[-6:]
    return False, "\n".join([f"FAIL  {label or suite} ({seconds}, result: {code})",
                             *(f"        {line[:200]}" for line in shown[:12]), f"        full output: {log}"])


def main(mode: str) -> int:
    if mode not in ("quick", "full", "live"):
        print(__doc__)
        return 2
    missing = {p.stem[5:] for p in (ROOT / "tests").glob("test_*.py")} - set(COVERS) - {"live_agent_journeys"}
    if missing:         # a new suite that nobody listed would never run
        print(f"Add to COVERS in tests/run.py: {', '.join(sorted(missing))}")
        return 1
    WORK.mkdir(exist_ok=True)
    try:
        passed = json.loads(PASSED.read_text())
    except (OSError, ValueError):
        passed = {}
    now = {suite: fingerprint(suite) for suite in COVERS}
    todo = [s for s in COVERS if mode != "quick" or passed.get(s) != now[s]]
    ok = True
    # Each suite is a whole Python process that loads the app, so leave the computer some room.
    with concurrent.futures.ThreadPoolExecutor(max(2, min(6, (os.cpu_count() or 4) // 2))) as pool:
        for suite, (good, text) in zip(todo, pool.map(run, todo)):
            print(text, flush=True)
            ok &= good
            passed[suite] = now[suite] if good else ""
    PASSED.write_text(json.dumps(passed))
    if len(todo) < len(COVERS):
        print(f"      {len(COVERS) - len(todo)} unchanged since they last passed, so skipped")
    if mode == "live" and ok:
        for backend in ("auto", "ollama"):       # one at a time: both use the local GPU for search
            good, text = run("live_agent_journeys", f"live-{backend}", LLM_PROVIDER=backend)
            print(text, flush=True)
            ok &= good
    print("ALL PASS" if ok else "SOMETHING FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "quick"))
