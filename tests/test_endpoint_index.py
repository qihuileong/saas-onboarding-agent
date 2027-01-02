"""Reading specs as JSON or YAML, and building the search index in the background: progress, hangs,
failures, cancelling, several tabs, and questions asked before it is ready. Network-free: the search
model is scripted, and the tests decide when it answers."""
from pathlib import Path
import json
import os
import sys
import tempfile
import threading
import time

os.environ["LLM_SKIP_PROBE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest
import yaml

import agent as A
import endpoint_index as X
import provider
import ui_service as UI

FIXTURES = ROOT / "tests" / "fixtures"
failures = 0


def check(condition, label):
    global failures
    failures += not condition
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}", flush=True)


def until(condition, seconds=10):
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        time.sleep(0.01)
    return bool(condition())


def error(call):
    try:
        call()
    except Exception as exc:
        return exc
    return None


def no_model(*_args):
    raise RuntimeError("no AI model in this suite")


A.ask_structured = no_model         # a question that searches would otherwise make a real DeepSeek call


class Search:
    """A search model the tests control. It waits while `gate` is closed."""

    def __init__(self, fail=None, gate_open=True):
        self.fail, self.batches, self.active, self.most = fail, [], 0, 0
        self.gate, self.lock = threading.Event(), threading.Lock()
        if gate_open:
            self.gate.set()

    def embed_documents(self, texts):
        with self.lock:
            self.batches.append(list(texts))
            self.active += 1
            self.most = max(self.most, self.active)
        try:
            self.gate.wait(30)
            if self.fail:
                raise self.fail
            return [[float(len(t)), 1.0] for t in texts]
        finally:
            with self.lock:
                self.active -= 1

    def embed_query(self, text):
        return [1.0, 1.0]


print("=== 1. JSON or YAML, decided by content ===")
for path in sorted(p for p in FIXTURES.iterdir() if p.suffix in (".json", ".yaml", ".yml")):
    text = path.read_text(encoding="utf-8")
    check(A._parse_spec_text(text) == yaml.safe_load(text), f"{path.name} reads the same as before")
small = {"openapi": "3.0.3", "info": {"title": "café", "version": "1"}, "paths": {}}
with tempfile.TemporaryDirectory() as folder:
    def saved(name, text, encoding="utf-8"):
        path = Path(folder) / name
        path.write_text(text, encoding=encoding)
        return str(path)

    real_yaml, yaml.load = yaml.load, lambda *a, **k: (_ for _ in ()).throw(AssertionError("YAML used"))
    try:
        check(A._load_spec(saved("no_extension", json.dumps(small))) == small, "JSON never goes to the slow reader")
    finally:
        yaml.load = real_yaml
    check(A._load_spec(saved("wrong.json", yaml.safe_dump(small))) == small, "YAML in a .json file still loads")
    check(A._load_spec(saved("mark.json", json.dumps(small), "utf-8-sig")) == small, "a Windows byte mark is ignored")
    check(A._load_spec(saved("comma.json", '{"openapi": "3.0.3", "paths": {},}'))["openapi"] == "3.0.3",
          "JSON with a trailing comma still loads")
    for name, text in {"page": "<!doctype html><p>a: b: c</p>", "empty": "", "list": "[1, 2]", "broken": '{"openapi": ',
                       "text": "just words"}.items():
        check(A._is_openapi(saved(name, text)) is False, f"not a spec, and no crash: {name}")

print("\n=== 2. The background job ===")
texts = [f"endpoint {'x' * i}" for i in range(60)]
search = Search(gate_open=False)
started = time.monotonic()
job = X.IndexJob("spec", texts, search.embed_documents).start()
check(time.monotonic() - started < 0.5 and job.state == "running" and job.done == 0, "starting doesn't wait")
search.gate.set()
check(until(lambda: job.state != "running") and job.state == "ready", "it finishes")
check([v[0] for v in job.vectors] == [len(t) for t in texts] and job.done == 60, "every vector matches its endpoint")
check([len(b) for b in search.batches] == [25, 25, 10], "work goes in small batches")

seen, slow = [], Search()
X.embed_in_batches(texts, slow.embed_documents, 10, seen.append)
check(seen == [25, 50, 60], "progress counts up")

search = Search(fail=ConnectionError("refused"))
job = X.IndexJob("spec", texts, search.embed_documents).start()
check(until(lambda: job.state == "failed") and not job.vectors and not job.timed_out, "Ollama being off ends it")
time.sleep(0.3)
check(len(search.batches) == 1, "it tries once and never retries by itself")
job = X.IndexJob("spec", texts, lambda batch: [[1.0]]).start()
check(until(lambda: job.state == "failed") and "1 results for 25" in str(job.error) and not job.vectors,
      "a short reply is refused, not matched to the wrong endpoints")

hung = Search(gate_open=False)
job = X.IndexJob("spec", texts, hung.embed_documents, limit=0.3).start()
check(until(lambda: job.state == "failed", 2) and job.timed_out and "matched by keyword" in str(job.error),
      "a search model that never replies is reported at the time limit")
waiting = X.IndexJob("spec", texts, Search().embed_documents, limit=0.3).start()
check(until(lambda: waiting.state == "failed", 2), "a job queued behind it also ends at its own limit")
hung.gate.set()
time.sleep(0.3)
check(job.state == "failed" and not job.vectors and len(hung.batches) == 1, "a late reply changes nothing, and work stops")

search = Search(gate_open=False)
job = X.IndexJob("spec", texts, search.embed_documents).start()
until(lambda: search.batches)
job.cancel()
search.gate.set()
time.sleep(0.3)
check(job.state == "cancelled" and len(search.batches) == 1 and not job.vectors, "cancelling stops after the current batch")

search = Search()
jobs = [X.IndexJob(n, texts, search.embed_documents).start() for n in range(4)]
check(until(lambda: all(j.state == "ready" for j in jobs)) and search.most == 1, "four tabs index one at a time")
real_thread, X.threading.Thread = threading.Thread, lambda **k: type("T", (), {
    "start": lambda self: (_ for _ in ()).throw(RuntimeError("can't start new thread"))})()
try:
    job = X.IndexJob("spec", texts, search.embed_documents).start()
finally:
    X.threading.Thread = real_thread
check(job.state == "failed", "a computer with no threads left gets a message, not a crash")
check(until(lambda: not any(t.name == "endpoint-index" for t in threading.enumerate())), "no thread is left running")

print("\n=== 3. Questions ===")
spec = A.parse_openapi(str(FIXTURES / "calendly.yaml"))
A.grounded_answer_text = lambda prompt, current: answered.append(prompt) or ("Scripted answer.", "")
answered, asked = [], []


def pending(current):
    asked.append(current)
    raise X.IndexPending


check(isinstance(error(lambda: UI.answer_question(spec, "which endpoint cancels a meeting?", ensure_index=pending)),
                 X.IndexPending) and not answered, "a question that needs search reports it isn't ready")
asked.clear()
UI.answer_question(spec, "call GET /users/me", ensure_index=pending)
UI.answer_question(spec, "describe GET /users/me", ensure_index=pending)
check(not asked, "calls and named endpoints don't wait for search")

print("\n=== 4. The page ===")


def find(elements, label):
    return next(e for e in elements if e.label == label)


def load(at, name="calendly.yaml"):
    find(at.text_input, "Docs URL or local spec path").input(str(FIXTURES / name))
    find(at.button, "Onboard API").click()
    at.run()


def app(search, name="calendly.yaml"):
    A.embedder = search
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    load(at, name)
    return at


def say(at, text):
    at.chat_input[0].set_value(text)
    at.run()


def shown(at):
    return " ".join(str(e.value) for group in (at.markdown, at.info, at.warning, at.error) for e in group)


def finished(at):
    return until(lambda: at.session_state["index_job"].state != "running")


def said(at, role):
    return [m["content"] for m in at.session_state["messages"] if m["role"] == role]


QUESTION = "which endpoint cancels a meeting?"
SKIP = "Answer now with keyword matching"
search = Search(gate_open=False)
at = app(search)
check(not at.exception and at.session_state["spec"] is not None and at.session_state["index_job"].state == "running",
      "loading finishes while search is still being prepared")
check(SKIP not in [b.label for b in at.button] and not at.chat_input[0].disabled, "Chat is open straight away")
find(at.text_input, "Filter endpoints").input("users")
at.run()
check(not at.exception and "users" in find(at.text_input, "Filter endpoints").value, "the other tabs work meanwhile")
answered.clear()
say(at, QUESTION)
check(not at.exception and at.chat_input[0].disabled and "I'll answer as soon as search is ready" in shown(at),
      "an early question waits, and says so")
for _ in range(3):
    at.run()
check(said(at, "user") == [QUESTION] and not answered and at.session_state["index_job"].state == "running",
      "clicking around keeps one copy of the question and doesn't restart anything")
search.gate.set()
finished(at)
at.run()
check(len(answered) == 1 and said(at, "assistant")[-1] == "Scripted answer." and said(at, "user") == [QUESTION],
      "it is answered once when search is ready")
check(not at.chat_input[0].disabled and "Search was limited" not in shown(at), "Chat is open again")
count = len(search.batches)
at.run()
say(at, "which endpoint lists event types?")
check(len(search.batches) == count and len(answered) == 2, "later questions reuse the index")
check([t["status"] for t in at.session_state["traces"] if t["name"] == "chat_turn"] == ["waiting", "ok", "ok"],
      "no trace is left showing as running")

search = Search(gate_open=False)
at = app(search)
answered.clear()
say(at, QUESTION)
find(at.button, SKIP).click()
at.run()
check(len(answered) == 1 and "You chose not to wait" in said(at, "assistant")[-1] and not at.chat_input[0].disabled
      and at.session_state["index_job"].state == "running", "not waiting gives a keyword answer and keeps preparing")
first = at.session_state["index_job"]
find(at.text_input, "Docs URL or local spec path").input(str(FIXTURES / "missing.yaml"))
find(at.button, "Onboard API").click()
at.run()
check(at.session_state["index_job"] is first and first.state == "running", "a failed load keeps the current API's search")
say(at, QUESTION)
load(at, "auth_variants.yaml")
check(first.state == "cancelled" and at.session_state["waiting_question"] is None and not at.exception,
      "loading another API drops the old search and its waiting question")
search.gate.set()
finished(at)
at.run()
say(at, "which endpoint uses a cookie?")
check(A._INDEXED_FOR is at.session_state["spec"] and len(A.ENDPOINT_VECS) == len(at.session_state["spec"].endpoints),
      "the new API only gets its own index")

search = Search(fail=ConnectionError("refused"))
at = app(search)
finished(at)
at.run()
check("Check that Ollama is running" in shown(at) and not at.exception, "a failure is visible before anyone asks")
answered.clear()
say(at, QUESTION)
finished(at)
for _ in range(4):
    at.run()
check(len(search.batches) == 2 and len(answered) == 1 and "Search was limited" in said(at, "assistant")[-1],
      "a question tries search once more, then answers by keyword without looping")
search.fail = None
say(at, QUESTION)
finished(at)
at.run()
check(said(at, "assistant")[-1] == "Scripted answer." and "Check that Ollama" not in str(at.warning),
      "it recovers once Ollama is back")

real_limit, provider.OLLAMA_SEARCH_SECONDS = provider.OLLAMA_SEARCH_SECONDS, 0.5
search = Search(gate_open=False)
at = app(search)
answered.clear()
say(at, QUESTION)
finished(at)
at.run()
say(at, QUESTION)
check(len(answered) == 2 and len(search.batches) == 1 and "didn't finish" in said(at, "assistant")[-1],
      "a hung search model is given up on, and later questions don't wait for it again")
provider.OLLAMA_SEARCH_SECONDS = real_limit
search.gate.set()

search = Search(gate_open=False)
one, two = app(search), app(search, "auth_variants.yaml")
search.gate.set()
finished(one), finished(two)
one.run(), two.run()
say(one, QUESTION)
mine = A._INDEXED_FOR is one.session_state["spec"] and len(A.ENDPOINT_VECS) == len(one.session_state["spec"].endpoints)
say(two, "which endpoint uses a cookie?")
check(mine and A._INDEXED_FOR is two.session_state["spec"] and search.most == 1
      and len(A.ENDPOINT_VECS) == len(two.session_state["spec"].endpoints), "two tabs with two APIs don't mix")

secret = "sk_test_" + "a1B2c3D4e5F6g7H8"
search = Search(gate_open=False)
at = app(search)
say(at, f"which endpoint cancels a meeting? my api key: {secret}")
check(secret not in json.dumps(at.session_state["waiting_question"]) and secret not in str(at.session_state["messages"]),
      "a key typed in a waiting question isn't kept")
search.gate.set()
finished(at)
at.run()
check("looked like a credential" in shown(at), "and the warning about it still appears")

print(f"\n{'ALL PASS' if not failures else f'{failures} FAILED'}")
sys.exit(1 if failures else 0)
