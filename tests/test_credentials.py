"""No credential may reach the AI model, by any route. The fake model below records exactly what it is
given, after every step the real one goes through. Network-free."""
from pathlib import Path
import base64
import json
import os
import re
import sys

os.environ["LLM_PROVIDER"] = "ollama"
os.environ["LLM_SKIP_PROBE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from langchain_core.messages import AIMessage, HumanMessage
from streamlit.testing.v1 import AppTest

import agent as A
import redaction as R
import session_memory as M
import ui_service as UI

failures = 0


def check(condition, label):
    global failures
    failures += not condition
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


class Recorder:
    """Stands in for the model at the very last step, `llm.invoke`."""
    seen: list[str] = []

    def invoke(self, prompt, *args, **kwargs):
        self.seen.append(str(prompt))
        return AIMessage("ok")

    def with_structured_output(self, schema):
        recorder = self

        class Structured:
            def invoke(self, prompt):
                recorder.seen.append(str(prompt))
                return schema.model_construct(intent="search", search_query="", clarification="", endpoint="", values=[])
        return Structured()


A.llm = model = Recorder()
spec = A.parse_openapi(str(ROOT / "tests/fixtures/box-openapi3.json"))
ep = lambda name: M.resolve_endpoint(spec, name)
SAVED = 'saved"cred/1+x'
LOGIN = "someone:hunter2pass"
FORMS = [SAVED, "saved%22cred%2F1%2Bx", json.dumps(SAVED)[1:-1], LOGIN, "hunter2pass",
         base64.b64encode(LOGIN.encode()).decode(), base64.b64encode(SAVED.encode()).decode()]


def leaked(*secrets):
    text = "\n".join(model.seen)
    return [s for s in secrets if s in text]


print("=== 1. the last check, whatever a prompt contains ===")
R.protect([SAVED, LOGIN])
A.ask_model("Free text " + " | ".join(FORMS))
A.ask_structured(UI.ChatIntent, "Structured " + " | ".join(FORMS))
check(len(model.seen) == 2 and not leaked(*FORMS),
      "a saved credential is removed as typed, in a URL, in JSON, in Base64, and as a password alone")
check("Free text" in model.seen[0], "the rest of the prompt is untouched")
A.SECRETS["api.box.com"] = SAVED
messages = A._agent_messages({"messages": [HumanMessage(f"use {SAVED} please")]})
A.SECRETS.clear()
check(SAVED not in str([m.content for m in messages]), "the terminal's agent has the same check")
source = (ROOT / "agent.py").read_text(encoding="utf-8")
calls = re.findall(r"(?:llm|extractor|\(schema\))\.invoke\((\w+)", source)
others = [name for name in ("ui_service.py", "session_memory.py", "streamlit_app.py", "scraper.py")
          if re.search(r"\.invoke\(|\.stream\(", (ROOT / name).read_text(encoding="utf-8"))]
check(len(calls) >= 4 and set(calls) == {"scrub"} and not others, "no model call in the code skips the check")

print("=== 2. secrets typed into a request form, which the app was never told about ===")
R.protect([])
TYPED = ["alpha beta gamma", "beta gamma", "p w,d2", "d2x", "query-secret", "header-secret", "nested-one"]
call = UI.PreparedCall(
    ep("POST /oauth2/token"), "https://x.test/t?client_secret=query-secret&limit=5&api_key={{TOKEN}}",
    {"Authorization": "Bearer {{TOKEN}}", "X-Client-Secret": "header-secret"},
    {"client_secret": "alpha beta gamma", "password": "p w,d2x", "credentials": {"a": ["nested-one"]},
     "grant_type": "refresh_token", "client_id": "visible-id"}, "x.test", True)
for label, ask in {
    "a failed call's review": lambda: UI.analyze_api_result(spec, call, "Status: 400\nBody: {}"),
    "Ask AI about this result": lambda: UI.ask_about_result(spec, call, "Status: 200\nBody: {}", "why?"),
    "a follow-up about a failed call": lambda: UI.answer_question(
        spec, "why did it fail?", last_endpoint=call.endpoint, last_api_exchange={
            "endpoint": "POST /oauth2/token", "status_code": 400, "available_to_chat": True,
            "masked_request_preview": call.model_view(), "response": "Status: 400"}),
}.items():
    model.seen.clear()
    ask()
    check(model.seen and "visible-id" in model.seen[0] and "limit=5" in model.seen[0] and not leaked(*TYPED),
          f"{label}: secrets are hidden and ordinary values are not")
check("alpha beta gamma" in call.preview(), "the page itself still shows what the user typed")

print("=== 3. secrets in a response, and typed into Chat ===")
model.seen.clear()
UI.ask_about_result(spec, call, "Status: 200\nBody: " + json.dumps(
    {"access_token": "resp-token-1", "tokens": 3, "client_secret": ["resp secret 2"], "name": "kept"}), "what is this?")
check("kept" in model.seen[0] and not leaked("resp-token-1", "resp secret 2"), "a returned token is hidden")
model.seen.clear()
memory = M.new_conversation()
M.remember_message(memory, "user", "my password is hunter2pass and my token is abc123def456")
UI.answer_question(spec, "describe POST /folders, api key: zzz999yyy888", memory=memory)
check(model.seen and not leaked("hunter2pass", "abc123def456", "zzz999yyy888"),
      "recognisable secrets in Chat are hidden from the question and the history")

print("=== 4. the whole browser journey ===")
# Loading an API prepares search in the background. Keep this suite away from a real Ollama.
def _no_search(*_args):
    raise ConnectionError("no search model in tests")


A.embedder = type("NoSearch", (), {"embed_documents": _no_search, "embed_query": _no_search})()

at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
pick = lambda group, label: next(e for e in group if e.label == label)
pick(at.text_input, "Docs URL or local spec path").input(str(ROOT / "tests/fixtures/box-openapi3.json"))
pick(at.button, "Onboard API").click()
at.run()
pick(at.text_input, "OAuth 2.0 access token").input(SAVED).run()
A.llm = model
model.seen.clear()
UI.execute_call = lambda prepared, credential="": json.dumps("x") and (
    f'Status: 400\nBody: {{"message": "bad", "echo": {json.dumps(SAVED)}}}')
at.chat_input[0].set_value("call POST /folders").run()
at.text_area[0].input(json.dumps({"name": SAVED, "parent": {"id": "0"}}))
next(b for b in at.button if b.label == "Prepare request").click()
at.run()
next(c for c in at.checkbox if c.label.startswith("I understand")).check()
at.run()
next(b for b in at.button if b.label == "Send real request").click()
at.run()
check(not at.exception and any("Failed masked request" in p for p in model.seen),
      "the failed call was reviewed by the model")
check(not leaked(*FORMS[:3]), "the token never reached it, though it was pasted in the form and echoed by the API")
stored = json.dumps([at.session_state["traces"], at.session_state["logs"], at.session_state["conversation"]], default=str)
check(SAVED not in stored and json.dumps(SAVED)[1:-1] not in stored, "nor the traces, the log or the chat history")

print("\n" + (f"{failures} FAILURE(S)" if failures else "ALL PASS"))
raise SystemExit(1 if failures else 0)
