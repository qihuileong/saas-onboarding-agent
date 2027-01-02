"""Browser journeys for conversation memory, values from Chat, remembered IDs, other hosts, uploads
and results sent to the model. Network-free: model answers and HTTP results are scripted."""
from pathlib import Path
import json
import os
import sys

os.environ["LLM_SKIP_PROBE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from streamlit.testing.v1 import AppTest

import agent as A
import provider
import ui_service as UI

# Loading an API prepares search in the background. Keep this suite away from a real Ollama.
def _no_search(*_args):
    raise ConnectionError("no search model in tests")


A.embedder = type("NoSearch", (), {"embed_documents": _no_search, "embed_query": _no_search})()

FIXTURES = Path(__file__).resolve().parent / "fixtures"
failures = 0


def check(condition, label):
    global failures
    failures += not condition
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def labelled(elements, label):
    return next(e for e in elements if e.label == label)


def labels(elements):
    return [e.label for e in elements]


def onboard(at, name):
    labelled(at.text_input, "Docs URL or local spec path").input(str(FIXTURES / name))
    labelled(at.button, "Onboard API").click()
    at.run()


def app(name="box-openapi3.json"):
    at = AppTest.from_file("streamlit_app.py", default_timeout=60).run()
    onboard(at, name)
    return at


def click(at, label):
    labelled(at.button, label).click()
    at.run()


def say(at, text):
    at.chat_input[0].set_value(text)
    at.run()


def send(at, result):
    UI.execute_call = lambda prepared, credential="": used.append(credential) or result
    click(at, "Prepare request")
    labelled(at.checkbox, "I understand this sends a real request to the API.").check()
    at.run()
    click(at, "Send real request")


def shown(at):
    return " ".join(str(e.value) for group in (at.markdown, at.info, at.warning, at.caption, at.success,
                                               at.error) for e in group)


used, prompts, script = [], [], {}


def fake_structured(schema, prompt):
    prompts.append(prompt)
    if schema.__name__ not in script:
        raise RuntimeError("no scripted answer")
    return schema(**script[schema.__name__])


A.ask_structured = fake_structured
A.grounded_answer_text = lambda prompt, spec: prompts.append(prompt) or ("Scripted answer.", "")

print("=== 1. values from Chat ===")
at = app()
script["CallValues"] = {"values": [{"field": "body.name", "value": "new test folder"},
                                   {"field": "body.parent.id", "value": "0"}]}
say(at, "POST /folders — Create folder\ncreate a folder named new test folder")
check(not at.exception, "the form renders")
body_box = labelled(at.text_area, "Request body (JSON)")
check(json.loads(body_box.value) == {"name": "new test folder", "parent": {"id": ""}},
      "the user's value is filled in and the rest is blank")
check("Filled in from what you wrote: `name` = new test folder" in shown(at)
      and "**To fill in**\n\n- `parent.id`: The ID of parent folder." in shown(at), "the form says which is which")
click(at, "Prepare request")
check("Fill in `parent.id`. The spec says: The ID of parent folder." in shown(at) and "Send real request" not in labels(at.button),
      "a blank required field stops preparation")

print("\n=== 2. remembered IDs ===")
labelled(at.text_input, "OAuth 2.0 access token").input("main-host-secret")
at.run()
body_box = labelled(at.text_area, "Request body (JSON)")
body_box.input('{"name": "new test folder", "parent": {"id": "0"}}')
at.run()
send(at, 'Status: 201\nBody: {"id": "901", "type": "folder", "name": "new test folder", "secret_note": "x"}')
check(not at.exception and "Remembered from this session (1)" in labels(at.expander),
      "a successful call is listed in the sidebar")
check("secret_note" not in json.dumps(at.session_state["remembered_calls"])
      and "901" not in json.dumps(at.session_state["conversation"]),
      "only the ID, type and name are kept, and none of it enters the conversation")
labelled(at.selectbox, "Endpoint").select("GET /folders/{folder_id}/items")
at.run()
picker = labelled(at.selectbox, "Remembered for folder_id")
check(labelled(at.text_input, "folder_id · path · required").value == "",
      "a remembered ID is offered, never filled in by itself")
picker.select_index(0)
at.run()
check(labelled(at.text_input, "folder_id · path · required").value == "901" and not at.exception,
      "choosing it fills the field where the user can see it")

print("\n=== 3. asking AI about one result ===")
send_buttons = [b for b in at.button if b.label == "Ask AI about this result"]
check(len(send_buttons) == 1 and "may contain account data" in shown(at),
      "the choice explains what is sent, and to whom")
prompts.clear()
send_buttons[0].click()
at.run()
check(not at.exception and len(prompts) == 1 and "new test folder" in prompts[0]
      and "main-host-secret" not in prompts[0], "the result is sent only on click, without credentials")
check(at.session_state["messages"][-1]["content"] == "Scripted answer.", "the answer goes to Chat")

print("\n=== 4. deleted items, web pages, a new API ===")
manual = app()
manual.session_state["remembered_calls"] = [{"call": "x", "items": [
    {"id": "77", "type": "folder", "name": "Old", "call": "GET /folders/{folder_id}"}]}]
labelled(manual.text_input, "OAuth 2.0 access token").input("main-host-secret")
labelled(manual.selectbox, "Endpoint").select("GET /folders/{folder_id}")
manual.run()
labelled(manual.text_input, "folder_id · path · required").input("77")
send(manual, 'Status: 404\nBody: {"message": "Not Found"}')
check("It may have been deleted: folder Old" in shown(manual), "a 404 says the item may be gone")
click(manual, "Remove from the remembered list")
check("Remembered from this session (0)" in labels(manual.expander), "and offers to remove it")
send(manual, "Status: 200\nBody: <!DOCTYPE html><html><body>Log in</body></html>")
check("returned a web page, not API data" in shown(manual)
      and "Ask AI about this result" not in labels(manual.button), "a web page gets a short message")
manual.session_state["conversation"]["turns"].append({"role": "user", "content": "old"})
onboard(manual, "auth_variants.yaml")
check(manual.session_state["conversation"]["turns"] == []
      and manual.session_state["remembered_calls"] == [], "loading another API clears both memories")

print("\n=== 5. credentials per host, and uploads ===")
up = app()
labelled(up.text_input, "OAuth 2.0 access token").input("main-host-secret")
labelled(up.selectbox, "Endpoint").select("GET /files/upload_sessions/{upload_session_id}")
up.run()
labelled(up.text_input, "upload_session_id · path · required").input("s1")
click(up, "Prepare request")
check(labelled(up.button, "Send real request").disabled and "not `api.box.com`" in shown(up),
      "the main credential isn't used for another host by itself")
click(up, "Use my api.box.com credential for upload.box.com")
labelled(up.checkbox, "I understand this sends a real request to the API.").check()
up.run()
check(not labelled(up.button, "Send real request").disabled
      and "will be sent to `upload.box.com`" in shown(up), "approving it is explicit and shown")
UI.execute_call = lambda prepared, credential="": used.append(credential) or "Status: 200\nBody: {}"
click(up, "Send real request")
check(used[-1] == "main-host-secret", "the approved credential is used")
labelled(up.selectbox, "API host").select("upload.box.com")
up.run()
labelled(up.text_input, "OAuth 2.0 access token").input("upload-secret")
up.run()
labelled(up.selectbox, "API host").select("api.box.com")
up.run()
check(labelled(up.text_input, "OAuth 2.0 access token").value == "main-host-secret"
      and up.session_state["credential::upload.box.com::OAuth2Security"] == "upload-secret",
      "each host keeps its own credential")
labelled(up.selectbox, "Endpoint").select("POST /files/content")
up.run()
check(not up.exception and "multipart/form-data" in shown(up)
      and any("file" in e.label for e in up.get("file_uploader")), "an upload shows a file picker")
check("Optional settings (2)" in labels(up.expander), "optional inputs are folded away")

print("\n=== 6. credentials typed into Chat; model change ===")
chat = app("calendly.yaml")
script.clear()
say(chat, "describe GET /users/me, my password is hunter2")
check("hunter2" not in json.dumps([chat.session_state["messages"], chat.session_state["traces"],
                                   chat.session_state["conversation"], prompts], default=str),
      "the credential is removed from Chat, traces, history and prompts")
before = dict(provider.PROVIDER_STATUS)
real = UI._answer_turn
state = {"first": True}


def switching(*args, **kwargs):
    if state.pop("first", None):
        provider.PROVIDER_STATUS.update(active="ollama", fell_back=True, reason="DeepSeek stopped.")
        raise provider.BackendSwitched("DeepSeek stopped.")
    return real(*args, **kwargs)


provider.PROVIDER_STATUS.update(active="deepseek", fell_back=False)
UI._answer_turn = switching
say(chat, "list 2 endpoints")
UI._answer_turn = real
check("The AI model changed" in chat.session_state["messages"][-1]["content"]
      and "Endpoints 1-2" in chat.session_state["messages"][-1]["content"],
      "the turn is answered and the change announced")
check("Model fallback in effect" in shown(chat) and "runs locally" in shown(chat)
      and "sent to DeepSeek" not in shown(chat), "the sidebar is corrected in the same run")
provider.PROVIDER_STATUS.update(before)

print("=== create a folder, then upload into it ===")
at = app()
at.session_state["credential::api.box.com::OAuth2Security"] = "tok"
script.clear()
script["CallValues"] = {"values": [{"field": "body.name", "value": "dec testing"},
                                   {"field": "body.parent.id", "value": "0"}]}
say(at, "POST /folders\ncreate a folder named dec testing in parent 0")
send(at, 'Status: 201\nBody: {"type": "folder", "id": "3344", "name": "dec testing", '
         '"parent": {"type": "folder", "id": "0", "name": "All Files"}}')
script["CallValues"] = {"values": [{"field": "body.attributes.name", "value": "dec testing"},
                                   {"field": "body.attributes.parent.id", "value": "0"}]}
say(at, "POST /files/content\nupload a file to this folder")
form = json.loads(at.text_area[-1].value)
check(not at.exception and form["attributes"] == {"name": "", "parent": {"id": "3344"}},
      "the new folder is the parent, and nothing from the finished request is reused")
check("`attributes.parent.id` = `3344` (folder “dec testing”)" in shown(at), "the form says where the ID came from")
check("Please check this ID" in shown(at), "the form asks the user to check it")
at.text_area[-1].input('{"attributes": {"name": "a.txt", "parent": {"id": "3344"}}}')
at.file_uploader[-1].upload("a.txt", b"hi", "text/plain")
[b for b in at.button if b.label == "Prepare request"][-2].click()     # the last is the API Call tab's
at.run()
check(not at.exception and "Check before sending:** `attributes.parent.id` is `3344`" in shown(at),
      "and so does the preview, just before sending")
at.text_area[-1].input('{"attributes": {"name": "a.txt", "parent": {"id": "55"}}}')
[b for b in at.button if b.label == "Prepare request"][-2].click()
at.run()
check(not at.exception and any('"id": "55"' in e.value for e in at.code) and "Check before sending" not in shown(at), "but not once the user has changed the ID")
check(not any("3344" in p for p in prompts), "the ID never reaches the model")
prompts.clear()
say(at, "which endpoint shares it")
check(any('POST /folders returned 1 folder: "dec testing"' in p for p in prompts) and not any("3344" in p for p in prompts),
      "the model is told what the call returned, without the ID")

print("\n=== layout: one line for what is done, open for what needs the user ===")
def fold(at, start):
    return next(e for e in at.expander if e.label.startswith(start))


at = AppTest.from_file("streamlit_app.py", default_timeout=60).run()
check("See what went wrong" not in labels(at.expander) and "How it works" in shown(at), "the first page has nothing to debug")
onboard(at, "missing.yaml")
check("See what went wrong" in labels(at.expander) and not at.exception, "a failed load offers its details")
at = app("auth_variants.yaml")
check(fold(at, "**Credentials** · none saved").proto.expanded
      and not any(e.proto.expanded for e in at.expander if "endpoints" in e.label),
      "a loaded API folds away, missing credentials stay open")
check([h.value for h in at.header] == ["SaaS API Onboarding Agent"] and "Loaded: **api.example.test**" in shown(at),
      "the page says what it is and which API is loaded")
methods = labelled(at.selectbox, "Authentication method")
check(sum(s.label == "Authentication method" for s in at.selectbox) == 1, "the login method is chosen in one place")
check(labels(at.button).count("Onboard API") == 1, "the link box is drawn once")
secret_box = next(t for t in at.text_input if str(t.key).startswith("credential::"))
saved_scheme = str(secret_box.key).rsplit("::", 1)[-1]
secret_box.input("layout-secret")
at.run()
check(not fold(at, "**Credentials** · ✅ 1 saved").proto.expanded and not at.exception, "a saved credential folds away")
other = next(o for o in methods.options if f"`{saved_scheme}`" not in o)
labelled(at.selectbox, "Authentication method").select(other)
at.run()
check(at.session_state["chosen_scheme"] != saved_scheme and "**Credentials** · ✅ 1 saved" in labels(at.expander)
      and any("layout-secret" == at.session_state[k] for k in at.session_state.filtered_state if str(k).startswith("credential::")),
      "switching method inside keeps the section as it is, and the saved credential")

at = app("calendly.yaml")
labelled(at.text_input, "Personal access token (PAT)").input("layout-secret")
at.run()
labelled(at.selectbox, "Endpoint").select("GET /users/me")
at.run()
check("Request · edit or send again" not in labels(at.expander), "a new request is open")
send(at, 'Status: 200\nBody: {"resource": {"name": "A"}}')
check(not at.exception and not fold(at, "Request · edit or send again").proto.expanded
      and "HTTP 200" in shown(at), "after a success the form folds away and the response shows")
click(at, "Prepare request")
at.run()
check("Request · edit or send again" not in labels(at.expander) and "HTTP 200" not in shown(at),
      "preparing again opens it and clears the old response")
send(at, 'Status: 422\nBody: {"message": "no"}')
check("Request · edit or send again" not in labels(at.expander) and "HTTP 422" in shown(at),
      "a failed request stays open to correct")

print("\n" + (f"{failures} FAILURE(S)" if failures else "ALL PASS"))
raise SystemExit(1 if failures else 0)
