"""How requests leave the app: `#` paths, list styles, forms and uploads, other hosts, web-page
responses, and the terminal's confirmation. Network-free."""
from pathlib import Path
import builtins
import json
import os
import sys
import tempfile

os.environ["LLM_PROVIDER"] = "ollama"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

import agent as A
import provider
import session_memory as M
import ui_service as UI

ROOT = Path(__file__).resolve().parent / "fixtures"
failures = 0


def check(condition, label):
    global failures
    failures += not condition
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def rejected(label, expected, *args, **kwargs):
    try:
        UI.prepare_call(*args, **kwargs)
        check(False, label)
    except ValueError as exc:
        check(expected in str(exc), label)


sent = []
answer = {"status": 200, "text": '{"ok": true}'}


def fake_request(method, url, **kwargs):
    # Encode it the way `requests` would, so the assertions see the real bytes.
    kwargs.pop("timeout")
    sent.append(requests.Request(method, url, **kwargs).prepare())
    return type("R", (), {"status_code": answer["status"], "text": answer["text"]})()


A.requests.request = fake_request
spec = A.parse_openapi(str(ROOT / "box-openapi3.json"))
ep = lambda name: M.resolve_endpoint(spec, name)

print("=== 1. '#' in a path (#13) ===")
shared = ep("GET /shared_items#folders")
check(shared is not None and shared.path == "/shared_items#folders", "the whole path is read")
check(UI.verify_candidate_mentions("Use `GET /shared_items#folders`.", [shared], spec) == ""
      and A.verify_endpoint_mentions("Use `GET /shared_items#folders`.", spec) == "",
      "no warning when that endpoint was retrieved")
check("does not exist" in A.verify_endpoint_mentions("Use GET /shared_items#invented.", spec),
      "an invented # endpoint is still caught")
check(A._named_endpoint(spec, "call GET /shared_items#folders") == shared, "naming it selects it")
check(A.verify_endpoint_mentions("GET /folders/12345678#get_shared_link", spec) == "",
      "a filled-in ID before the # still matches")
link = UI.prepare_call(ep("GET /folders/{folder_id}#get_shared_link"), spec.base_url,
                       path_values={"folder_id": "5"}, query_values={"fields": ["shared_link"]})
check(link.url == "https://api.box.com/2.0/folders/5?fields=shared_link",
      "the # part is left out of the URL and the query survives")

print("\n=== 2. uploads and forms (#14) ===")
upload = ep("POST /files/content")
part = A.FilePart("a.png", b"PRIVATE-BYTES", "image/png")
attributes = {"attributes": {"name": "a.png", "parent": {"id": "0"}}}
call = UI.prepare_call(upload, spec.base_url, body=attributes, files={"file": [part]})
check("'a.png', 13 bytes" in call.preview() and "PRIVATE" not in call.preview() + repr(call),
      "the preview shows the file's name and size, never its contents")
UI.execute_call(call, "tok")
raw = sent[-1].body
check(sent[-1].url.startswith("https://upload.box.com/api/2.0/files/content")
      and sent[-1].headers["Content-Type"].startswith("multipart/form-data; boundary="),
      "an upload goes to its own host as multipart")
check(0 < raw.index(b'name="attributes"') < raw.index(b"PRIVATE-BYTES")
      and b'"parent": {"id": "0"}' in raw, "attributes are JSON and come before the file, as Box needs")
rejected("a file belongs in the picker", "file picker", upload, spec.base_url, body={"file": "x"})
token = ep("POST /oauth2/token")
form = UI.prepare_call(token, spec.base_url, body={"grant_type": "refresh_token", "client_id": "a b"},
                       include_auth=False)
UI.execute_call(form)
check(sent[-1].body == "grant_type=refresh_token&client_id=a+b"
      and sent[-1].headers["Content-Type"] == A.FORM_TYPE, "form fields are form-encoded")
check(A._form_pairs({"metadata": {"k": "v"}, "expand": ["a", "b"], "on": True, "t": [1, 2]},
                    {"metadata": {"style": "deepObject"}, "expand": {"style": "deepObject"}})
      == [("metadata[k]", "v"), ("expand[0]", "a"), ("expand[1]", "b"), ("on", "true"),
          ("t", "1"), ("t", "2")], "Stripe's nested form style is applied")
patch = ep("PUT /folders/{folder_id}/metadata/{scope}/{template_key}")
UI.execute_call(UI.prepare_call(
    patch, spec.base_url, path_values={"folder_id": "1", "scope": "global", "template_key": "p"},
    body=[{"op": "remove", "path": "/x"}]), "tok")
check(sent[-1].headers["Content-Type"] == "application/json-patch+json"
      and json.loads(sent[-1].body)[0]["op"] == "remove", "JSON variants keep their documented type")
chunk = ep("PUT /files/upload_sessions/{upload_session_id}")
params = {p["name"]: "x" for p in A.endpoint_params(chunk.method, chunk.path) if p["in"] == "header"}
UI.execute_call(UI.prepare_call(chunk, spec.base_url, path_values={"upload_session_id": "s"},
                                header_values=params, files={"file": [part]}), "tok")
check(sent[-1].body == b"PRIVATE-BYTES", "a binary body is sent as it is")

print("\n=== 3. notes and web pages (#9, #7) ===")
provider.PROVIDER_STATUS["active"] = "deepseek"
A._apply_context_profile()
several = A.endpoint_listing([upload, shared], include_notes=True, include_response_tree=False)
check("metadata_after_file_contents" in several and "Shortened here" not in several,
      "DeepSeek sees Box's upload notes in full")
provider.PROVIDER_STATUS["active"] = "ollama"
A._apply_context_profile()
several = A.endpoint_listing([upload, shared], include_notes=True, include_response_tree=False)
check("Shortened here. Ask about this endpoint by name for full details." in several,
      "a shortened note says so in plain words")
page = UI.parse_http_result("Status: 200\nBody: \n<!DOCTYPE html><html><body>Log in</body></html>")
check(page["is_html"] and "<html>" in page["body_text"], "a web page is recognised and its source kept")
check(not UI.parse_http_result('Status: 200\nBody: {"a": "<html>"}')["is_html"]
      and not UI.parse_http_result("Status: 200\nBody: plain")["is_html"], "other responses are not")

print("\n=== 4. asking about one result (#15) ===")
seen = []
real_grounded = A.grounded_answer_text
A.grounded_answer_text = lambda prompt, s: seen.append(prompt) or ("There is one.", "")
reply = UI.ask_about_result(spec, link, "Status: 200\nBody: " + json.dumps(
    {"access_token": "abc", "rows": ["r" * 100] * 200}), "how many rows?")
check('"abc"' not in seen[0] and "how many rows?" in seen[0], "credentials are removed from the result")
check("(Shortened here: the first 8,000 of" in seen[0], "a long result is shortened with a notice")
named_badly = UI.PreparedCall(ep("POST /files/content"), "https://x.test", {}, {"attributes": {"name": "api doc"}}, "x.test",
                         True, files={"file": [A.FilePart("spec.json", b"x")]})
stored = "Status: 201\nBody: " + json.dumps({"entries": [{"type": "file", "id": "1", "name": "api doc"}]})
UI.ask_about_result(spec, named_badly, stored, "I cannot open the file")
check(UI.LIKELY_CAUSE in seen[-1] and "spec.json" in seen[-1] and "Request that was sent" in seen[-1],
      "the model sees the request as well as the response, and may add a labelled guess")
A.grounded_answer_text = real_grounded

print("\n=== 5. list styles (#6) ===")
style = lambda **extra: A._params_list([{"name": "q", "in": "query", **extra}])
array = {"schema": {"type": "array", "items": {"type": "string"}}}
for extra, expected in (
    (array, "q=a&q=b"), ({**array, "explode": False}, "q=a%2Cb"),
    ({**array, "style": "spaceDelimited"}, "q=a%20b"), ({**array, "style": "pipeDelimited"}, "q=a%7Cb"),
    ({**array, "style": "pipeDelimited", "explode": True}, "q=a&q=b"),
    ({"type": "array"}, "q=a%2Cb"), ({"type": "array", "collectionFormat": "multi"}, "q=a&q=b"),
    ({"type": "array", "collectionFormat": "pipes"}, "q=a%7Cb"),
):
    label = {k: v for k, v in extra.items() if k != "schema"} or "default"
    check(A.encode_query(style(**extra), {"q": ["a", "b"]}) == expected, f"{label} -> {expected}")

print("\n=== 6. terminal calls (#4, #5, #6) ===")
asked = []


def typing(*lines):
    answers = iter(lines)
    asked.clear()

    def reader(prompt=""):
        asked.append(prompt)
        return next(answers)
    builtins.input = A.getpass.getpass = reader


real_input, real_getpass = builtins.input, A.getpass.getpass
with tempfile.TemporaryDirectory() as folder:
    file_path = Path(folder) / "note.txt"
    file_path.write_bytes(b"hello")
    A.SECRETS.clear()
    A.SECRETS["api.box.com"] = "main-token"
    sent.clear()
    typing("", str(file_path), '{"attributes": {"name": "n", "parent": {"id": "0"}}}', "n", "", "n")
    has_optional = [p for p in A.endpoint_params(upload.method, upload.path) if p["in"] == "query"]
    A.run_grounded_call(upload, spec.base_url)
    check(len(has_optional) == 1 and any("Send your api.box.com credential to upload.box.com" in p
                                         for p in asked), "another host needs explicit approval")
    check("upload.box.com" not in A.SECRETS and not sent, "declining shares nothing and sends nothing")
    typing("", str(file_path), '{"attributes": {"name": "n", "parent": {"id": "0"}}}', "y", "y")
    A.run_grounded_call(upload, spec.base_url)
    check(sent[-1].headers["Authorization"] == "Bearer main-token" and b"hello" in sent[-1].body,
          "approving it sends the upload")
A.SECRETS.clear()
variants = A.parse_openapi(str(ROOT / "auth_variants.yaml"))
query_key = M.resolve_endpoint(variants, "GET /query-key")
typing("red,blue", "1,2", "", "key", "y")
A.run_grounded_call(query_key, variants.base_url)
check("tags=red%2Cblue&ids=1&ids=2&api_key=key" in sent[-1].url, "typed lists use the documented style")


class ToolModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def tool_agent(*messages):
    A.agent = A.create_react_agent(ToolModel(messages=iter(messages)), tools=[A.make_api_call],
                                   checkpointer=MemorySaver(), prompt=A._agent_messages)


two_calls = AIMessage("", tool_calls=[
    {"name": "make_api_call", "args": {"url": f"https://api.example.test/{name}"}, "id": name}
    for name in ("public", "inherited")])
A.DOC_CORPUS[:] = ["/public /inherited"]
answer["text"] = '{"private": "customer-data"}'
sent.clear()
config = {"configurable": {"thread_id": "t"}}
tool_agent(two_calls, AIMessage("done"))
state, pending = A.run_turn({"messages": [("user", "test it")]}, config)
check(len(pending) == 2 and not sent, "the tool agent pauses before sending anything")
typing("y", "")
state, pending = A.run_turn(Command(resume=A.answer_interrupts(pending)), config)
check(len(sent) == 1 and sent[0].url.endswith("/public"), "only the confirmed request is sent")
context = " ".join(str(m.content) for m in state["messages"])
check("customer-data" not in context and "The call succeeded" in context,
      "a successful response stays out of the model's context")
check(A._result_for_model("Status: 400\nBody: {\"token\": \"abc\", \"message\": \"bad\"}").count("abc") == 0,
      "a failure is returned redacted")
builtins.input, A.getpass.getpass = real_input, real_getpass


class Down(Exception):
    status_code = 503


class FlakyModel(ToolModel):
    def _generate(self, *args, **kwargs):
        reply = next(self.messages)
        if isinstance(reply, Exception):
            raise reply
        self.messages = iter([reply, *self.messages])
        return super()._generate(*args, **kwargs)


def bind():
    A._apply_context_profile()
    A.agent = A.create_react_agent(ToolModel(messages=iter([AIMessage("local")])), tools=[],
                                   checkpointer=saver, prompt=A._agent_messages)


saver = MemorySaver()
provider.PROVIDER_STATUS.update(active="deepseek", fell_back=False)
A.time.sleep = lambda s: None
real_bind, A._bind_llm = A._bind_llm, bind
A.agent = A.create_react_agent(FlakyModel.model_construct(messages=iter([Down("1"), Down("2")])),
                               tools=[], checkpointer=saver, prompt=A._agent_messages)
state, pending = A.run_turn({"messages": [("user", "hello")]}, {"configurable": {"thread_id": "f"}})
check([m.content for m in state["messages"]] == ["hello", "local"]
      and provider.PROVIDER_STATUS["fell_back"], "the terminal agent also falls back, without repeating the turn")

print("\n" + (f"{failures} FAILURE(S)" if failures else "ALL PASS"))
raise SystemExit(1 if failures else 0)
