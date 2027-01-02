"""Conventions that Box and Calendly don't use but other public APIs do: OpenAPI 3.1 nullables,
several credentials at once, HTTP Basic, specs with no documented login, company addresses, filter
objects, other ID styles. Also the local model's time limits. Network-free (one localhost server)."""
from pathlib import Path
import base64
import builtins
import http.server
import json
import os
import sys
import tempfile
import threading
import time

os.environ["LLM_PROVIDER"] = "ollama"
os.environ["LLM_SKIP_PROBE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

import agent as A
import provider
import redaction as R
import session_memory as M
import ui_service as UI

failures = 0
folder = tempfile.TemporaryDirectory()


def check(condition, label):
    global failures
    failures += not condition
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def error(call):
    try:
        call()
    except Exception as exc:
        return str(exc)
    return ""


OK = {"200": {"description": "ok"}}


def write(name, paths, version="3.0.3", server="https://api.example.com", schemes=None, **extra):
    document = {"openapi": version, "info": {"title": name, "version": "1"}, "paths": paths, **extra}
    if server is not None:
        document["servers"] = [server if isinstance(server, dict) else {"url": server}]
    if schemes:
        document["components"] = {**document.get("components", {}), "securitySchemes": schemes}
    path = Path(folder.name) / f"{name}.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return str(path)


def load(*args, **kwargs):
    spec = A.parse_openapi(write(*args, **kwargs))
    return spec, lambda name: M.resolve_endpoint(spec, name)


def query(name, schema, **extra):
    return {"name": name, "in": "query", "schema": schema, **extra}


sent = []


def fake_request(method, url, **kwargs):
    kwargs.pop("timeout")
    sent.append(requests.Request(method, url, **kwargs).prepare())
    return type("R", (), {"status_code": 200, "text": "{}"})()


A.requests.request = fake_request

print("=== 1. OpenAPI 3.1 (FastAPI and most newer specs) ===")
spec, ep = load("modern", {"/items": {
    "get": {"parameters": [query("q", {"anyOf": [{"type": "string"}, {"type": "null"}]}),
                           query("tags", {"type": ["array", "null"], "items": {"type": "string"}})],
            "responses": OK},
    "post": {"requestBody": {"content": {"application/json": {"schema": {
        "type": ["object", "null"], "required": ["count", "type"], "properties": {
            "count": {"type": ["integer", "null"]}, "type": {"type": "string", "examples": ["box"]},
            "note": {"anyOf": [{"type": "null"}, {"type": "string"}]}}}}}}, "responses": OK}}},
    version="3.1.0")
params = {p["name"]: p["type"] for p in A.endpoint_params("GET", "/items")}
check(params == {"q": "string", "tags": "array of string"}, "nullable parameters load with their real type")
fields = {f["name"]: f for f in UI.call_fields(ep("POST /items"))}
check([fields[n]["type"] for n in ("count", "type", "note")] == ["integer", "string", "string"],
      "nullable body fields keep their real type, including one named `type`")
check(fields["type"]["sample"] == "box", "3.1 `examples` are read")

print("=== 2. Composed schemas ===")
spec, ep = load("composed", {"/things": {"post": {"requestBody": {"content": {"application/json": {
    "schema": {"allOf": [{"$ref": "#/components/schemas/Base"}], "required": ["owner"],
               "properties": {"owner": {"type": "string"}}}}}}, "responses": OK}}},
    components={"schemas": {"Base": {"type": "object", "required": ["name"], "properties": {
        "name": {"type": "string"}, "parent": {"$ref": "#/components/schemas/Base"}}}}})
check({"name", "owner"} <= {f["name"] for f in UI.call_fields(ep("POST /things")) if f["required"]},
      "a schema's own fields and its shared fragment are both kept")
tree = A.request_tree("POST", "/things", 4000)
check("name (string, required)" in tree and "owner (string, required)" in tree, "both are marked required")

A._SPEC_ROOT = {"a b": {"allOf": [{"type": "integer"}]}}
check(A._deref({"$ref": "#/a%20b/allOf/0"}) == {"type": "integer"}, "links into a list, as bundlers write them, resolve")

print("=== 3. Credentials ===")
KEY = {"type": "apiKey", "in": "header"}
schemes = {"api": {**KEY, "name": "X-Api-Key"}, "app": {**KEY, "name": "X-App-Key"},
           "login": {"type": "http", "scheme": "basic"}, "q": {"type": "apiKey", "in": "query", "name": "key"},
           "raw": {**KEY, "name": "Authorization", "description": "Use the format Token token=abc"},
           "bearer": {"type": "http", "scheme": "bearer"}}
get = lambda *security, **extra: {"get": {"security": list(security), "responses": OK, **extra}}
spec, ep = load("logins", {
    "/both": get({"api": [], "app": []}), "/mixed": get({"q": [], "app": []}),
    "/either": get({"api": []}, {"login": []}), "/basic": get({"login": []}), "/raw": get({"raw": []}),
    "/loose": {"post": {"requestBody": {"content": {"application/json": {"example": {"a": 1}}}}, "responses": OK}},
    "/clash": get({"bearer": [], "raw": []}), "/optional": get({"api": []}, {}),
    "/listed": get({"bearer": []}, parameters=[
        {"name": "token", "in": "header", "required": True, "schema": {"type": "string"}}]),
}, schemes=schemes)
call = UI.prepare_call(ep("GET /both"), spec.base_url)
check(call.extra_auth == ["app"] and call.preview().count("<credential>") == 2,
      "two keys needed together are both placed, and both are hidden in the preview")
check("requires a credential" in error(lambda: UI.execute_call(call, "one")), "one key alone isn't sent")
UI.execute_call(call, "one", ["two"])
check((sent[-1].headers["X-Api-Key"], sent[-1].headers["X-App-Key"]) == ("one", "two") and not A.SECRETS,
      "each key goes in its own header, and neither is kept afterwards")
UI.execute_call(UI.prepare_call(ep("GET /mixed"), spec.base_url), "k&1", ["two"])
check("key=k%261" in sent[-1].url and sent[-1].headers["X-App-Key"] == "two", "header and query keys mix")
check("together with" in A.auth_instructions("GET", "/both") and "; or " in A.auth_instructions("GET", "/either"),
      "the explanation separates 'both' from 'either'")
check(A.auth_choices("GET", "/clash") == ["bearer", "raw"], "two schemes for the same header are alternatives")
check(A.ENDPOINT_SCHEMAS[("GET", "/optional")]["auth_optional"], "optional login is recognised")
basic = UI.prepare_call(ep("GET /basic"), spec.base_url)
UI.execute_call(basic, "user:pass")
encoded = base64.b64encode(b"user:pass").decode()
check(sent[-1].headers["Authorization"] == f"Basic {encoded}", "username:password is encoded")
UI.execute_call(basic, encoded)
check(sent[-1].headers["Authorization"] == f"Basic {encoded}", "an already encoded value is left alone")
check("Token token=abc" in A.credential_options(["raw"])[0]["help"], "the spec's own login advice is shown")
check(bool(UI.prepare_call(ep("GET /listed"), spec.base_url)), "a duplicate `token` parameter isn't demanded")

check(A.ENDPOINT_SCHEMAS[("POST", "/loose")]["request"] == {}, "a body documented without fields isn't called 'no body'")

print("=== 4. A spec with no login, and company addresses ===")
spec, ep = load("bare", {"/me": {"get": {"responses": OK}}, "/open": get()},
                server={"url": "https://{company}.example.com/api"})
check("address in the sidebar" in error(lambda: UI.prepare_call(ep("GET /me"), spec.base_url)),
      "a blank in the address stops the call and says what to do")
spec.base_url = "https://acme.example.com/api"
A.set_login_method(spec, "bearer")
UI.execute_call(UI.prepare_call(ep("GET /me"), spec.base_url), "tok")
check(sent[-1].url == "https://acme.example.com/api/me" and sent[-1].headers["Authorization"] == "Bearer tok",
      "the user's address and login method are used")
check("your choice, not in the spec" in A.auth_instructions("GET", "/me"), "it isn't presented as documented")
check(not A.endpoint_auth_schemes("GET", "/open"), "an endpoint marked public stays public")
A.set_login_method(spec, "")
check(not A.endpoint_auth_schemes("GET", "/me"), "choosing None removes it")
default = load("defaulted", {"/me": {"get": {"responses": OK}}}, server={
    "url": "https://{region}.example.com", "variables": {"region": {"default": "eu"}}})[0]
check(default.base_url == "https://eu.example.com", "a documented default fills the address")

print("=== 4b. Fields explained in the spec's words ===")
spec, ep = load("notes", {"/orders/{shop}": {"post": {
    "parameters": [{"name": "shop", "in": "path", "required": True, "description": "Your shop's short name",
                    "schema": {"type": "string"}, "example": "acme"}],
    "requestBody": {"required": True, "content": {"application/json": {"schema": {
        "type": "object", "required": ["buyer", "lines", "plain"], "properties": {
            "buyer": {"allOf": [{"$ref": "#/components/schemas/Buyer"}]}, "plain": {"type": "string"},
            "lines": {"type": "array", "description": "What was bought", "items": {
                "type": "object", "required": ["sku"], "properties": {
                    "sku": {"type": "string", "description": "Stock code"}}}},
            "made": {"type": "string", "readOnly": True}}}}}}, "responses": OK}}},
    components={"schemas": {"Buyer": {"type": "object", "required": ["id"], "properties": {
        "id": {"type": "string", "description": "The customer's ID", "example": "c1"}}}}})
order = ep("POST /orders/{shop}")
notes = {n["field"]: n for n in A.body_notes(A.ENDPOINT_SCHEMAS[("POST", "/orders/{shop}")]["request"])}
check(notes["buyer.id"]["note"] == "The customer's ID" and notes["lines[].sku"]["note"] == "Stock code"
      and "made" not in notes, "nested and list fields keep their notes; read-only ones are left out")
check(error(lambda: UI.prepare_call(order, spec.base_url)) ==
      "Fill in `shop`. The spec says: Your shop's short name. Example: `acme`.", "a blank path value is explained")
message = error(lambda: UI.prepare_call(order, spec.base_url, path_values={"shop": "a"}, body={
    "buyer": {"id": ""}, "lines": [{"sku": ""}], "plain": ""}))
check("Fill in `buyer.id`. The spec says: The customer's ID. Example: `c1`." in message
      and "Fill in `lines[0].sku`. The spec says: Stock code." in message
      and "Fill in `plain`, which this endpoint requires." in message, "so are blank body fields, and none is invented")

note = "Text. <Message warning> Mind `<id>` </Message> end<br/>"
check(A._plain(note) == "Text. Mind `<id>` end", "page markup is removed from notes, and placeholders stay")
part = lambda name: {"file": [A.FilePart(name, b"x")]}
warn = lambda body, name: UI.extension_warning(UI.PreparedCall(order, "https://x.test", {}, body, "x.test", False, files=part(name)))
check("Did you mean `api doc.json`?" in warn({"attributes": {"name": "api doc"}}, "openapi - box.json"),
      "an upload name without its extension is pointed out")
check(not warn({"name": "a.txt"}, "b.json") and not warn({"name": "a"}, "README") and not warn({"id": "a"}, "b.json"),
      "but not when there is one, the file has none, or no name is sent")

check(UI.sample_call(load("own", {"/a/{id}": {"get": {"responses": OK}}, "/things": {"get": {"responses": OK}}})[0])
      == "GET /things", "example commands come from the loaded API")

print("=== 5. Filter objects and paging ===")
spec, ep = load("filters", {"/charges": {"get": {"responses": OK, "parameters": [
    query("created", {"anyOf": [{"type": "object"}, {"type": "integer"}]}, style="deepObject", explode=True),
    query("expand", {"type": "array", "items": {"type": "string"}}, style="deepObject", explode=True),
    query("page_token", {"type": "string"}),
    {"name": "where", "in": "query", "content": {"application/json": {"schema": {"type": "object"}}}}]}}})
params = {p["name"]: p for p in A.endpoint_params("GET", "/charges")}
typed = {"created": '{"gte": 5}', "expand": "customer,invoice", "page_token": "p2", "where": '{"a": 1}'}
url = requests.utils.unquote(UI.prepare_call(ep("GET /charges"), spec.base_url, query_values={
    n: UI.parse_param_input(params[n], t) for n, t in typed.items()}).url)
check("created[gte]=5" in url and "expand[0]=customer&expand[1]=invoice" in url and 'where={"a": 1}' in url,
      "conditions, nested lists and JSON values are written the documented way")
check("not valid JSON" in error(lambda: UI.parse_param_input(params["created"], "{oops")), "bad JSON is explained")
check(not any(map(R.is_secret_name, ("page_token", "nextPageToken", "PageToken", "sync_token")))
      and all(map(R.is_secret_name, ("access_token", "refreshToken", "token", "client_secret"))),
      "a next-page marker isn't treated as a password, and real credentials still are")
check(R.redact_log_text("page_token=abc token=abc") == "page_token=abc token=<redacted>", "the same in text")

print("=== 6. IDs in other styles ===")
G = {"get": {"responses": OK}}
spec, ep = load("ids", {"/customers": G, "/customers/{customer}": G, "/Calls.json": G,
                        "/Calls/{CallSid}.json": G, "/boards": G, "/cards/{idBoard}": G,
                        "/payment_methods": G, "/payment_methods/{payment_method_id}": G,
                        "/tasks": G, "/tasks/{task_gid}": G, "/repos": G, "/repos/{repo}": G})


def offered(listed, body, target):
    calls = []
    M.remember_success(calls, ep(listed), "https://api.example.com/x", body)
    endpoint = ep(target)
    return [i["value"] for f in UI.call_fields(endpoint) for i in M.matching_items(calls, endpoint, f)]


check(offered("GET /customers", {"data": [{"id": "cus_1", "object": "customer"}]}, "GET /customers/{customer}")
      == ["cus_1"], "Stripe style: {customer}")
check(offered("GET /Calls.json", {"calls": [{"sid": "CA1"}]}, "GET /Calls/{CallSid}.json") == ["CA1"],
      "Twilio style: CallSid")
check(offered("GET /boards", [{"id": "b1"}], "GET /cards/{idBoard}") == ["b1"], "Trello style: idBoard")
check(offered("GET /tasks", {"data": [{"gid": "7"}]}, "GET /tasks/{task_gid}") == ["7"], "Asana style: task_gid")
check(offered("GET /payment_methods", {"data": [{"id": "pm_1", "type": "card"}]},
              "GET /payment_methods/{payment_method_id}") == ["pm_1"], "a `type` that is only a category")
check(offered("GET /repos", [{"id": 99, "name": "site"}], "GET /repos/{repo}") == [],
      "a numeric ID isn't offered where a name is expected")

print("=== 7. The terminal ===")
spec, ep = load("cli", {"/pages": {"get": {"security": [{"api": [], "app": []}], "responses": OK, "parameters": [
    {"name": "X-Version", "in": "header", "required": True, "schema": {"type": "string", "default": "2"}},
    {"name": "X-Trace", "in": "header", "schema": {"type": "string"}}]}}}, schemes=schemes,
    server="https://{company}.example.com")
asked, typed, secrets = [], iter(["https://acme.example.com", "", "y"]), iter(["one", "two"])
real_input, real_getpass = builtins.input, A.getpass.getpass
builtins.input = lambda prompt="": asked.append(prompt) or next(typed)
A.getpass.getpass = lambda prompt="": next(secrets)
try:
    A.run_grounded_call(ep("GET /pages"), spec.base_url)
finally:
    builtins.input, A.getpass.getpass = real_input, real_getpass
A.SECRETS.clear()
check(sent[-1].url == "https://acme.example.com/pages" and sent[-1].headers["X-Version"] == "2"
      and (sent[-1].headers["X-Api-Key"], sent[-1].headers["X-App-Key"]) == ("one", "two"),
      "address, required header and both keys are asked for and sent")
check(not any("X-Trace" in p for p in asked), "optional headers aren't asked for")

print("=== 8. The browser ===")


def labelled(elements, label):
    return next(e for e in elements if e.label == label)


# Loading an API prepares search in the background. Keep this suite away from a real Ollama.
def _no_search(*_args):
    raise ConnectionError("no search model in tests")


searcher = A.embedder
A.embedder = type("NoSearch", (), {"embed_documents": _no_search, "embed_query": _no_search})()

at = AppTest.from_file("streamlit_app.py", default_timeout=60).run()
labelled(at.text_input, "Docs URL or local spec path").input(
    write("page", {"/me": {"get": {"responses": OK}}}, server="https://{company}.example.com"))
labelled(at.button, "Onboard API").click()
at.run()
labelled(at.text_input, "API address").input("acme.example.com").run()
labelled(at.selectbox, "Login method").select("Bearer token").run()
labelled(at.text_input, "Bearer access token").input("tok-1").run()
labelled(at.button, "Prepare request").click()
at.run()
shown = " ".join(e.value for e in at.code)
check(not at.exception and "https://acme.example.com/me" in shown and "Bearer <credential>" in shown,
      "address and login method set in the sidebar reach the request")

A.embedder = searcher
print("=== 9. Time limits ===")


class Frozen(http.server.BaseHTTPRequestHandler):
    """Ollama that accepts a request and then either says nothing or never stops talking."""
    talk = False

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        try:
            self.send_response(200)
            self.end_headers()
            for _ in range(60):
                if self.talk:
                    self.wfile.write(json.dumps({"model": "m", "created_at": "2026-01-01T00:00:00Z", "done": False,
                                                 "message": {"role": "assistant", "content": "x"}}).encode() + b"\n")
                    self.wfile.flush()
                time.sleep(0.05)
        except OSError:
            pass

    def log_message(self, *args):
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Frozen)
threading.Thread(target=server.serve_forever, daemon=True).start()
from langchain_ollama import ChatOllama, OllamaEmbeddings

check(A.llm._client._client.timeout.read == 180 and A.embedder._client._client.timeout.read == 300,
      "3 minutes for an answer and 5 for document search are really in use")
where = f"http://127.0.0.1:{server.server_port}"
quick = {"client_kwargs": {"timeout": 0.5}, "base_url": where}
real_llm, real_embedder, real_limit = A.llm, A.embedder, provider.OLLAMA_ANSWER_SECONDS
provider.PROVIDER_STATUS["active"] = "ollama"
A.llm = ChatOllama(model="m", callbacks=[provider._AnswerDeadline()], **quick)
check("didn't finish within 3 minutes" in error(lambda: A.ask_model("hi")), "a silent model gives a clear message")
Frozen.talk, provider.OLLAMA_ANSWER_SECONDS = True, 0.6
started = time.monotonic()
message = error(lambda: A.ask_model("hi"))
check("didn't finish" in message and time.monotonic() - started < 2.5, "so does one that never stops talking")
Frozen.talk, provider.OLLAMA_ANSWER_SECONDS = False, real_limit
A.embedder = OllamaEmbeddings(model="m", **quick)
check("matched by keyword" in error(lambda: A.ensure_endpoint_index(spec)), "document search gives one too")
started = time.monotonic()
error(lambda: A.ensure_endpoint_index(spec))
check(time.monotonic() - started < 0.1, "the next question doesn't wait for it again")
A.ask_model = lambda prompt: "Use `GET /pages`."
reply = UI.answer_question(spec, "which endpoint lists pages?")
check("matched by keyword" in reply.text, "the answer itself says so")
A.llm, A.embedder = real_llm, real_embedder
server.shutdown()

print("=== 10. A terminal turn that never finishes ===")
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langgraph.checkpoint.memory import MemorySaver


class Looping(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


rounds = []


def look(page: str) -> str:
    """Look at a page."""
    rounds.append(page)
    return "nothing"


def forever():
    for n in range(1000):
        yield AIMessage("", tool_calls=[{"name": "look", "args": {"page": str(n)}, "id": str(n)}])


A.agent = A.create_react_agent(Looping(messages=forever()), tools=[look], checkpointer=MemorySaver())
import contextlib
import io
printed = io.StringIO()
with contextlib.redirect_stdout(printed):
    try:
        A.run_turn({"messages": [("user", "go")]}, {"configurable": {"thread_id": "loop"}})
    except RuntimeError as exc:
        print(exc)
check("limit of 25 steps" in printed.getvalue() and len(rounds) <= 13, "it stops at 25 steps and says why")

folder.cleanup()
print("\n" + (f"{failures} FAILURE(S)" if failures else "ALL PASS"))
raise SystemExit(1 if failures else 0)
