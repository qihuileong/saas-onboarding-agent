"""Conversation memory, intent, values read from Chat, remembered IDs, redaction and mid-session
fallback. Network-free: every model answer is scripted."""
from pathlib import Path
import os
import sys

os.environ["DEEPSEEK_API_KEY"] = "sk-test-not-used-offline"
os.environ.pop("LLM_PROVIDER", None)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent as A
import provider
import session_memory as M
import ui_service as UI
from redaction import redact_body_text, redact_chat_text, redact_log_text

BOX = Path(__file__).resolve().parent / "fixtures" / "box-openapi3.json"
failures = 0


def check(condition, label):
    global failures
    failures += not condition
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


spec = A.parse_openapi(str(BOX))
A.ensure_endpoint_index = lambda s: None


def ep(name):
    return M.resolve_endpoint(spec, name)


FOLDER_ITEMS, CREATE = ep("GET /folders/{folder_id}/items"), ep("POST /folders")
prompts, script = [], {}


def fake_structured(schema, prompt):
    prompts.append(prompt)
    answer = script.get(schema.__name__) or (script.get("CallValues") if schema.__name__ == "CallPlan" else None)
    if answer is None:
        raise RuntimeError("no scripted answer")
    return schema(**answer)


def fake_answer(prompt, current_spec):
    prompts.append(prompt)
    return script.get("answer", "ok"), ""


A.ask_structured, A.grounded_answer_text = fake_structured, fake_answer


def ask(text, memory=None, focus=None, **answers):
    prompts.clear()
    script.clear()
    script.update(answers)
    return UI.answer_question(spec, text, last_endpoint=focus,
                              memory=memory if memory is not None else M.new_conversation())


print("=== 1. intent (#12) ===")
for phrase in ("call it", "run it", "call this", "i want to make that api call", "yes, do it",
               "make that call"):
    reply = ask(phrase, focus=FOLDER_ITEMS)
    check(reply.route == "call" and reply.focus == FOLDER_ITEMS, f"'{phrase}' opens the endpoint in focus")

memory = M.new_conversation()
M.remember_turn(memory, spec, "how do I list items in a folder?",
                "Use `GET /folders/{folder_id}/items`.", FOLDER_ITEMS)
reply = ask("let's go with the first one you showed me", memory, FOLDER_ITEMS,
            ChatIntent={"intent": "call", "endpoint": "GET /folders/{folder_id}/items"})
check(reply.route == "call" and "how do I list items" in prompts[0],
      "the model resolves an indirect request from the earlier messages")
reply = ask("let's use the other one", memory, FOLDER_ITEMS,
            ChatIntent={"intent": "call", "endpoint": "POST /folders/teleport"})
check(reply.route == "clarify", "an endpoint that isn't in the spec never opens a request")
reply = ask("let's use the other one", memory, FOLDER_ITEMS,
            ChatIntent={"intent": "call", "endpoint": "DELETE /files/{file_id}"})
check(reply.route == "clarify" and "DELETE /files/{file_id}" in reply.text,
      "a real endpoint nobody mentioned is confirmed first, not opened")
reply = ask("hmm", memory, FOLDER_ITEMS,
            ChatIntent={"intent": "unclear", "clarification": "Which folder?"})
check(reply.text == "Which folder?" and reply.focus == FOLDER_ITEMS,
      "an unclear message gets a question and keeps the focus")
searched = []
original_search = A.search_endpoints
A.search_endpoints = lambda query, k=8: searched.append(query) or [ep("DELETE /folders/{folder_id}")]
reply = ask("and to get rid of one?", memory, FOLDER_ITEMS, answer="Use DELETE /folders/{folder_id}.",
            ChatIntent={"intent": "search", "search_query": "delete a folder"})
check(reply.route == "discovery" and searched == ["delete a folder"]
      and reply.focus.method == "DELETE", "a new question starts a new search, rewritten to stand alone")
reply = ask("which endpoint uploads a file?", memory, FOLDER_ITEMS, answer="none")
check(reply.route == "discovery", "when the intent model is unavailable, routing still works")
A.search_endpoints = original_search

seen_routes = []
UI_SEARCH, A.search_endpoints = A.search_endpoints, lambda query, k=8: seen_routes.append(query) or [LIST_USERS]
LIST_USERS = M.resolve_endpoint(spec, "GET /users")
stay = {"intent": "ask_about_endpoint", "endpoint": "POST /folders"}
ask("which endpoint lists people?", dict(M.new_conversation(), turns=[{"role": "user", "content": "x"}]), CREATE, ChatIntent=stay)
check(len(seen_routes) == 1, "'which endpoint ...' searches, even if the model thinks it's about the open one")
ask("which endpoint lists people?", dict(M.new_conversation(), turns=[{"role": "user", "content": "x"}]), CREATE,
    ChatIntent=dict(stay, intent="call"))
check(len(seen_routes) == 2, "or takes it for a command to call the open one")
seen_routes.pop()
ask("which endpoint did we just use?", dict(M.new_conversation(), turns=[{"role": "user", "content": "x"}]), CREATE, ChatIntent=stay)
check(len(seen_routes) == 1, "but a question pointing back stays with it")

searched, results = [], {}
A.search_endpoints = lambda query, k=8: searched.append(query) or [ep(n) for n in results.get(query, [])][:k]
was_active, provider.PROVIDER_STATUS["active"] = provider.PROVIDER_STATUS["active"], "deepseek"
results = {"let a coworker in": ["GET /folders/{folder_id}/items", "GET /users", "DELETE /files/{file_id}"],
           "Create a collaboration": ["POST /collaborations", "GET /users"]}
ask("let a coworker in", answer="Use POST /collaborations.",
    SearchPhrases={"phrases": [" Create a collaboration ", "", "Create a collaboration", "Invent a teleport", "a", "b"]})
check(searched == ["let a coworker in", "Create a collaboration", "Invent a teleport", "a"],
      "search uses the user's words and at most 3 clean phrases")
listed = prompts[-1]
check("[required body fields (optional body): item, accessible_by, role]" in listed.replace("mandatory body", "optional body")
      and "[optional body fields: " in listed and "can_view_path" in listed.split("[optional body fields: ")[1],
      "candidates list their optional fields too")
check("only the 4 closest matches out of 296 endpoints" in listed and "does not document, say so" not in listed
      and "all the endpoints" in A.coverage_rule(3, 3), "a search that finds nothing isn't proof that the API lacks it")
order = [listed.find(name) for name in ("GET /folders/{folder_id}/items", "POST /collaborations", "GET /users",
                                        "DELETE /files/{file_id}")]
check(-1 not in order and order == sorted(order) and "teleport" not in listed,
      "results take turns without repeats, and a made-up phrase adds nothing")
searched.clear()
reply = ask("let a coworker in", answer="ok")
check(searched == ["let a coworker in"] and reply.route == "discovery", "if rewording fails, the user's words still search")
searched.clear()
provider.PROVIDER_STATUS["active"] = "ollama"
ask("let a coworker in", answer="ok", SearchPhrases={"phrases": ["Create a collaboration"]})
check(searched == ["let a coworker in"] and len(prompts) == 1, "the local model isn't asked to reword")
provider.PROVIDER_STATUS["active"] = "deepseek"


def dies(schema, prompt):
    provider.PROVIDER_STATUS["active"] = "ollama"
    raise provider.BackendSwitched("DeepSeek stopped.")


A.ask_structured = dies
reply = ask("let a coworker in", answer="ok")
check("The AI model changed" in reply.text and reply.route == "discovery", "DeepSeek failing there switches model and answers")
A.ask_structured, provider.PROVIDER_STATUS["active"] = fake_structured, was_active
A.search_endpoints = UI_SEARCH

print("\n=== 2. values from Chat (#11) ===")
LISTING = "POST /folders — Create folder\n"
reply = ask(LISTING + "create a folder named new test folder",
            CallValues={"values": [{"field": "body.name", "value": "new test folder"},
                                   {"field": "body.parent.id", "value": "0"}]})
body = UI.request_body_example(CREATE, reply.values)
check(reply.route == "call" and body["name"] == "new test folder", "the name in the message is filled in")
check(body["parent"]["id"] == "", "a value that isn't in the message is dropped")
reply = ask(LISTING + "create a folder named holiday photos",
            CallValues={"values": [{"field": "name", "value": "holiday photos"}]})
check(reply.route == "call" and reply.values[0]["value"] == "holiday photos",
      "a clear request opens the form whatever the folder is called")
check(ask(LISTING.strip(), answer="It creates a folder.").route == "describe",
      "pasting an endpoint alone still describes it")

memory = M.new_conversation()
M.remember_message(memory, "user", "I need a folder named Q3 Reports")
reply = ask("call it", memory, CREATE,
            CallValues={"values": [{"field": "body.name", "value": "q3 reports"}]})
check(reply.values[0]["value"] == "Q3 Reports" and reply.values[0]["earlier"],
      "a value from an earlier message is used, spelled as the user wrote it, and labelled")
ask("call it", focus=CREATE)
check(not prompts, "a bare command makes no model call")

starter = UI.request_body_example(CREATE)
check(starter == {"name": "", "parent": {"id": ""}}, "required fields start blank, without samples")
check(UI.blank_fields(A.ENDPOINT_SCHEMAS[("POST", "/folders")]["request"], starter)
      == ["name", "parent.id"], "blank required fields are labelled, nested ones included")
try:
    UI.prepare_call(CREATE, spec.base_url, body=starter)
    check(False, "an untouched body stops preparation")
except ValueError as exc:
    check("Fill in `name`" in str(exc) and "Fill in `parent.id`. The spec says: The ID of parent folder." in str(exc), "an untouched body stops preparation")

A.ENDPOINT_SCHEMAS[("POST", "/typed")] = {"request": {
    "type": "object", "required": ["n", "ok", "tags"], "properties": {
        "n": {"type": "integer", "example": 5}, "ok": {"type": "boolean", "example": True},
        "tags": {"type": "array", "items": {"type": "string"}, "example": ["x"]},
        "client_secret": {"type": "string"}, "state": {"type": "string", "enum": ["not_synced"]}}},
    "params": [], "auth_schemes": []}
typed = A.Endpoint(method="POST", path="/typed", description="Typed")
check(UI.request_body_example(typed) == {"n": None, "ok": None, "tags": None},
      "blank numbers, true/false values and lists are null, not 0, false or []")
try:
    UI.prepare_call(typed, "https://x.test", body=UI.request_body_example(typed))
    check(False, "blank typed fields stop preparation")
except ValueError as exc:
    check(all(f"Fill in `{n}`" in str(exc) for n in ("n", "ok", "tags")), "blank typed fields stop preparation")
fields = UI.call_fields(typed)
check("client_secret" not in [f["name"] for f in fields], "credential fields are never read from Chat")
values = UI.check_values(
    [UI.FieldValue(field="body.n", value="42"), UI.FieldValue(field="body.tags", value="red, blue"),
     UI.FieldValue(field="body.state", value="not synced"), UI.FieldValue(field="body.ok", value="true")],
    fields, ["use 42 with tags red and blue, not synced"])
check({v["name"]: v["value"] for v in values}
      == {"n": 42, "tags": ["red", "blue"], "state": "not_synced"},
      "values are converted to their documented type; one the user never wrote is dropped")
check(not UI.check_values([UI.FieldValue(field="body.n", value="4")], fields, ["use 42"]),
      "part of a word or number doesn't count as a match")

print("\n=== 3. history limits (#12) ===")
for backend in ("deepseek", "ollama"):
    provider.PROVIDER_STATUS["active"] = backend
    A._apply_context_profile()
    limit = provider.context_profile()["history_chars"]
    memory = M.new_conversation()
    summaries = []
    A.ask_model = lambda prompt: summaries.append(prompt) or "They are organising folders."
    for index in range(40):
        M.remember_turn(memory, spec, f"question {index} " + "x" * 700, "y" * 700, FOLDER_ITEMS)
        M.compact(memory)
    block = M.history_block(memory, FOLDER_ITEMS, 10**6)
    check(len(block) <= limit + 1_500 and "They are organising" in block and "question 39" in block,
          f"{backend}: a long chat is summarised, stays within the limit and keeps the newest message")
    check("Endpoint in focus: GET /folders/{folder_id}/items" in block,
          f"{backend}: the endpoint comes from code after summarising")
    check(all(len(p) < A.MODEL_PROMPT_CHARS for p in summaries), f"{backend}: summary prompts fit too")
    docs = "D" * (A.MODEL_PROMPT_CHARS - 500)
    check(docs in M.with_history(docs, memory, FOLDER_ITEMS)
          and len(M.with_history(docs, memory, FOLDER_ITEMS)) <= A.MODEL_PROMPT_CHARS,
          f"{backend}: history never pushes documentation out of the prompt")


def broken(prompt):
    raise RuntimeError("down")


A.ask_model = broken
for index in range(12):
    M.remember_message(memory, "user", f"later {index} " + "z" * 700)
reply = ask("call it", memory, FOLDER_ITEMS)
check("could not be summarised" in reply.text and "later 11" in memory["turns"][-1]["content"],
      "a failed summary drops the oldest messages, keeps the newest and says so")
provider.PROVIDER_STATUS["active"] = "deepseek"
A._apply_context_profile()

print("\n=== 4. credentials stay out ===")
memory = M.new_conversation()
M.remember_message(memory, "user", "my token is abcd1234efgh")
ask("password is hunter2 and what does it return", memory, FOLDER_ITEMS, answer="fine",
    ChatIntent={"intent": "ask_about_endpoint", "endpoint": "GET /folders/{folder_id}/items"})
check(prompts and not any("hunter2" in p or "abcd1234efgh" in p for p in prompts),
      "a credential typed into Chat reaches neither the prompt nor the history")
for safe in ("what token is required for this", "which token expired", "is the password needed?",
             "access token for GET /users/me"):
    check(redact_chat_text(safe) == safe, f"an ordinary question is untouched: {safe}")
masked = '{\n  "Authorization": "Bearer <credential>"\n}'
check(redact_log_text(masked) == masked, "a masked header keeps its login type (#8)")
check(redact_log_text("Authorization: Bearer abc.def") == "Authorization: Bearer <redacted>",
      "a real header keeps its login type and loses the credential (#8)")
check("s3cret" not in redact_log_text("Authorization: Token s3cret9"), "other login types are redacted")
check("two words" not in redact_body_text('{"client_secret": "two words", "id": "7"}')
      and '"7"' in redact_body_text('{"client_secret": "two words", "id": "7"}'),
      "a JSON result is redacted by field name and keeps its data")

print("\n=== 5. remembered items (#12) ===")
calls = []
M.remember_success(calls, FOLDER_ITEMS, "https://api.box.com/2.0/folders/0/items", {
    "entries": [{"id": "11", "type": "folder", "name": "Plans", "size": 9},
                {"id": "22", "type": "file", "name": "a.txt"}]})
check(calls[0]["items"][0] == {"id": "11", "type": "folder", "name": "Plans",
                              "kind": "item", "call": "GET /folders/{folder_id}/items"},
      "only the ID, type, name and source call are kept (`kind` comes from the path, not the response)")


def offered(endpoint, name):
    chosen = next(f for f in UI.call_fields(endpoint) if f["name"] == name)
    return [i["value"] for i in M.matching_items(calls, endpoint, chosen)]


check(offered(FOLDER_ITEMS, "folder_id") == ["11"], "folder_id offers folders, not files")
check(offered(CREATE, "parent.id") == ["11"], "parent.id uses its documented type")
check(offered(CREATE, "name") == [], "a field that isn't an ID is offered nothing")
check([i["id"] for i in M.items_used_in(calls, "https://api.box.com/2.0/folders/11", None)] == ["11"],
      "a 404 can be traced back to the remembered item")
M.remember_success(calls, ep("DELETE /folders/{folder_id}"), "https://api.box.com/2.0/folders/11", None)
check([i["id"] for i in M.remembered_items(calls)] == ["22"], "a successful delete forgets the item")
for index in range(60):
    M.remember_success(calls, FOLDER_ITEMS, "", {"entries": [{"id": f"{index}-{n}"} for n in range(80)]})
check(len(calls) == 50 and len(calls[0]["items"]) == 50 and calls[0]["items"][0]["id"] == "59-0",
      "limits hold: 50 calls of 50 items, newest first")
calendly = [{"call": "x", "items": [{"id": "https://api.calendly.com/users/AB", "type": "user",
                                     "name": "", "call": "GET /users/me"}]}]
user_uri = {"location": "query", "name": "user", "format": "uri"}
check(M.matching_items(calendly, FOLDER_ITEMS, user_uri)[0]["value"].endswith("/users/AB"),
      "a URI field gets the full URI")
memory = M.new_conversation()
for index in range(12):
    M.remember_failure(memory, "GET /x", 400, f"bad {index}", available=index % 2 == 0)
block = M.history_block(memory, None, 5_000)
check(len(memory["failures"]) == 10 and "bad 10" in block and "bad 11" not in block,
      "10 failures are kept, and standalone ones aren't sent to the model")

print("\n=== 6. DeepSeek fails mid-session (#16) ===")


class Down(Exception):
    status_code = 503


class BadRequest(Exception):
    status_code = 400


import importlib
importlib.reload(A)
importlib.reload(M)
importlib.reload(UI)
spec = A.parse_openapi(str(BOX))
A.time.sleep = lambda s: None


class Model:
    def __init__(self, *outcomes):
        self.outcomes, self.calls, self.prompts = list(outcomes), 0, []

    def invoke(self, prompt):
        self.calls += 1
        self.prompts.append(prompt)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return type("Reply", (), {"content": outcome})()


A.llm = Model(Down("busy"), "recovered")
check(A.ask_model("hi") == "recovered" and not provider.PROVIDER_STATUS["fell_back"],
      "a temporary failure is retried once and nothing changes")
A.llm = Model(BadRequest("bad"))
try:
    A.ask_model("hi")
    check(False, "our own bad request is raised, not hidden by a fallback")
except BadRequest:
    check(provider.PROVIDER_STATUS["active"] == "deepseek" and A.llm.calls == 1,
          "our own bad request is raised, not hidden by a fallback")
dead, local = Model(Down("x"), Down("key sk-abcdefghijklmnop1234")), Model("local answer")
A.llm = dead
real_chat_model = provider.chat_model


class Local:
    def with_structured_output(self, schema):
        return self

    invoke = local.invoke

    def bind_tools(self, tools, **kwargs):
        return self


real_create, A.create_react_agent = A.create_react_agent, lambda *a, **k: None
provider.chat_model = lambda **k: real_chat_model(**k) and Local()
big = A.MODEL_PROMPT_CHARS
reply = UI.answer_question(spec, "describe POST /folders")
check(dead.calls == 2 and "The AI model changed" in reply.text and "local answer" in reply.text,
      "a lasting failure moves to Ollama, answers the same question and announces it")
check("sk-abcdefghijklmnop1234" not in reply.text, "the announcement carries no credential")
check(A.MODEL_PROMPT_CHARS < big and len(local.prompts[0]) <= A.MODEL_PROMPT_CHARS,
      "limits shrink and the prompt is rebuilt to fit")

reply = ask("call it", dict(M.new_conversation(), turns=[{"role": "user", "content": "a folder for me"}]), CREATE,
            CallValues={"values": [{"field": "body.name", "value": "call it"}]})
check(reply.values == [], "a command is never used as a value")

print("=== pointing at an earlier result ===")
UPLOAD = M.resolve_endpoint(spec, "POST /files/content")
created = []
M.remember_success(created, CREATE, "https://api.box.com/2.0/folders", {
    "id": "3344", "type": "folder", "name": "dec testing",
    "parent": {"id": "0", "type": "folder", "name": "All Files"}})
field = next(f for f in UI.call_fields(UPLOAD) if f["name"] == "attributes.parent.id")
check([i["value"] for i in M.matching_items(created, UPLOAD, field)] == ["3344", "0"],
      "the new folder is offered as the parent, before the folder it sits in")


def pointing(text, remembered=created, before=()):
    memory = M.new_conversation()
    for message in before:
        M.remember_message(memory, "user", message)
    values = [{"location": "body", "name": "attributes.name", "value": "dec testing", "earlier": False}]
    found = UI._pointed_values(UPLOAD, text, memory, remembered, values)
    return [v["value"] for v in found], len(values)


check(pointing("upload a file to this folder")[0] == ["3344"], "'this folder' is the one just created")
check(pointing("call it", before=["upload a file into it"])[0] == ["3344"], "so is 'into it', said a message earlier")
check(pointing("upload it to the dec testing folder") == (["3344"], 0),
      "a folder's name finds its ID and isn't reused as the file's name")
check(pointing("call it")[0] == [] and pointing("upload a file")[0] == [], "nothing is filled in without a reference")
listed = []
M.remember_success(listed, M.resolve_endpoint(spec, "GET /folders/{folder_id}/items"), "https://x/2.0/folders/0/items",
                   {"entries": [{"id": "1", "type": "folder", "name": "A1x"}, {"id": "2", "type": "folder", "name": "A1x"}]})
check(pointing("upload to this folder", listed)[0] == [] and pointing("upload to A1x", listed)[0] == [],
      "an unclear reference fills nothing in")
memory = M.new_conversation()
M.remember_message(memory, "user", "create a folder named dec testing")
M.finish_task(memory)
check(M.user_messages(memory) == [] and "dec testing" in M.history_block(memory, None, 5000),
      "values from a finished request aren't reused, but the chat still remembers it")
reply = UI._call_reply(UPLOAD, "upload to this folder", None, 0, None, None, created)
check("3344" not in reply.text and "dec testing" not in reply.text, "Chat text, which the model sees, has no ID or name")

print("=== what the model is told about a success ===")
memory = M.new_conversation()
M.remember_message(memory, "user", "create a folder named dec testing")
folder = {"id": "3344", "type": "folder", "name": "Dec Testing", "owner": {"id": "9", "type": "user", "name": "Isa"}}
M.remember_result(memory, CREATE, folder)
block = M.history_block(memory, None, 5000)
check('POST /folders returned 1 folder: "Dec Testing"' in block, "type, count, and a name the user already typed")
check("3344" not in block and "Isa" not in block, "no ID and no other data")
LIST = M.resolve_endpoint(spec, "GET /folders/{folder_id}/items")
entries = [{"id": str(n), "type": "file", "name": f"Client {n} lawsuit"} for n in range(12)]
check(M.result_note(memory, LIST, {"total_count": 13, "entries": [*entries, folder]})
      == 'GET /folders/{folder_id}/items returned 12 files, 1 folder, including "Dec Testing"',
      "a list gives counts, and leaves out names the user never typed")
check(M.result_note(memory, LIST, {"entries": []}).endswith("returned 0 items")
      and M.result_note(memory, CREATE, None) == "POST /folders succeeded", "empty and body-less results")
check(M.result_note(memory, LIST, [{"id": "1", "type": "Jane Doe, private"}]).endswith("returned 1 item"),
      "data in a `type` field isn't repeated")

print("\n" + (f"{failures} FAILURE(S)" if failures else "ALL PASS"))
raise SystemExit(1 if failures else 0)
