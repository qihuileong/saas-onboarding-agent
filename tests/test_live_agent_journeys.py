"""End-to-end journeys with real model answers.

Unlike the fast regression scripts, this file calls the configured chat model: DeepSeek when a key is
set (a few paid calls), or the local model with `LLM_PROVIDER=ollama`. Embeddings are always local.
Run it on both after changing prompts or routing. It never sends a request to the APIs it describes.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent as A
import provider
import session_memory as M
import ui_service as UI


SPEC = Path(__file__).resolve().parent / "fixtures" / "calendly.yaml"
failures = 0


def check(condition, label):
    global failures
    if condition:
        print(f"  [PASS] {label}")
    else:
        failures += 1
        print(f"  [FAIL] {label}")


def ask(spec, text, **context):
    started = time.perf_counter()
    reply = UI.answer_question(spec, text, **context)
    print(
        f"\n> {text}\n"
        f"  route={reply.route} focus="
        f"{reply.focus.method + ' ' + reply.focus.path if reply.focus else '(none)'} "
        f"duration={time.perf_counter() - started:.2f}s\n\n{reply.text}\n"
    )
    return reply


requested = provider.PROVIDER_STATUS["active"]
A.verify_provider()
print(provider.status_banner())
check(provider.PROVIDER_STATUS["active"] == requested, "the run really uses the configured backend")

print("=== 1. real parsing and semantic retrieval ===")
spec = A.onboard(str(SPEC))
check(len(spec.endpoints) == 61, "the pinned Calendly spec parses all 61 endpoints")

workflow = ask(
    spec,
    "I need to create a one-off scheduling link and then book an attendee",
)
check(
    workflow.route == "workflow-brief",
    "an explicit sequence uses the deterministic workflow-safety route",
)
check(
    "does **not** establish an execution order" in workflow.text
    and "GET /user_availability_schedules" not in workflow.text,
    "the workflow answer withholds unproved handoffs and filters method noise",
)


print("\n=== 2. real model discovery ===")
booking = ask(spec, "Which endpoint books an invitee directly from my app?")
check(
    booking.route == "discovery"
    and booking.focus is not None
    and booking.focus.method == "POST"
    and booking.focus.path == "/invitees",
    "semantic retrieval plus the model selects POST /invitees",
)
check(
    "POST /invitees" in booking.text
    and "[!] grounding check" not in booking.text
    and "[!] retrieval grounding" not in booking.text,
    "the discovery answer is useful and passes both endpoint grounding gates",
)


print("\n=== 3. real model endpoint detail ===")
detail = ask(
    spec,
    "What auth and required request fields does POST /one_off_event_types use?",
)
check(
    detail.route == "describe"
    and detail.focus is not None
    and detail.focus.path == "/one_off_event_types",
    "an exact method/path stays focused on the named endpoint",
)
check(
    all(field in detail.text for field in ("name", "host", "duration", "date_setting"))
    and "Bearer <credential>" in detail.text,
    "the model reports the documented required fields and masked auth placement",
)

schema = ask(
    spec,
    "show the request schema for this endpoint",
    last_endpoint=detail.focus,
)
check(
    schema.route == "example"
    and "POST /one_off_event_types" in schema.text
    and "request body (example)" in schema.text,
    "an anaphoric schema follow-up uses deterministic spec rendering",
)


print("\n=== 4. no-send call routing and pagination ===")
original_http_call = A._do_http_call
A._do_http_call = lambda *args, **kwargs: (_ for _ in ()).throw(
    AssertionError("answer routing must not execute HTTP")
)
try:
    selected = ask(spec, "call GET /users/me")
finally:
    A._do_http_call = original_http_call
check(
    selected.route == "call"
    and selected.focus is not None
    and selected.focus.path == "/users/me",
    "a call request selects the builder without sending HTTP",
)

first_page = ask(spec, "list 2 endpoints")
next_page = ask(spec, "next 2 endpoints", list_cursor=first_page.list_cursor)
check(
    "Endpoints 1-2" in first_page.text
    and "Endpoints 3-4" in next_page.text,
    "endpoint pagination advances deterministically across turns",
)


print("\n=== 5. a real conversation: context, intent and values ===")
memory = M.new_conversation()


def say(spec, text, focus):
    reply = ask(spec, text, memory=memory, last_endpoint=focus)
    M.remember_turn(memory, spec, text, reply.text, reply.focus)
    return reply


first = say(spec, "Which endpoint shows my own user details?", None)
check(first.focus is not None and first.focus.path == "/users/me", "the first question finds /users/me")
indirect = say(spec, "great, let's use that one now", first.focus)
check(indirect.route == "call" and indirect.focus.path == "/users/me",
      "an indirect request opens the endpoint from the conversation")
new_topic = say(spec, "which endpoint cancels a scheduled event?", indirect.focus)
check(new_topic.focus is not None and "cancellation" in new_topic.focus.path,
      "a new question still starts a new search")

box = A.onboard(str(SPEC.parent / "box-openapi3.json"))
for folder in ("new test folder", "holiday photos"):
    reply = ask(box, f"POST /folders — Create folder\ncreate a folder named {folder}",
                memory=M.new_conversation())
    body = UI.request_body_example(reply.focus, reply.values)
    check(reply.route == "call" and body == {"name": folder, "parent": {"id": ""}},
          f"the form gets the name '{folder}' and nothing invented")
memory = M.new_conversation()
create = M.resolve_endpoint(box, "POST /folders")
M.remember_turn(memory, box, "I need a folder called Q3 Reports inside folder 4821",
                "`POST /folders` creates a folder.", create)
reply = ask(box, "yes, do it", memory=memory, last_endpoint=create)
check(UI.request_body_example(create, reply.values) == {"name": "Q3 Reports", "parent": {"id": "4821"}},
      "values from an earlier message are filled in")

print("\n=== 6. everyday words find the right endpoint ===")
EVERYDAY = {"box": [
    ("make a new folder", "POST /folders"), ("put a file into box", "POST /files/content"),
    ("get a copy of a file onto my computer", "GET /files/{file_id}/content"),
    ("let a coworker into a folder", "POST /collaborations"),
    ("see what's inside a folder", "GET /folders/{folder_id}/items"),
    ("find a document by its name", "GET /search"), ("throw away a file", "DELETE /files/{file_id}"),
    ("leave a note on a file", "POST /comments"),
], "calendly": [
    ("call off a meeting", "POST /scheduled_events/{uuid}/cancellation"), ("book someone into a slot", "POST /invitees"),
    ("what meetings do I have coming up", "GET /scheduled_events"),
    ("who is attending a meeting", "GET /scheduled_events/{uuid}/invitees"),
    ("get notified when somebody books", "POST /webhook_subscriptions"),
    ("mark that a guest never turned up", "POST /invitee_no_shows"),
]}
if provider.context_profile()["search_phrases"]:        # the local model searches with the user's words alone
    missed = []
    for source, questions in EVERYDAY.items():
        api = A.onboard(str(SPEC.parent / {"box": "box-openapi3.json", "calendly": "calendly.yaml"}[source]))
        A.ensure_endpoint_index(api)
        with ThreadPoolExecutor(6) as pool:
            phrases = list(pool.map(lambda q: UI._search_phrases(q[0], api, None), questions))
        for (text, wanted), extra in zip(questions, phrases):
            if wanted not in [UI._endpoint_name(e) for e in UI._search(api, [text, *extra], 8)]:
                missed.append(f"{text} -> {wanted} (searched: {extra})")
    print("\n".join(missed))
    check(len(missed) <= 1, f"{sum(map(len, EVERYDAY.values())) - len(missed)} of 14 found in the top 8 (13 needed)")

print("\n=== 6b. numbers in the unit the docs ask for, from any kind of API ===")
import json, tempfile
UNITS = [("amount", "integer", "In the smallest currency unit, so 100 means 1.00 dollar.", "charge 90 usd", 9000),
         ("price", "string", "Decimal text with two digits, such as 10.00.", "the price is 90 dollars", "90.00"),
         ("timeout", "integer", "How long to wait, in milliseconds.", "wait 5 seconds", 5000),
         ("max_size", "integer", "Largest file accepted, in kilobytes of 1000 bytes.", "files up to 2 MB", 2000),
         ("count", "integer", "How many copies to print.", "print 3 copies", None),
         ("age", "integer", "Age in years.", "the age is 40", None)]
if provider.context_profile()["plan_calls"]:
    path = Path(tempfile.mkdtemp()) / "units.json"
    path.write_text(json.dumps({"openapi": "3.0.3", "info": {"title": "u", "version": "1"}, "servers": [{"url": "https://a.example.com"}],
        "paths": {f"/{n}": {"post": {"responses": {"200": {"description": "ok"}}, "requestBody": {"content": {"application/json": {"schema": {
            "type": "object", "required": [n], "properties": {n: {"type": kind, "description": note}}}}}}}} for n, kind, note, _, _ in UNITS}}), encoding="utf-8")
    units = A.onboard(str(path))
    for name, _, _, words, wanted in UNITS:
        value = (UI.answer_question(units, f"call POST /{name}: {words}").values or [{}])[0]
        check(value.get("suggest") == wanted, f"'{words}' for {name}: suggests {value.get('suggest')}")

print("\n=== 7. not finding something isn't proof that it doesn't exist ===")
import re
OVERCLAIM = re.compile(r"(?i)(?:\b(?:api|spec|documentation|docs)\b[^.\n]{0,40}(?:does not|doesn't|do not|don't) "
                       r"(?:document|support|offer|provide|have|include)|no such endpoint)")
for task in ("Which endpoint sends a fax?", "Which endpoint issues a payroll payment to an employee?"):
    missing = ask(box, task)
    check(missing.route == "discovery" and not OVERCLAIM.search(missing.text), f"no overclaim: {task}")


if failures:
    print(f"\n{failures} FAILURE(S)")
    raise SystemExit(1)
print("\nALL PASS")
