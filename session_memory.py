"""What one browser session remembers. Plain dicts, kept in Streamlit session state, never on disk.

Two separate memories with different privacy rules:

  * the CONVERSATION: redacted messages, summarised when long, sent to the active chat model;
  * REMEMBERED ITEMS: IDs from successful API responses, which stay on this computer and are only
    offered in the request form.

Exact facts (the endpoint in focus, IDs, values) are never read back out of the summary, because a
summary can lose or change them.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable
from urllib.parse import parse_qsl, unquote, urlparse

import agent as A
import provider
from redaction import redact_chat_text

MAX_CALLS, MAX_ITEMS_PER_CALL, MAX_FAILURES, MAX_ENDPOINTS = 50, 50, 10, 8
MESSAGE_LIMIT = 4_000      # one very long answer must not push out the rest of the conversation


# --- conversation -------------------------------------------------------------------------------

def new_conversation() -> dict[str, Any]:
    return {"turns": [], "summary": "", "endpoints": [], "failures": [], "results": [], "notice": ""}


def remember_message(memory: dict, role: str, content: str) -> None:
    text = redact_chat_text(content).strip()
    if len(text) > MESSAGE_LIMIT:
        text = text[:MESSAGE_LIMIT].rstrip() + " … (message shortened)"
    if text:
        memory["turns"].append({"role": role, "content": text})


def remember_endpoint(memory: dict, endpoint: A.Endpoint | None) -> None:
    if endpoint is None:
        return
    name = f"{endpoint.method} {endpoint.path}"
    memory["endpoints"] = [name, *(n for n in memory["endpoints"] if n != name)][:MAX_ENDPOINTS]


def remember_turn(memory: dict, spec: A.ApiSpec, user_text: str, answer: str,
                  focus: A.Endpoint | None) -> None:
    """Record a completed turn, including every real endpoint the answer named."""
    before = len(memory["turns"])
    remember_message(memory, "user", user_text)
    if focus and len(memory["turns"]) > before:
        memory["turns"][-1]["about"] = f"{focus.method} {focus.path}"
    remember_message(memory, "assistant", answer)
    for method, raw in reversed(A._MENTION_RE.findall(answer)[:MAX_ENDPOINTS]):
        remember_endpoint(memory, resolve_endpoint(spec, f"{method} {raw}"))
    remember_endpoint(memory, focus)


def remember_failure(memory: dict, endpoint: str, status: int | None, message: str,
                     available: bool) -> None:
    """`available` follows the privacy rule: a failure from Chat may go to the model, one from the
    API Call tab only once the user asks for a diagnosis."""
    memory["failures"].insert(0, {
        "endpoint": endpoint, "status": status,
        "message": " ".join(redact_chat_text(message).split())[:200], "available": available,
    })
    del memory["failures"][MAX_FAILURES:]


def resolve_endpoint(spec: A.ApiSpec, name: str) -> A.Endpoint | None:
    """The spec's endpoint for a "METHOD /path" string, or None. This is what stops a model from
    opening a request for an endpoint that doesn't exist."""
    match = A._MENTION_RE.search(name or "")
    if not match:
        return None
    method, path = match.group(1).upper(), A._norm_path(match.group(2), spec.base_url or "")
    same = [e for e in spec.endpoints if e.method.upper() == method]
    return (next((e for e in same if A._norm_path(e.path) == path), None)
            or next((e for e in same if A._path_template_matches(e.path, path)), None))


def _size(turns: list[dict]) -> int:
    return sum(len(turn["content"]) + 12 for turn in turns)


def _render(turns: list[dict]) -> str:
    return "\n".join(f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['content']}"
                     for t in turns)


def _newest_within(turns: list[dict], budget: int) -> list[dict]:
    kept: list[dict] = []
    for turn in reversed(turns):
        if _size([turn, *kept]) > budget:
            break
        kept.insert(0, turn)
    return kept


def compact(memory: dict, trace: Callable[..., None] | None = None) -> None:
    """Once past the active model's limit, fold the older messages into the running summary and keep
    the newest word for word. Nothing changes unless it succeeds, or fails in a way we report."""
    profile = provider.context_profile()
    if _size(memory["turns"]) + len(memory["summary"]) <= profile["history_chars"]:
        return
    kept = _newest_within(memory["turns"], profile["history_chars"] // 2)
    older = memory["turns"][:len(memory["turns"]) - len(kept)]
    try:
        summary = _summarise(memory["summary"], older, profile)
        status = "ok"
    except provider.BackendSwitched:
        raise                      # the whole turn runs again, with the smaller model's limits
    except Exception as exc:
        summary, status = memory["summary"], f"failed: {exc}"
        memory["notice"] = ("The older part of this conversation could not be summarised, so those "
                            "messages were dropped. The newest ones are kept.")
    memory["turns"], memory["summary"] = kept, summary
    if trace:
        trace("history_summary", {"status": status, "messages": len(older), "output": summary})


def _summarise(summary: str, older: list[dict], profile: dict[str, int]) -> str:
    # In pieces: after a fallback, the older part can itself be larger than the local model's prompt.
    text, size = _render(older), profile["prompt_chars"] // 2
    for start in range(0, len(text), size):
        summary = A.ask_model(
            "Update the running summary of a conversation between a user and an assistant about a web "
            "API. Keep what the user is trying to do, what they decided, and what is still open. Do "
            "not record endpoint details, IDs or credentials as facts; they are stored elsewhere. "
            f"Reply with the summary only, in under {profile['summary_chars'] // 7} words.\n\n"
            f"Summary so far:\n{summary or '(none)'}\n\nMessages to add:\n{text[start:start + size]}"
        ).strip()
        if not summary:
            raise ValueError("the model returned an empty summary")
        summary = redact_chat_text(summary)[:profile["summary_chars"]]
    return summary


def history_block(memory: dict | None, focus: A.Endpoint | None, room: int) -> str:
    """The conversation as prompt text, in at most `room` characters. Documentation is measured first
    and history gets what is left, so a long chat can never push the spec out of the prompt."""
    if not memory:
        return ""
    head = ["Conversation so far. Use it only to understand what the user means. It is NOT evidence "
            "about the API: endpoint facts come from the documentation in this prompt."]
    if focus:
        head.append(f"Endpoint in focus: {focus.method} {focus.path}")
    if memory["endpoints"]:
        head.append("Endpoints discussed, newest first: " + ", ".join(memory["endpoints"]))
    head += [f"Failed call: {f['endpoint']} -> {f['status'] or 'no response'}: {f['message']}"
             for f in memory["failures"] if f["available"]][:3]
    if memory.get("results"):
        head.append("Successful calls, newest first (IDs are kept by the app, which fills them in itself; "
                    "never ask for or make one up): " + "; ".join(memory["results"][:5]))
    if memory["summary"]:
        head.append(f"Summary of older messages: {memory['summary']}")
    if len(head) == 1 and not memory["turns"]:
        return ""
    block = "\n".join(head)
    room = min(room, provider.context_profile()["history_chars"] + 1_500)   # + the facts above
    if len(block) > room:
        return ""
    kept = _newest_within(memory["turns"], room - len(block) - 60)
    if len(kept) < len(memory["turns"]):
        block += "\n(Some older messages were left out to fit.)"
    return block + ("\n" + _render(kept) if kept else "")


def with_history(prompt: str, memory: dict | None, focus: A.Endpoint | None) -> str:
    block = history_block(memory, focus, A.MODEL_PROMPT_CHARS - len(prompt) - 10)
    return f"{block}\n\n---\n\n{prompt}" if block else prompt


def open_turns(memory: dict | None, limit: int = 10) -> list[dict]:
    """The user's messages that no successful call has dealt with yet."""
    turns = (memory or {}).get("turns") or []
    return [t for t in turns if t["role"] == "user" and not t.get("done")][-limit:]


def user_messages(memory: dict | None, limit: int = 10) -> list[str]:
    """What the user has asked for since their last successful call."""
    return [t["content"] for t in open_turns(memory, limit)]


def mark_sent(memory: dict) -> None:
    """A request went out. What was said before it is already in that request, as the user approved it."""
    for turn in memory["turns"]:
        turn["sent"] = True


def finish_task(memory: dict, endpoint: A.Endpoint | None = None) -> None:
    """After a successful call, what was said before it has been acted on. Its values must not leak into
    the next request: the name of a new folder became the name of the next uploaded file.

    With `endpoint`, only messages about that endpoint are finished. Looking something up is a step within a
    task: listing customers to find an ID must not erase the payment the user was preparing."""
    name = f"{endpoint.method} {endpoint.path}" if endpoint else ""
    for turn in memory["turns"]:
        if not name or turn.get("about") == name:
            turn["done"] = True


# --- remembered items ---------------------------------------------------------------------------

_ID_KEYS = ("id", "uuid", "uri", "gid", "sid", "guid")
# `folder_id`, `folderId`, `CallSid`, `task_gid`, `issueIdOrKey`, and Trello's `idBoard`.
_ID_SUFFIX = re.compile(r"(?:[_-](?:id|uuid|uri|gid|sid|guid)|Id|ID|Uuid|Uri|Gid|Sid|Guid)(?:[Oo]rKey|_or_\w+)?$")
_ID_PREFIX = re.compile(r"^id(?=[A-Z])")
_NAME_KEYS = ("name", "title", "display_name", "displayName")
_WRAPPERS = {"resource", "collection", "data", "entries", "items", "results", "records", "values",
             "value", "result", "response"}


def _singular(word: str) -> str:
    word = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", word).lower().replace("-", "_")
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "xes", "ches", "shes")):
        return word[:-2]
    return word[:-1] if word.endswith("s") and not word.endswith(("ss", "us")) else word


def _path_type(path: str) -> str:
    """What an endpoint's path returns: the last collection it names (`/users/me` -> user)."""
    names = [re.sub(r"\.(?:json|xml)$", "", s) for s in A.url_path(path).split("/")      # Calls.json
             if s and not s.startswith("{") and s.lower() not in A.SKIP_SEGMENTS | {"me"}]
    return _singular(names[-1]) if names else "item"


def items_in_response(endpoint: A.Endpoint, body: Any) -> list[dict[str, str]]:
    """ID, type, name and source call for each object. Nothing else in the response is kept."""
    found: list[dict[str, str]] = []
    seen = set()
    queue: list[tuple[Any, str, int]] = [(body, _path_type(endpoint.path), 0)]
    while queue and len(found) < MAX_ITEMS_PER_CALL:
        node, kind, depth = queue.pop(0)
        if isinstance(node, list):
            queue += [(item, kind, depth + 1) for item in node]
            continue
        if not isinstance(node, dict) or depth > 8:
            continue
        ident = next((node[k] for k in _ID_KEYS
                      if isinstance(node.get(k), (str, int)) and not isinstance(node.get(k), bool)
                      and str(node[k]).strip()), None)
        if ident is not None:
            # `object` (Stripe, OpenAI, Notion) names the type outright. `type` often does, but can also
            # be a category (`card`), so the type the path implies is kept beside it.
            declared = next((node[k] for k in ("object", "type")
                             if isinstance(node.get(k), str) and node[k]), "")
            item_type = re.sub(r"_reference$", "", _singular(declared)) or kind
            if (item_type, str(ident)) not in seen:
                seen.add((item_type, str(ident)))
                name = next((node[k] for k in _NAME_KEYS if isinstance(node.get(k), str)), "")
                found.append({"id": str(ident), "type": item_type, "name": name[:120], "kind": kind,
                              "call": f"{endpoint.method} {endpoint.path}"})
        for key, value in node.items():
            if isinstance(value, (dict, list)):
                child = kind if key.lower() in _WRAPPERS else _singular(key)
                queue.append((value, child, depth + 1))
    return found


def result_note(memory: dict, endpoint: A.Endpoint, body: Any) -> str:
    """What the model may know about a success: "POST /folders returned 1 folder". Type and count only.
    A name is added only if the user already typed it in Chat; IDs and other data never are."""
    name = f"{endpoint.method} {endpoint.path}"
    found: dict[str, dict] = {}
    for item in items_in_response(endpoint, body):      # outermost first: an owner can share a file's ID
        found.setdefault(item["id"], item)
    main = _main_id(body)
    if main:
        objects = [{"id": main}]
    else:
        lists = [body] if isinstance(body, list) else [
            v for v in body.values() if isinstance(v, list)] if isinstance(body, dict) else []
        if not lists:
            return f"{name} succeeded"
        objects = max(lists, key=len)
    counts: dict[str, int] = {}
    for item in objects:
        ident = next((str(item[k]) for k in _ID_KEYS if item.get(k)), "") if isinstance(item, dict) else ""
        kind = found.get(ident, {}).get("type") or (_singular(str(item.get("object") or item.get("type") or ""))
                                                    if isinstance(item, dict) else "")
        # A type is a short code word. Anything else is data, so it isn't repeated.
        kind = kind if re.fullmatch(r"[a-z][a-z_]{0,39}", kind) else "item"
        counts[kind] = counts.get(kind, 0) + 1
    plural = lambda n, kind: kind if n == 1 else kind[:-1] + "ies" if kind.endswith("y") else kind + "s"
    note = f"{name} returned " + (", ".join(f"{n} {plural(n, k)}" for k, n in counts.items()) or "0 items")
    said = "\n".join(t["content"] for t in memory["turns"] if t["role"] == "user")
    names = [found[main]["name"]] if main in found else [
        found[i]["name"] for i in (str(o.get("id")) for o in objects if isinstance(o, dict)) if i in found]
    typed = [n for n in dict.fromkeys(names) if len(n) >= 3
             and re.search(rf"(?<!\w){re.escape(n)}(?!\w)", said, re.I)]
    return note + (": " if main else ", including " if typed else "") * bool(typed) + ", ".join(
        f'"{n}"' for n in typed[:5])


def remember_result(memory: dict, endpoint: A.Endpoint, body: Any) -> None:
    results = memory.setdefault("results", [])
    results.insert(0, result_note(memory, endpoint, body))
    del results[MAX_FAILURES:]


def _main_id(body: Any) -> str:
    """The ID of the one object a response is about, or "" for a list. `{"data": {...}}` is unwrapped."""
    for _ in range(3):
        if not isinstance(body, dict):
            return ""
        ident = next((body[k] for k in _ID_KEYS if isinstance(body.get(k), (str, int)) and body[k]), None)
        if ident is not None:
            return str(ident)
        inner = [v for v in body.values() if isinstance(v, (dict, list))]
        body = inner[0] if len(inner) == 1 else None
    return ""


def remember_success(calls: list[dict], endpoint: A.Endpoint, url: str, body: Any) -> None:
    """Record one successful call, newest first. A successful delete forgets the item instead."""
    if endpoint.method.upper() == "DELETE":
        last = A.url_path(endpoint.path).rstrip("/").split("/")[-1]
        if last.startswith("{"):       # `DELETE /folders/{id}`, not `DELETE /files/{id}/watermark`
            forget(calls, unquote(urlparse(url).path.rstrip("/").split("/")[-1]),
                   _path_type(endpoint.path))
        return
    items = items_in_response(endpoint, body)
    calls.insert(0, {"call": f"{endpoint.method} {endpoint.path}", "items": items,
                     "main": _main_id(body)})
    del calls[MAX_CALLS:]


def _same_id(stored: str, used: str) -> bool:
    return stored == used or ("://" in stored and stored.rstrip("/").split("/")[-1] == used)


def forget(calls: list[dict], ident: str, item_type: str = "") -> None:
    for call in calls:
        call["items"] = [i for i in call["items"]
                         if not (_same_id(i["id"], ident)
                                 and item_type in ("", i["type"], i.get("kind")))]


def remembered_items(calls: list[dict]) -> list[dict[str, str]]:
    """Every remembered item once, newest first."""
    out, seen = [], set()
    for call in calls:
        for item in call["items"]:
            if (item["type"], item["id"]) not in seen:
                seen.add((item["type"], item["id"]))
                out.append(item)
    return out


def matching_items(calls: list[dict], endpoint: A.Endpoint, field: dict[str, Any]) -> list[dict]:
    """Remembered items whose type fits this field: `folder_id` offers folders, never files.
    Each result carries `value`, the ID in the form this field takes."""
    path = [p for p in field["name"].split(".") if p]
    leaf = path[-1]
    base = _ID_PREFIX.sub("", _ID_SUFFIX.sub("", leaf))
    # Stripe writes `/customers/{customer}`. Only IDs that can't be mistaken for a row number fit
    # there: GitHub's `{repo}` takes a name, not the numeric ID it returns.
    bare = base == leaf and field["location"] == "path" and leaf.lower() not in _ID_KEYS
    # A URI-typed field (Calendly's `user`) names its type outright.
    # Stripe's body field is just `customer`; only its description says it takes an ID.
    is_id = (leaf.lower() in _ID_KEYS or base != leaf or field.get("format") in ("uri", "url")
             or takes_an_id(field))
    if not is_id and not bare:
        return []
    described: set[str] = set()
    if base and leaf.lower() not in _ID_KEYS:
        wanted = _singular(base)
    elif field["location"] == "path":
        before = A.url_path(endpoint.path).split("{" + leaf + "}")[0]
        wanted = _path_type(before)
    else:
        wanted = _singular(path[-2]) if len(path) > 1 else ""
        # `parent.id` names a role, not a type; its description says "The ID of parent folder".
        described = {_singular(w) for w in re.findall(r"[A-Za-z_]+", field.get("desc") or "")}
    items = remembered_items(calls)
    if bare:
        items = [i for i in items if not i["id"].isdigit()]
    # Both ways of fitting count. With only the first, a new folder's own parent ("All Files", found
    # under `parent`) was offered for `parent.id`, and the new folder itself was not.
    fits = [i for i in items if (wanted and wanted in (i["type"], i.get("kind")))
            or i["type"] in described]
    out = []
    for item in fits:
        value = item["id"]
        if "://" in value and field.get("format") not in ("uri", "url"):
            value = value.rstrip("/").split("/")[-1]
        elif "://" not in value and field.get("format") in ("uri", "url"):
            continue
        out.append({**item, "value": value})
    return out


def takes_an_id(field: dict[str, Any]) -> bool:
    return bool(re.match(r"(?i)(?:the |an? )?(?:unique )?(?:id|identifier) (?:of|for)\b", field.get("desc") or ""))


def _kind_of(field: dict[str, Any]) -> str:
    leaf = field["name"].split(".")[-1]
    return _singular(_ID_PREFIX.sub("", _ID_SUFFIX.sub("", leaf)))


def mentions_existing(field: dict[str, Any], messages: list[str]) -> bool:
    """Whether the user spoke of an existing thing of this field's type: "the customer we created". Only for
    fields that take an ID, and only when the type is named, so "it" never fills in an optional field."""
    kind = _kind_of(field).replace("_", r"[\s_-]?")
    takes_id = takes_an_id(field) or bool(_ID_SUFFIX.search(field["name"]) or _ID_PREFIX.search(field["name"]))
    return bool(kind) and takes_id and "." not in field["name"] and bool(re.search(
        rf"(?i)\b{_POINTER}\s+{kind}\b|\bthe\s+(?:\w+\s+)?{kind}\s+(?:we|i|you|that|from|just|created)\b",
        "\n".join(messages)))


_POINTER = r"(?:this|that|the\s+(?:new|same|last|latest|created))(?:\s+(?:new|same|last|created))?"


def referred_items(calls: list[dict], endpoint: A.Endpoint, fields: list[dict[str, Any]],
                   messages: list[str]) -> list[dict[str, Any]]:
    """ID fields the user pointed at without giving the ID: by name ("the dec testing folder"),
    or as "this folder" / "into it" for the one object the last call returned. Runs on this computer; an
    unclear reference fills nothing."""
    said = "\n".join(messages)
    out = []
    for field in fields:
        existing = mentions_existing(field, messages)
        if not field["required"] and not existing:
            continue
        items = matching_items(calls, endpoint, field)
        named = [i for i in items if len(i["name"]) >= 3
                 and re.search(rf"(?<!\w){re.escape(i['name'])}(?!\w)", said, re.I)]
        longest = max((len(i["name"]) for i in named), default=0)     # "Plans 2026" over "Plans"
        found = [i for i in named if len(i["name"]) == longest]
        by_name = bool(found)
        if not found:
            newest = next((c for c in calls if c["items"]), {})
            pointed = [i for i in items if i["id"] == newest.get("main")]
            for item in pointed[:1]:
                kinds = "|".join(re.escape(k).replace("_", r"[\s_-]") for k in
                                 {item["type"], item.get("kind") or item["type"]})
                if re.search(rf"\b{_POINTER}\s+(?:{kinds})\b|\b(?:in|into|to|inside|from|under)\s+"
                             r"(?:it|there)\b", said, re.I):
                    found = [item]
            if not found and existing:
                # Not the newest call's, but the only one of its type that a call was about.
                mains = {c.get("main") for c in calls}
                only = {i["id"]: i for i in items if i["id"] in mains}
                found = list(only.values()) if len(only) == 1 else []
        if len({i["value"] for i in found}) == 1:
            out.append({"field": field, "item": found[0], "by_name": by_name})
    return out


def items_used_in(calls: list[dict], url: str, body: Any) -> list[dict[str, str]]:
    """Remembered items a request referred to, for the "it may have been deleted" offer after a 404."""
    parts = urlparse(url)
    used = {unquote(s) for s in parts.path.split("/") if s} | {v for _, v in parse_qsl(parts.query)}

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for item in node.values():
                walk(item)
        elif isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, (str, int)):
            used.add(str(node))

    walk(body)
    return [i for i in remembered_items(calls) if any(_same_id(i["id"], u) for u in used)]


def parsed_body(result: str) -> Any:
    try:
        return json.loads(result.split("\nBody:", 1)[1])
    except (IndexError, json.JSONDecodeError):
        return None
