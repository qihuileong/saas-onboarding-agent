"""Streamlit UI for the local SaaS onboarding agent."""

from __future__ import annotations

from contextlib import redirect_stdout
from datetime import datetime
import importlib
import io
import json
import platform
import re
import time
from typing import Any
from urllib.parse import parse_qsl, urlparse
import uuid

import streamlit as st

import provider
import redaction

# A hot edit can keep an old module in memory, and the others import names from these two.
if not hasattr(redaction, "scrub"):
    importlib.reload(redaction)
if not hasattr(provider, "BackendSwitched"):
    importlib.reload(provider)

import agent as A
import session_memory as M
import ui_service as UI
from endpoint_index import IndexJob, IndexPending
from redaction import protect, redact_body_text, redact_chat_text

# Streamlit reruns this file but can retain already-imported local modules. Reload an older service
# contract before rendering so a hot edit cannot leave the page calling a stale function signature.
if getattr(A, "API_VERSION", 0) < 12:
    importlib.reload(A)
if not hasattr(M, "remember_result"):
    importlib.reload(M)
if getattr(UI, "API_VERSION", 0) < 26:
    importlib.reload(UI)


st.set_page_config(
    page_title="SaaS API Onboarding Agent",
    page_icon="🔌",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2.5rem; padding-bottom: 3rem;}
    [data-testid="stMetricValue"] {font-size: 1.35rem;}
    .muted {color: #6b7280; font-size: .92rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "spec": None,
        "agent_runtime": None,
        "provider_checked": False,
        "runtime_notice": "",
        "source": "",
        "messages": [],
        "last_endpoint": None,
        "list_cursor": 0,
        "logs": [],
        "traces": [],
        "pending_call": None,
        "call_origin": "manual",
        "pending_call_origin": "manual",
        "last_call_result": None,
        "last_api_exchange": None,
        "active_chat_call_id": "",
        "index_job": None,          # the search index being built in the background
        "waiting_question": None,   # a Chat question that needs that index
        "index_drawn_by_page": False,
        "onboarding_source": "",    # the link box
        "load_requested": False,    # a button asked to load what is in the link box
        "queued_question": "",      # a button asked this in Chat
        "chosen_scheme": "",        # the login method selected under Credentials
        "conversation": M.new_conversation(),
        "remembered_calls": [],     # IDs from successful responses; never sent to the model
        "credential_approvals": {}, # "host::scheme" -> the host whose credential may be used there
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _session_secrets() -> set[str]:
    return {
        str(st.session_state[key])
        for key in st.session_state
        if str(key).startswith("credential::") and st.session_state.get(key)
    }


def _add_chat_message(role: str, content: str, **extra: Any) -> None:
    """Show a message in Chat and remember it for later turns. Anything that looks like a credential
    is removed before it is stored, so it can't reach the history or its summary."""
    content = redact_chat_text(content, _session_secrets())
    st.session_state.messages.append({"role": role, "content": content, **extra})
    M.remember_message(st.session_state.conversation, role, content)


def _session_safe_text(value: Any) -> str:
    """Redact credential-shaped text and exact credentials held by this browser session.

    Shape-based redaction covers ordinary Authorization headers and token fields. Exact replacement
    also protects traces and model prompts when an API reflects a credential under an unexpected
    response key such as ``echo``.
    """
    text = UI.redact_log_text(str(value))
    for secret in sorted(_session_secrets(), key=len, reverse=True):
        text = text.replace(secret, "<redacted>")
    return text


def _log(level: str, stage: str, message: str, **details: Any) -> None:
    record = {
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "level": level.upper(),
        "stage": stage,
        "message": _session_safe_text(message),
    }
    if details:
        record["details"] = {
            key: _session_safe_text(value) for key, value in details.items()
        }
    st.session_state.logs.append(record)
    if len(st.session_state.logs) > 1000:
        del st.session_state.logs[:-1000]


def _log_level_for(message: str, default: str = "INFO") -> str:
    lower = message.lower()
    if any(marker in lower for marker in ("failed", "traceback", "exception")):
        return "ERROR"
    if any(marker in lower for marker in (
        "[!]",
        "warning",
        "unavailable",
        "no machine-readable openapi",
        "falling back",
        "not documented",
    )):
        return "WARNING"
    return default


def _trace_safe(value: Any) -> Any:
    """Recursively remove credential-shaped values while preserving debuggable trace content."""
    if isinstance(value, str):
        return _session_safe_text(value)
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if any(secret in str(key).lower() for secret in (
                "credential", "password", "access_token", "refresh_token", "api_key",
            )):
                out[key] = "<redacted>"
            else:
                out[key] = _trace_safe(item)
        return out
    if isinstance(value, (list, tuple)):
        return [_trace_safe(item) for item in value]
    return value


def _start_trace(name: str, trace_input: Any, **metadata: Any) -> dict[str, Any]:
    trace = {
        "trace_id": uuid.uuid4().hex,
        "name": name,
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        "input": _trace_safe(trace_input),
        "output": None,
        "metadata": _trace_safe(metadata),
        "spans": [],
        "_started_perf": time.perf_counter(),
    }
    st.session_state.traces.append(trace)
    if len(st.session_state.traces) > 200:
        del st.session_state.traces[:-200]
    return trace


def _add_span(trace: dict[str, Any], name: str, payload: dict[str, Any]) -> None:
    trace["spans"].append({
        "span_id": uuid.uuid4().hex,
        "name": name,
        "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        **_trace_safe(payload),
    })


def _finish_trace(
    trace: dict[str, Any],
    *,
    status: str,
    output: Any = None,
    error: str = "",
    **metadata: Any,
) -> None:
    started = trace.pop("_started_perf", time.perf_counter())
    trace["ended_at"] = datetime.now().astimezone().isoformat(timespec="milliseconds")
    trace["duration_ms"] = round((time.perf_counter() - started) * 1000, 2)
    trace["status"] = status
    trace["output"] = _trace_safe(output)
    if error:
        trace["error"] = _session_safe_text(error)
    trace["metadata"].update(_trace_safe(metadata))


class _LogWriter(io.TextIOBase):
    """Turn legacy print lines into structured UI log records."""

    def __init__(self, stage: str):
        self.stage = stage
        self.buffer = ""

    def write(self, text: str) -> int:
        self.buffer += text
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            if line.strip():
                clean = line.strip()
                _log(_log_level_for(clean), self.stage, clean)
        return len(text)

    def flush(self) -> None:
        if self.buffer.strip():
            clean = self.buffer.strip()
            _log(_log_level_for(clean), self.stage, clean)
        self.buffer = ""


def _agent_snapshot() -> dict[str, Any]:
    """Keep the loaded API usable if onboarding a replacement source fails."""
    return {
        "schemas": dict(A.ENDPOINT_SCHEMAS),
        "root": A._SPEC_ROOT,
        "auth": dict(A.AUTH_SCHEMES),
        "provenance": A.SPEC_PROVENANCE,
        "corpus": list(A.DOC_CORPUS),
        "index": list(A.ENDPOINT_INDEX),
        "vectors": list(A.ENDPOINT_VECS),
        "indexed_for": A._INDEXED_FOR,
    }


def _restore_agent(snapshot: dict[str, Any]) -> None:
    A.ENDPOINT_SCHEMAS.clear()
    A.ENDPOINT_SCHEMAS.update(snapshot["schemas"])
    A._SPEC_ROOT = snapshot["root"]
    A.AUTH_SCHEMES = snapshot["auth"]
    A.SPEC_PROVENANCE = snapshot["provenance"]
    A.DOC_CORPUS[:] = snapshot["corpus"]
    A.ENDPOINT_INDEX[:] = snapshot["index"]
    A.ENDPOINT_VECS[:] = snapshot["vectors"]
    A._INDEXED_FOR = snapshot["indexed_for"]


def _progress_controller(bar, status, stage: str, trace: dict[str, Any] | None = None):
    previous = {"percent": -1, "message": ""}

    def update(percent: int, message: str) -> None:
        percent = max(previous["percent"], min(100, int(percent)))
        bar.progress(percent, text=message)
        if message != previous["message"]:
            status.write(message)
            _log(_log_level_for(message), stage, message, progress=percent)
            if trace is not None:
                _add_span(trace, "progress", {
                    "stage": stage,
                    "percent": percent,
                    "message": message,
                })
        previous.update(percent=percent, message=message)

    return update


def _endpoint_label(endpoint: A.Endpoint) -> str:
    return f"{endpoint.method} {endpoint.path}"


def _credential_state_key(api_url: str, auth_scheme: str) -> str:
    """One session-only credential per API host and documented auth scheme."""
    host = urlparse(api_url).netloc.lower() or api_url.strip().lower()
    return f"credential::{host}::{auth_scheme}"


def _clear_session_credential(key: str) -> None:
    st.session_state[key] = ""


def _endpoint_url(spec: A.ApiSpec, endpoint: A.Endpoint) -> str:
    """Where this endpoint is really served; the spec's main URL when that can't be resolved."""
    try:
        return A.endpoint_base_url(endpoint.method, endpoint.path, spec.base_url) or ""
    except ValueError:
        return spec.base_url or ""


def _credential_for(spec: A.ApiSpec, url: str, auth_scheme: str) -> tuple[str, str]:
    """(credential, host it was entered for) for a call to `url`. Another host's credential is used
    only when the user approved that, and the approval stops working when it is cleared."""
    own = st.session_state.get(_credential_state_key(url, auth_scheme), "")
    host = urlparse(url).netloc.lower()
    if own:
        return own, host
    source = st.session_state.credential_approvals.get(f"{host}::{auth_scheme}", "")
    if source:
        return st.session_state.get(f"credential::{source}::{auth_scheme}", ""), source
    return "", host


def _approve_credential(host: str, auth_scheme: str, source: str) -> None:
    st.session_state.credential_approvals[f"{host}::{auth_scheme}"] = source
    _log("INFO", "credentials", f"User approved sending the {source} credential to {host}")


def _revoke_credential(host: str, auth_scheme: str) -> None:
    st.session_state.credential_approvals.pop(f"{host}::{auth_scheme}", None)


def _render_credential_offer(spec: A.ApiSpec, url: str, auth_scheme: str, namespace: str) -> None:
    """For an endpoint on another host: offer the main host's credential, never use it silently."""
    host, main = urlparse(url).netloc.lower(), urlparse(spec.base_url or "").netloc.lower()
    if not host or host == main:
        return
    credential, source = _credential_for(spec, url, auth_scheme)
    if credential and source != host:
        st.info(f"This endpoint is served from `{host}`. You approved using your `{source}` "
                "credential there.")
        st.button("Stop using it there", on_click=_revoke_credential, args=(host, auth_scheme),
                  key=_call_key(namespace, f"revoke::{host}::{auth_scheme}"))
    elif not credential:
        if st.session_state.get(f"credential::{main}::{auth_scheme}"):
            st.warning(f"This request goes to `{host}`, not `{main}`. Use your `{main}` credential there?")
            st.button(f"Use my {main} credential for {host}", on_click=_approve_credential,
                      args=(host, auth_scheme, main),
                      key=_call_key(namespace, f"approve::{host}::{auth_scheme}"))
            st.caption(f"Or save a separate one: choose `{host}` under **API host** in the sidebar.")


def _supported_auth_options(scheme_names: list[str]) -> list[dict[str, Any]]:
    return [
        option for option in A.credential_options(scheme_names)
        if option["supported"]
    ]


_LOGIN_METHODS = {
    "None": "", "Bearer token": "bearer", "Username and password (HTTP Basic)": "basic",
    "API key in a header": "header",
}


def _render_login_choice(spec: A.ApiSpec) -> None:
    """For a spec that documents no login. The user decides; nothing is guessed."""
    st.caption("This spec doesn't say how to log in. If your API needs a login, choose how to send it.")
    method = st.selectbox("Login method", list(_LOGIN_METHODS),
                          key=f"login_method::{st.session_state.source}")
    header = ""
    if _LOGIN_METHODS[method] == "header":
        header = st.text_input("Header name", placeholder="e.g. X-Api-Key",
                               key=f"login_header::{st.session_state.source}").strip()
        if not re.fullmatch(r"[A-Za-z0-9-]+", header):
            st.caption("Enter the header name from your API's documentation.")
            method = "None"
    kind = _LOGIN_METHODS[method]
    current = A.AUTH_SCHEMES.get(A.CHOSEN_SCHEME) or {}
    if (kind, header) != ((current.get("scheme") or "header") if current else "", current.get("param", "")):
        A.set_login_method(spec, kind, header)
        st.session_state.agent_runtime = _agent_snapshot()


def _set_address(spec: A.ApiSpec, key: str) -> None:
    """Use the address the user typed. Requests already prepared for the old one are dropped."""
    address = str(st.session_state[key]).strip().rstrip("/")
    if address and "://" not in address:
        address = "https://" + address
    if A.incomplete_address(address):
        st.toast("Enter the full address, such as https://your-company.example.com/api.")
        return
    spec.base_url = st.session_state[key] = address
    for name in list(st.session_state):
        if str(name).endswith("pending_call"):
            st.session_state[name] = None
    _log("INFO", "onboarding", f"API address set to {address}")


def _render_address(spec: A.ApiSpec) -> None:
    key = f"api_address::{st.session_state.source}"
    if key not in st.session_state:
        st.session_state[key] = spec.base_url or ""
    st.text_input("API address", key=key, on_change=_set_address, args=(spec, key),
                  help="Requests go here. Change it if your account has its own address, such as "
                       "https://your-company.example.com, or if you use a test server.")
    if A.incomplete_address(spec.base_url):
        st.warning("The spec doesn't give a complete address. Enter yours to make requests.")


def _render_credentials(spec: A.ApiSpec) -> None:
    """One line once a credential is saved. The label counts what is saved, not what is selected, so
    switching host or method inside doesn't fold it away."""
    names = {name for e in spec.endpoints for name in A.endpoint_auth_schemes(e.method, e.path)}
    saved = sum(bool(st.session_state.get(key)) for key in st.session_state
                if str(key).startswith("credential::") and str(key).rsplit("::", 1)[-1] in names)
    label = f"**Credentials** · ✅ {saved} saved" if saved else "**Credentials** · none saved"
    # Exploring needs no login, so this opens only once there is a request to send.
    sending = st.session_state.active_chat_call_id or st.session_state.get("workspace_tab") == "API Call"
    with st.expander(label, expanded=bool(sending) and not saved):
        _render_credential_manager(spec)


def _render_credential_manager(spec: A.ApiSpec) -> None:
    """Always-available, session-only credential controls shared by Chat and API Call."""
    if all(A.endpoint_auth_schemes(e.method, e.path) in ([], [A.CHOSEN_SCHEME]) for e in spec.endpoints):
        _render_login_choice(spec)
    scheme_names = list(dict.fromkeys(
        scheme
        for endpoint in spec.endpoints
        for scheme in A.endpoint_auth_schemes(endpoint.method, endpoint.path)
    ))
    urls = {urlparse(spec.base_url or "").netloc.lower(): spec.base_url}
    for endpoint in spec.endpoints:
        if A.endpoint_auth_schemes(endpoint.method, endpoint.path):
            url = _endpoint_url(spec, endpoint)
            urls.setdefault(urlparse(url).netloc.lower(), url)
    all_options = A.credential_options(scheme_names)
    supported = [option for option in all_options if option["supported"]]
    unsupported = [option for option in all_options if not option["supported"]]
    if not scheme_names:
        return
    if not supported:
        st.error("The documented authentication schemes are not supported by the call builder.")
        return

    main_host = next(iter(urls))
    target_url = spec.base_url
    if len(urls) > 1:
        chosen_host = st.selectbox(
            "API host", list(urls), key=f"credential_manager_host::{main_host}",
            help="This API serves some endpoints from other hosts. A credential is only sent to the "
                 "host you save it for, unless you approve another one.",
        )
        target_url = urls[chosen_host]

    labels = {
        f"{option['label']} — `{option['name']}`": option
        for option in supported
    }
    preferred_index = next(
        (
            index for index, option in enumerate(supported)
            if option["label"].startswith(("Personal access", "API key"))
        ),
        0,
    )
    selected_label = st.selectbox(
        "Authentication method",
        list(labels),
        index=preferred_index,
        key=f"credential_manager_scheme::{urlparse(spec.base_url).netloc}",
    )
    option = labels[selected_label]
    st.session_state.chosen_scheme = option["name"]
    credential_key = _credential_state_key(target_url, option["name"])
    # Only the shown field is a widget, and Streamlit drops a widget's value once it isn't drawn.
    # Re-assigning keeps the credentials saved for the other hosts and methods.
    for key in list(st.session_state):
        if str(key).startswith("credential::") and key != credential_key:
            st.session_state[key] = st.session_state[key]
    st.text_input(
        option["input_label"],
        type="password",
        help=option["help"],
        key=credential_key,
    )
    credential_host = urlparse(target_url).netloc or target_url
    if st.session_state.get(credential_key):
        st.caption(f"✅ Saved for `{credential_host}`.")
        st.button(
            "Clear credential",
            key=f"clear::{credential_key}",
            on_click=_clear_session_credential,
            args=(credential_key,),
            width="stretch",
        )
    elif _credential_for(spec, target_url, option["name"])[0]:
        source = _credential_for(spec, target_url, option["name"])[1]
        st.info(f"Using your `{source}` credential for `{credential_host}`, as you approved.")
        st.button("Stop using it there", key=f"revoke::{credential_key}",
                  on_click=_revoke_credential, args=(credential_host.lower(), option["name"]))
    else:
        st.caption("⚠️ No credential saved yet. Paste it above and press **Enter**.")
    st.caption("Stored in this browser session only. Never included in Chat, logs, or traces.")
    if option.get("authorization_url") or option.get("token_url"):
        with st.popover("Where this API issues tokens"):
            if option.get("authorization_url"):
                st.caption(f"Authorization endpoint: {option['authorization_url']}")
            if option.get("token_url"):
                st.caption(f"Token endpoint: {option['token_url']}")
    if unsupported:
        st.caption(
            "Unsupported schemes: "
            + ", ".join(option["label"] for option in unsupported)
        )


def _clear_remembered() -> None:
    st.session_state.remembered_calls = []


def _render_remembered() -> None:
    items = M.remembered_items(st.session_state.remembered_calls)
    with st.expander(f"Remembered from this session ({len(items)})"):
        if items:
            st.dataframe(
                [{"type": i["type"], "name": i["name"] or "(no name)", "id": i["id"],
                  "from": i["call"]} for i in items],
                width="stretch", hide_index=True,
            )
            st.button("Clear", key="clear_remembered", on_click=_clear_remembered)
        else:
            st.caption("Nothing yet. IDs from successful calls appear here.")
        st.caption(
            "Kept until you load another API, refresh the page or restart the app. Items deleted "
            "outside this app may still appear here."
        )
        st.caption("This list stays on this computer. The AI model isn't given it, but it can see an ID you "
                   "type in Chat, or one in a request it reviews.")


def _model_label() -> str:
    active = provider.PROVIDER_STATUS["active"]
    return (f"DeepSeek ({provider.PROVIDER_STATUS['model']}), an outside service"
            if active == "deepseek" else
            f"{provider.PROVIDER_STATUS['model']}, which runs on this computer")


def _endpoint_from_label(spec: A.ApiSpec, label: str) -> A.Endpoint:
    return next(endpoint for endpoint in spec.endpoints if _endpoint_label(endpoint) == label)


def _onboard(source: str) -> None:
    source = source.strip()
    if not source:
        st.sidebar.error("Enter a docs URL or a local JSON/YAML spec path.")
        return

    snapshot = _agent_snapshot()
    bar = st.sidebar.progress(0, text="Starting")
    status = st.sidebar.status("Onboarding API", expanded=True)
    trace = _start_trace("onboarding", {"source": source})
    progress = _progress_controller(bar, status, "onboarding", trace)
    _log("INFO", "onboarding", "Onboarding started", source=source)
    try:
        writer = _LogWriter("onboarding")
        with redirect_stdout(writer):
            spec = A.onboard(source, progress=progress)
        writer.flush()
        if not spec.endpoints:
            raise ValueError("No documented endpoints were found.")

        # Seed the same grounding evidence as the terminal flow. The real-call UI uses spec-derived
        # paths directly, but retaining this makes any future tool-agent handoff safe.
        A.DOC_CORPUS.append(spec.model_dump_json())
        st.session_state.spec = spec
        st.session_state.agent_runtime = _agent_snapshot()
        st.session_state.runtime_notice = ""
        st.session_state.source = source
        st.session_state.last_endpoint = None
        st.session_state.list_cursor = min(10, len(spec.endpoints))
        st.session_state.pending_call = None
        st.session_state.call_origin = "manual"
        st.session_state.pending_call_origin = "manual"
        st.session_state.last_call_result = None
        st.session_state.last_api_exchange = None
        st.session_state.pop("call_endpoint", None)
        for key in list(st.session_state):
            if str(key).startswith("chat_call::"):
                st.session_state.pop(key, None)
        st.session_state.active_chat_call_id = ""
        # A different API: nothing said or returned before applies to it.
        st.session_state.conversation = M.new_conversation()
        st.session_state.remembered_calls = []
        st.session_state.messages = [{
            "role": "assistant",
            "content": (
                f"Loaded **{len(spec.endpoints)} endpoints**. What do you want to do? Ask in your own words."
            ),
        }]
        status.update(label=f"Onboarded {len(spec.endpoints)} endpoints", state="complete")
        _log(
            "WARNING" if A.SPEC_PROVENANCE == "scraped" else "INFO",
            "onboarding",
            "Onboarding completed",
            endpoints=len(spec.endpoints),
            provenance=A.SPEC_PROVENANCE,
        )
        _finish_trace(
            trace,
            status="ok",
            output={
                "base_url": spec.base_url,
                "auth_method": spec.auth_method,
                "endpoints": len(spec.endpoints),
                "coverage": A.spec_coverage(spec),
            },
            provenance=A.SPEC_PROVENANCE,
        )
        st.session_state.waiting_question = None
        st.session_state.queued_question = ""
        if _can_go_in_address(source):
            st.query_params["api"] = source      # lets a refresh offer it again
        else:
            st.query_params.pop("api", None)
        _start_index(spec)
    except Exception as exc:
        _restore_agent(snapshot)
        status.update(label="Onboarding failed", state="error")
        bar.progress(100, text="Failed")
        _log("ERROR", "onboarding", str(exc))
        _finish_trace(trace, status="error", error=str(exc))
        st.sidebar.error(f"Onboarding failed: {exc}")


def _can_go_in_address(link: str) -> bool:
    """Only a plain web link is kept in the page address. One with a login or a query could hold a token."""
    try:
        parts = urlparse(link)
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and bool(parts.netloc) and "@" not in parts.netloc \
        and not parts.query and not parts.fragment


def _request_load(link: str) -> None:
    st.session_state.onboarding_source = link
    st.session_state.load_requested = True


def _ask_in_chat(text: str) -> None:
    st.session_state.queued_question = text


def _try_endpoint(label: str) -> None:
    st.session_state.call_endpoint = label
    st.session_state.workspace_tab = "API Call"
    _mark_call_selection_manual()


def _render_next_step(message: dict[str, Any], index: int) -> None:
    """One button that carries on from the newest answer, so nobody has to know what to type."""
    if message.get("fill_in"):
        st.button(f"Fill in {message['fill_in']}", key=f"fill_in::{index}", on_click=_ask_in_chat,
                  args=(f"call {message['fill_in']}",))
    elif message.get("next"):
        st.button("What can I do next?", key=f"next::{index}", on_click=_ask_in_chat, args=(message["next"],))


def _render_source() -> bool:
    """The link box and its button. True when the user asks to load it."""
    source = st.text_input(
        "Docs URL or local spec path",
        placeholder="https://example.com/openapi.yaml",
        key="onboarding_source",
        help="A documentation link, or the path of a JSON or YAML spec on this computer.",
    )
    return st.button("Load API", type="primary", width="stretch", disabled=not source.strip())


def _render_loaded_api(spec: A.ApiSpec) -> bool:
    """One line once an API is loaded. Opens by itself only when the address still needs the user."""
    host = urlparse(spec.base_url or "").netloc or "API"
    if A.SPEC_PROVENANCE == "scraped":
        st.warning("This result was extracted from prose, not parsed from a machine-readable spec.")
    with st.expander(f"**{host}** · {len(spec.endpoints)} endpoints",
                     expanded=A.incomplete_address(spec.base_url)):
        clicked = _render_source()
        _render_address(spec)
        if A.SPEC_PROVENANCE != "scraped":
            st.caption("Parsed from a machine-readable OpenAPI document.")
        st.code(A.spec_coverage(spec), language="text")
    return clicked


def _start_index(spec: A.ApiSpec) -> IndexJob:
    """Build the search index behind the page. The texts are read here because the thread must not use
    agent.py's globals, which another browser tab can replace at any time."""
    if st.session_state.index_job is not None:
        st.session_state.index_job.cancel()
    job = IndexJob(spec, [A._endpoint_text(e) for e in spec.endpoints], A.embedder.embed_documents)
    st.session_state.index_job = job
    _log("INFO", "search", "Preparing search in the background", endpoints=job.total)
    return job.start()


def _index_running() -> bool:
    job = st.session_state.index_job
    return job is not None and job.state == "running"


def _log_index_result() -> None:
    job = st.session_state.index_job
    if job is None or job.reported or job.state == "running":
        return
    job.reported = True
    if job.state == "ready":
        _log("INFO", "search", "Search is ready", endpoints=job.total, seconds=round(job.seconds, 1))
    elif job.state == "failed":
        _log("WARNING", "search", f"Search unavailable: {job.error}", seconds=round(job.seconds, 1))


def _ensure_index(spec: A.ApiSpec, resumed: dict[str, Any] | None) -> None:
    """Use the background index, or say why not. A question waits at most once: a resumed one never
    starts another attempt or waits again, so a broken search model can't cause a loop."""
    if A.endpoint_index_ready(spec):
        return
    job = st.session_state.index_job
    usable = job is not None and job.spec is spec and job.state != "cancelled"
    if not resumed and (not usable or (job.state == "failed" and not job.timed_out)):
        job, usable = _start_index(spec), True
    if usable and job.state == "ready":
        A.use_endpoint_index(spec, job.vectors)
        return
    if usable and job.state == "failed":
        raise job.error
    if resumed:
        raise UI.SearchSkipped("You chose not to wait for search, so I matched by keyword instead.")
    raise IndexPending


def _answer_without_waiting() -> None:
    if st.session_state.waiting_question:
        st.session_state.waiting_question["keyword"] = True


@st.fragment(run_every=1.0)
def _render_index_progress() -> None:
    """Redraws itself every second while the index is being built, without rerunning the page."""
    job = st.session_state.index_job
    if job is not None and job.state == "running":
        text = (f"Preparing search: {job.done} of {job.total} endpoints" if job.done
                else "Preparing search: starting the local search model, which can take a minute")
        st.progress(job.done / max(job.total, 1), text=f"{text} ({job.elapsed:.0f}s)")
    elif not st.session_state.index_drawn_by_page:
        # Ends the timer. Never done while the page itself is being drawn: that would cancel the click
        # that caused it.
        st.rerun()


def _render_index_status(place) -> None:
    job = st.session_state.index_job
    with place:
        if _index_running():
            if st.session_state.waiting_question:
                st.info("I'll answer as soon as search is ready. You can use the other tabs and the sidebar "
                        "while you wait.")
                st.button("Answer now with keyword matching", on_click=_answer_without_waiting)
            st.session_state.index_drawn_by_page = True
            try:
                _render_index_progress()
            finally:
                st.session_state.index_drawn_by_page = False
        elif job is not None and job.state == "failed":
            st.warning(UI.index_problem(job.error))


def _render_chat(spec: A.ApiSpec) -> None:
    st.caption(
        "Never paste a password or token here. Save it under **Credentials** in the sidebar."
    )
    # Keep the transcript in a container created BEFORE the input. When a new turn is submitted,
    # Streamlit can append its user/assistant bubbles to this earlier container, so the chat input
    # remains below every message instead of getting stranded between old and new turns.
    transcript = st.container()
    # A new question is coming, so the buttons of the last answer are no longer the next step.
    asking = st.session_state.queued_question or st.session_state.get("chat_box")
    newest = -1 if asking else len(st.session_state.messages) - 1
    with transcript:
        for index, message in enumerate(st.session_state.messages):
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                call_label = message.get("call_endpoint")
                call_id = message.get("call_id")
                if call_label and call_id:
                    try:
                        call_endpoint = _endpoint_from_label(spec, call_label)
                    except (StopIteration, ValueError):
                        st.warning(
                            "This saved call draft no longer exists in the onboarded API."
                        )
                    else:
                        with st.expander(
                            f"API request · {call_label}",
                            expanded=(
                                call_id
                                == st.session_state.get("active_chat_call_id")
                            ),
                        ):
                            _render_call_builder(
                                spec,
                                endpoint_override=call_endpoint,
                                namespace=f"chat_call::{call_id}",
                                origin="chat",
                                inline=True,
                                values=message.get("call_values"),
                                needs=message.get("call_needs"),
                            )
                if index == newest:
                    _render_next_step(message, index)

    starters = st.container()
    index_status = st.container()
    waiting = st.session_state.waiting_question
    hold = bool(waiting) and not waiting.get("keyword") and _index_running()
    typed = st.chat_input("What do you want to do?", key="chat_box", disabled=hold)
    if not hold:
        typed, st.session_state.queued_question = typed or st.session_state.queued_question, ""
    if not typed and not any(m["role"] == "user" for m in st.session_state.messages):
        for number, question in enumerate(UI.starter_questions(spec)):
            starters.button(question, key=f"starter::{number}", on_click=_ask_in_chat, args=(question,))
    if typed:
        _answer(spec, transcript, typed)
    elif waiting and not hold:
        st.session_state.waiting_question = None        # cleared first, so it can't be answered twice
        _answer(spec, transcript, waiting["text"], resumed=waiting)
    _render_index_status(index_status)


_ANSWERS_ABOUT_AN_ENDPOINT = {"discovery", "describe", "follow-up", "example"}


def _answer(spec: A.ApiSpec, transcript, typed: str, resumed: dict[str, Any] | None = None) -> None:
    """Answer one Chat message. `resumed` is a question that waited for search, already in the transcript."""
    user_text = redact_chat_text(typed, _session_secrets())
    removed = user_text != typed or bool(resumed and resumed["removed"])
    if not resumed:
        st.session_state.messages.append({"role": "user", "content": user_text})
        _log("INFO", "chat", "Question received", characters=len(user_text))
    trace = _start_trace(
        "chat_turn",
        {"message": user_text},
        source=st.session_state.source,
        focus=_endpoint_label(st.session_state.last_endpoint)
        if st.session_state.last_endpoint else "",
    )

    with transcript:
        if not resumed:
            with st.chat_message("user"):
                st.markdown(user_text)
        if removed:
            st.warning(
                "Something in that message looked like a credential, so it was removed before it "
                "was saved or sent to the AI model. Use the **Credentials** field instead."
            )
        with st.chat_message("assistant"):
            bar = st.progress(0, text="Reading the request")
            status = st.status("Working from the onboarded spec", expanded=True)
            progress = _progress_controller(bar, status, "chat", trace)
            try:
                writer = _LogWriter("chat")
                with redirect_stdout(writer):
                    reply = UI.answer_question(
                        spec,
                        user_text,
                        last_endpoint=st.session_state.last_endpoint,
                        last_api_exchange=st.session_state.last_api_exchange,
                        list_cursor=st.session_state.list_cursor,
                        memory=st.session_state.conversation,
                        remembered=st.session_state.remembered_calls,
                        progress=progress,
                        trace=lambda name, payload: _add_span(trace, name, payload),
                        ensure_index=lambda current: _ensure_index(current, resumed),
                    )
                writer.flush()
                M.remember_turn(
                    st.session_state.conversation, spec, user_text, reply.text, reply.focus)
                st.session_state.last_endpoint = reply.focus
                st.session_state.list_cursor = reply.list_cursor
                # The semantic index is module-global in agent.py. Save the updated runtime so a
                # Streamlit rerun or hot reload cannot retain the ApiSpec while silently losing its
                # schemas/auth/index—the exact state split that produced false "[no request body]".
                st.session_state.agent_runtime = _agent_snapshot()
                assistant_message = {"role": "assistant", "content": reply.text}
                if reply.route == "call" and reply.focus is not None:
                    call_id = uuid.uuid4().hex
                    assistant_message.update({
                        "kind": "call_request",
                        "call_id": call_id,
                        "call_endpoint": _endpoint_label(reply.focus),
                        "call_values": reply.values,
                        "call_needs": reply.needs,
                    })
                    st.session_state.active_chat_call_id = call_id
                elif (reply.focus is not None and reply.route in _ANSWERS_ABOUT_AN_ENDPOINT
                        and UI.recommends(reply.text, reply.focus, spec)):
                    # Only for an endpoint the answer names: when nothing fits, the focus is just a near miss.
                    assistant_message["fill_in"] = _endpoint_label(reply.focus)
                st.session_state.messages.append(assistant_message)
                status.update(label="Answer ready", state="complete", expanded=False)
                st.markdown(reply.text)
                if assistant_message.get("fill_in"):
                    _render_next_step(assistant_message, len(st.session_state.messages) - 1)
                level = ("WARNING" if "grounding check" in reply.text.lower()
                         or "[!]" in reply.text else "INFO")
                _log(level, "chat", "Answer completed", route=reply.route)
                _finish_trace(
                    trace,
                    status="ok",
                    output={"message": reply.text},
                    route=reply.route,
                    focus=_endpoint_label(reply.focus) if reply.focus else "",
                )
                if reply.route == "call" and reply.focus is not None:
                    st.rerun()
            except IndexPending:
                st.session_state.waiting_question = {"text": user_text, "removed": removed}
                _log("INFO", "chat", "Waiting for search to be ready")
                _finish_trace(trace, status="waiting", output={"message": "Waiting for search to be ready"})
                st.rerun()
            except Exception as exc:
                message = str(exc)
                status.update(label="Answer failed", state="error")
                st.error(message)
                M.remember_message(st.session_state.conversation, "user", user_text)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"Turn failed: {message}",
                })
                _log("ERROR", "chat", message)
                _finish_trace(trace, status="error", error=message)


def _render_explorer(spec: A.ApiSpec) -> None:
    st.subheader("Endpoint Explorer")
    search_col, method_col = st.columns([3, 1])
    search = search_col.text_input("Filter endpoints", placeholder="part of a path or description")
    methods = sorted({endpoint.method for endpoint in spec.endpoints})
    selected_methods = method_col.multiselect("Methods", methods)

    needle = search.lower().strip()
    filtered = [
        endpoint for endpoint in spec.endpoints
        if (not selected_methods or endpoint.method in selected_methods)
        and (not needle or needle in _endpoint_label(endpoint).lower()
             or needle in endpoint.description.lower())
    ]
    if not filtered:
        st.info("No endpoints match those filters.")
        return

    labels = [_endpoint_label(endpoint) for endpoint in filtered]
    selected = st.selectbox(f"{len(filtered)} endpoint(s)", labels, key="explorer_endpoint")
    endpoint = _endpoint_from_label(spec, selected)

    st.markdown(f"### `{endpoint.method} {endpoint.path}`")
    st.write(endpoint.description or "_No description in the spec._")
    st.button("Try this endpoint", type="primary", on_click=_try_endpoint, args=(selected,))

    info = A.ENDPOINT_SCHEMAS.get((endpoint.method, endpoint.path)) or {}
    left, middle, right = st.columns(3)
    left.metric("Parameters", len(A.endpoint_params(endpoint.method, endpoint.path)))
    middle.metric("OAuth scopes", len(A.endpoint_scopes(endpoint.method, endpoint.path)))
    right.metric("Deprecated", "Yes" if info.get("deprecated") else "No")

    auth = A.auth_instructions(endpoint.method, endpoint.path)
    if auth:
        st.info(f"Authentication: {auth}")
    elif A.endpoint_auth_schemes(endpoint.method, endpoint.path):
        st.info("The spec names an authentication scheme but provides no additional instructions.")
    else:
        st.caption("The spec documents no authentication requirement for this endpoint.")

    params = A.endpoint_params(endpoint.method, endpoint.path)
    if params:
        st.markdown("#### Parameters")
        rows = [{
            "name": param["name"],
            "location": param["in"],
            "type": param["type"],
            "required": param["required"],
            "description": param.get("desc", ""),
            "default": ("" if param.get("default") is None
                        else json.dumps(param.get("default"), ensure_ascii=False)),
            "example": ("" if param.get("example") is None
                        else json.dumps(param.get("example"), ensure_ascii=False)),
        } for param in params]
        st.dataframe(rows, width="stretch", hide_index=True)

    request_tab, response_tab, example_tab = st.tabs(
        ["Request schema", "Response schema", "Examples"]
    )
    with request_tab:
        tree = A.request_tree(endpoint.method, endpoint.path)
        st.code(tree or "No request body schema documented.", language="text")
    with response_tab:
        tree = A.response_tree(endpoint.method, endpoint.path)
        st.code(tree or "No response schema documented.", language="text")
    with example_tab:
        examples = A.endpoint_examples(endpoint.method, endpoint.path)
        if examples["request"] is not None:
            st.markdown("**Request**")
            st.json(examples["request"])
        if examples["response"] is not None:
            st.markdown("**Response**")
            st.json(examples["response"])
        if examples["request"] is None and examples["response"] is None:
            st.info("The spec contains no request or response schema to synthesize.")


def _mark_call_selection_manual() -> None:
    """A user-changed API Call selection starts a standalone, non-Chat request."""
    st.session_state.call_origin = "manual"
    st.session_state.pending_call_origin = "manual"
    st.session_state.pending_call = None
    st.session_state.last_call_result = None


def _call_key(namespace: str, name: str) -> str:
    """Keep standalone keys stable while isolating every inline Chat call."""
    return f"{namespace}::{name}" if namespace else name


def _param_key(namespace: str, endpoint: A.Endpoint, location: str, name: str) -> str:
    return _call_key(namespace, f"param::{endpoint.method}::{endpoint.path}::{location}::{name}")


def _body_key(namespace: str, endpoint: A.Endpoint) -> str:
    return _call_key(namespace, f"body_v2::{endpoint.method}::{endpoint.path}")


def _use_remembered(picker_key: str, field: dict[str, Any], target_key: str) -> None:
    """Put a chosen ID in the form, where the user sees it before preparing the request."""
    chosen = st.session_state.get(picker_key)
    if not chosen:
        return
    if field["location"] != "body":
        st.session_state[target_key] = chosen["value"]
        return
    try:
        body = json.loads(st.session_state.get(target_key) or "{}")
        if not isinstance(body, dict):
            raise ValueError
    except ValueError:
        st.toast("Fix the JSON body first, then choose the remembered item again.")
        return
    UI.set_body_field(body, field["name"], chosen["value"])
    st.session_state[target_key] = json.dumps(body, indent=2, ensure_ascii=False)


def _choose_number(given: dict[str, Any], value: Any, target_key: str) -> None:
    given["value"] = value              # the same dict as in the Chat message, so the choice is kept
    st.session_state["number_choice"] = {
        "value": value if given["location"] == "body" else UI.param_input_text(value)}
    _use_remembered("number_choice", given, target_key)


def _render_number_choices(endpoint: A.Endpoint, namespace: str, given: dict) -> None:
    """A number the docs may want in another unit. The user decides, next to what the docs say."""
    for item in given.values():
        if "suggest" not in item or item["value"] is not None:
            continue
        target = (_body_key(namespace, endpoint) if item["location"] == "body"
                  else _param_key(namespace, endpoint, item["location"], item["name"]))
        with st.container(border=True):
            st.markdown(f"`{item['name']}`: you said **{item['said']}**. The docs say: “{item['docs']}”")
            use, keep = st.columns(2)
            use.button(f"Use {item['suggest']}", key=_call_key(namespace, f"use::{item['name']}"), type="primary",
                       width="stretch", on_click=_choose_number, args=(item, item["suggest"], target))
            if item["typed"] is not None:
                keep.button(f"Keep {item['typed']}", key=_call_key(namespace, f"keep::{item['name']}"),
                            width="stretch", on_click=_choose_number, args=(item, item["typed"], target))


def _render_remembered_pickers(endpoint: A.Endpoint, namespace: str) -> None:
    offers = []
    for field in UI.call_fields(endpoint):
        items = M.matching_items(st.session_state.remembered_calls, endpoint, field)
        if items:
            offers.append((field, items))
    if not offers:
        return
    st.caption("Fill in an ID from an earlier call.")
    for field, items in offers:
        picker_key = _call_key(
            namespace,
            f"remembered::{endpoint.method}::{endpoint.path}::{field['location']}::{field['name']}")
        target_key = (_body_key(namespace, endpoint) if field["location"] == "body"
                      else _param_key(namespace, endpoint, field["location"], field["name"]))
        st.selectbox(
            f"Remembered for {field['name']}",
            items,
            index=None,
            placeholder="Choose an item",
            format_func=lambda i: f"{i['type']} · {i['name'] or 'no name'} · {i['value']}",
            key=picker_key,
            on_change=_use_remembered,
            args=(picker_key, field, target_key),
        )


def _render_ask_about_result(
    spec: A.ApiSpec, pending: UI.PreparedCall, raw_result: str, namespace: str
) -> None:
    """Send ONE successful result to the model, only when the user clicks."""
    label = _endpoint_label(pending.endpoint)
    question = st.text_input(
        "Your question about this result", placeholder="Which of these was changed last?",
        key=_call_key(namespace, f"result_question::{label}"),
    )
    clicked = st.button(
        "Ask AI about this result", key=_call_key(namespace, f"ask_result::{label}"),
        help="Until you click, the AI model knows only what kind of items came back and how many, plus any "
             "name you already typed in Chat. Credentials are removed first, and a long result is shortened.")
    st.caption(f"Sends this response and your request to {_model_label()}. It may contain account data.")
    if not clicked:
        return
    trace = _start_trace("ask_about_result", {"endpoint": label, "question": question},
                         source=st.session_state.source)
    try:
        with st.spinner("Reading the result"):
            answer = UI.ask_about_result(
                spec, pending, _session_safe_text(raw_result),
                redact_chat_text(question, _session_secrets()),
                trace=lambda name, payload: _add_span(trace, name, payload))
    except Exception as exc:
        _log("ERROR", "chat", f"Could not ask about the result: {exc}", endpoint=label)
        _finish_trace(trace, status="error", error=str(exc))
        st.error(f"Could not ask about this result: {exc}")
        return
    _add_chat_message("user", f"About the result of `{label}`: "
                              f"{question.strip() or 'What does it contain?'}")
    _add_chat_message("assistant", answer, kind="result_answer")
    st.session_state.last_endpoint = pending.endpoint
    M.remember_endpoint(st.session_state.conversation, pending.endpoint)
    _log("INFO", "chat", "User sent one API result to the model", endpoint=label)
    _finish_trace(trace, status="ok", output={"message": answer})
    st.toast("The answer was added to Chat.")
    st.rerun()


def _record_call(spec_endpoint: A.Endpoint, pending: UI.PreparedCall, result: str,
                 in_chat: bool) -> None:
    """Remember IDs from a success, or a short redacted note of a failure."""
    status = UI.parse_http_result(result)["status_code"]
    M.mark_sent(st.session_state.conversation)
    if status is not None and 200 <= status < 300:
        M.remember_success(st.session_state.remembered_calls, spec_endpoint, pending.url,
                           M.parsed_body(result))
        M.remember_result(st.session_state.conversation, spec_endpoint, M.parsed_body(result))
        reads = spec_endpoint.method.upper() in ("GET", "HEAD")
        M.finish_task(st.session_state.conversation, spec_endpoint if reads else None)
    else:
        M.remember_failure(st.session_state.conversation, _endpoint_label(spec_endpoint), status,
                           _session_safe_text(result.split("\nBody:", 1)[-1]), in_chat)


def _forget_items(items: list[dict[str, str]]) -> None:
    for item in items:
        M.forget(st.session_state.remembered_calls, item["id"], item["type"])


def _login_for(spec: A.ApiSpec, url: str, supported: list[dict[str, Any]]) -> dict[str, Any]:
    """Which documented login this request uses: the one selected under Credentials, unless only another
    one is saved."""
    saved = [o for o in supported if _credential_for(spec, url, o["name"])[0]]
    for options in (saved, supported):
        for option in options:
            if option["name"] == st.session_state.chosen_scheme:
                return option
        if options is saved and saved:
            return saved[0]
    return next((o for o in supported if o["label"].startswith(("Personal access", "API key"))), supported[0])


def _code_height(text: str) -> int | str:
    """Short text gets a box its own size; long text scrolls."""
    lines = sum(1 + len(line) // 90 for line in text.splitlines())
    return 500 if lines > 20 else "content"


def _render_call_builder(
    spec: A.ApiSpec,
    *,
    endpoint_override: A.Endpoint | None = None,
    namespace: str = "",
    origin: str = "manual",
    inline: bool = False,
    values: list[dict[str, Any]] | None = None,
    needs: list[dict[str, str]] | None = None,
) -> None:
    pending_key = _call_key(namespace, "pending_call")
    pending_origin_key = _call_key(namespace, "pending_call_origin")
    result_key = _call_key(namespace, "last_call_result")

    if not inline:
        st.subheader("API Call")
    if endpoint_override is not None:
        endpoint = endpoint_override
        selected = _endpoint_label(endpoint)
    else:
        labels = [_endpoint_label(endpoint) for endpoint in spec.endpoints]
        default = 0
        if (
            "call_endpoint" in st.session_state
            and st.session_state.call_endpoint in labels
        ):
            selected = st.selectbox(
                "Endpoint",
                labels,
                index=None,
                key="call_endpoint",
                on_change=_mark_call_selection_manual,
            )
        else:
            st.session_state.pop("call_endpoint", None)
            selected = st.selectbox(
                "Endpoint",
                labels,
                index=default,
                key="call_endpoint",
                on_change=_mark_call_selection_manual,
            )
        endpoint = _endpoint_from_label(spec, selected)
        st.caption(
            "Standalone API Call: results stay on this page, and nothing is sent until you confirm."
        )
    sent, result = st.session_state.get(pending_key), st.session_state.get(result_key)
    status = UI.parse_http_result(result)["status_code"] if result else None
    answered = result is not None and sent is not None and _endpoint_label(sent.endpoint) == selected
    worked = status is not None and 200 <= status < 300
    # The result comes first. In Chat the form folds even after a failure, because the suggested fix is the
    # next message; on the API Call tab there is none, so the form stays open to correct.
    result_place = st.container()
    with st.expander("Request · edit or send again") if answered and (worked or inline) else st.container():
        pending = _render_request(spec, endpoint, selected, namespace, origin, values, needs)
    if pending is not None and st.session_state.get(result_key):
        with result_place:
            _render_result(spec, pending, namespace)


def _render_request(spec: A.ApiSpec, endpoint: A.Endpoint, selected: str, namespace: str, origin: str,
                    values: list[dict[str, Any]] | None,
                    needs: list[dict[str, str]] | None = None) -> UI.PreparedCall | None:
    """The form, the preview and the send button. Returns the prepared request for this endpoint."""
    pending_key = _call_key(namespace, "pending_call")
    pending_origin_key = _call_key(namespace, "pending_call_origin")
    result_key = _call_key(namespace, "last_call_result")
    params = A.endpoint_params(endpoint.method, endpoint.path)
    info = A.ENDPOINT_SCHEMAS.get((endpoint.method, endpoint.path)) or {}
    if "param_any_of" not in info:
        # Upgrade a schema snapshot created before prose-only cross-parameter constraints were kept.
        info["param_any_of"] = A._parameter_any_of_groups(info.get("notes", ""), params)
    schemes = A.auth_choices(endpoint.method, endpoint.path)
    spec_auth = (spec.auth_method or "").strip()
    spec_requires_auth = spec_auth.lower() not in {
        "", "none", "none documented", "no auth", "not documented",
    }
    # `spec.auth_method` lists schemes available somewhere in the document; it does not mean every
    # operation requires them. A cleanly parsed operation with no schemes is public. Only treat the
    # placement as missing when the operation metadata itself is unavailable (for example, scraped
    # prose that mentions authentication but has no machine-readable security object).
    auth_metadata_missing = spec_requires_auth and not schemes and not info
    requires_auth = bool(schemes) or auth_metadata_missing
    auth_options = A.credential_options(schemes)
    supported_auth = [option for option in auth_options if option["supported"]]
    unsupported_auth = [option for option in auth_options if not option["supported"]]
    selected_auth: dict[str, Any] | None = None
    send_auth = True
    endpoint_url = _endpoint_url(spec, endpoint)
    given = {(v["location"], v["name"]): v for v in values or []}
    main_host = urlparse(spec.base_url or "").netloc.lower()
    offered = urlparse(endpoint_url).netloc.lower() != main_host and any(
        st.session_state.get(f"credential::{main_host}::{name}") for name in schemes)
    for auth_option in A.credential_options(
            A.endpoint_auth_schemes(endpoint.method, endpoint.path)):
        _render_credential_offer(spec, endpoint_url, auth_option["name"],
                                 _call_key(namespace, _endpoint_label(endpoint)))
    _render_remembered_pickers(endpoint, namespace)
    _render_number_choices(endpoint, namespace, given)

    with st.form(_call_key(namespace, "prepare_call_form"), border=False):
        about = st.popover("ℹ️ About this request")
        if requires_auth:
            if schemes:
                about.caption(A.auth_instructions(endpoint.method, endpoint.path))
                if supported_auth:
                    selected_auth = _login_for(spec, endpoint_url, supported_auth)
                    token_key = _credential_state_key(endpoint_url, selected_auth["name"])
                    # Preserve a credential already entered before storage became host-scoped.
                    legacy_token_key = (
                        f"credential::{endpoint.method}::{endpoint.path}::"
                        f"{selected_auth['name']}"
                    )
                    if (
                        token_key not in st.session_state
                        and st.session_state.get(legacy_token_key)
                    ):
                        st.session_state[token_key] = st.session_state[legacy_token_key]
                    needed = [selected_auth["name"], *A.auth_companions(
                        endpoint.method, endpoint.path, selected_auth["name"])]
                    absent = [option["label"] for option in A.credential_options(needed)
                              if not _credential_for(spec, endpoint_url, option["name"])[0]]
                    if len(needed) > 1:
                        st.info(f"This endpoint needs {len(needed)} credentials together. Add each one "
                                "in the sidebar by switching the **Authentication method** there.")
                    if absent and info.get("auth_optional"):
                        send_auth = False
                        st.info("Login is optional here. With no credential saved, the request is sent "
                                "without one.")
                    elif not absent:
                        st.caption(f"✅ {selected_auth['label']} saved. It is added only when sending.")
                    elif not offered:
                        host = urlparse(endpoint_url).netloc.lower()
                        elsewhere = host != urlparse(spec.base_url or "").netloc.lower()
                        st.warning(
                            f"Add your {selected_auth['label']} under **Credentials** in the sidebar before "
                            "sending." + (f" This request goes to `{host}`, so choose that under **API host**, "
                                          "or save your main one and I'll offer to use it."
                                          if elsewhere else "")
                            + (f" Missing: {', '.join(absent)}." if len(needed) > 1 else "")
                        )
                if unsupported_auth:
                    st.warning(
                        "Not available in this call builder: "
                        + ", ".join(option["label"] for option in unsupported_auth)
                    )
            else:
                st.error(
                    f"This API mentions authentication ({spec_auth}), but the endpoint does not "
                    "document a usable security scheme or credential placement. Request "
                    "preparation is disabled because guessing could send the credential incorrectly."
                )
        else:
            st.caption("The spec documents no authentication requirement for this endpoint.")

        if info.get("notes"):
            about.markdown(A.shorten_notes(info["notes"], 1_500, single=True))
        for group in info.get("param_any_of") or []:
            names = " or ".join(f"`{name}`" for name in group.get("names") or [])
            location = f" {group['in']}" if group.get("in") else ""
            st.warning(f"Required choice: provide at least one{location} parameter: {names}.")
        pointed = {k: v for k, v in given.items() if v.get("item")}
        if pointed:
            st.warning("**Please check this ID:** " + "; ".join(
                f"`{v['name']}` = `{v['value']}` ({v['item']})" for v in pointed.values())
                + ". I filled it in from an earlier result, because you referred to it.")
        if any(k not in pointed and not v.get("carried") and v["value"] is not None for k, v in given.items()):
            st.caption("Filled in from what you wrote: " + "; ".join(
                f"`{v['name']}` = {UI.param_input_text(v['value'])}"
                + (" (earlier message)" if v["earlier"] else "") for k, v in given.items() if k not in pointed and not v.get("carried") and v["value"] is not None))

        path_values: dict[str, str] = {}
        query_values: dict[str, str] = {}
        header_values: dict[str, str] = {}
        cookie_values: dict[str, str] = {}
        destinations = {
            "path": path_values,
            "query": query_values,
            "header": header_values,
            "cookie": cookie_values,
        }
        params_by_location_name = {
            (param.get("in"), param.get("name")): param for param in params
        }
        rendered_params: set[tuple[str, str]] = set()

        # A templated path is itself definitive evidence that the user must supply a value. Some
        # specs omit the matching parameter object, so never make the UI depend on that metadata.
        ordered_params: list[dict[str, Any]] = []
        path_names = re.findall(r"{([^}]+)}", A.url_path(endpoint.path))
        for name in dict.fromkeys(path_names):
            ordered_params.append(
                params_by_location_name.get(("path", name))
                or {
                    "name": name,
                    "in": "path",
                    "required": True,
                    "desc": f"Value for the {{{name}}} segment in the request URL.",
                }
            )
        ordered_params.extend(
            param for param in params
            if (param.get("in"), param.get("name")) not in {
                ("path", name) for name in path_names
            }
        )

        def render_param(param: dict[str, Any]) -> None:
            location = param["in"]
            if location not in destinations:
                return
            key = (location, param["name"])
            if key in rendered_params:
                return
            rendered_params.add(key)
            any_of = next(
                (
                    group for group in info.get("param_any_of") or []
                    if param["name"] in (group.get("names") or [])
                ),
                None,
            )
            if any_of:
                required = "required choice"
            else:
                required = "required" if param.get("required") or location == "path" else "optional"
            param_format = A.parameter_format(param)
            hint = param.get("desc") or f"{location} parameter, {required}"
            if param_format:
                hint += f" Expected format: {param_format}."
            if location == "query" and str(param.get("type") or "").startswith("array"):
                hint += " Separate multiple values with commas."
            if A.takes_object(param):
                hint += ' For several conditions, write JSON, such as {"gte": 100}.'
            # Only a documented default is a real value. A sample ("marker", "client_id") is shown as
            # a hint: prefilled, it was sent as if the user had chosen it.
            sample = UI.param_input_text(param.get("example"))
            # The starting value goes through session state, not `value=`, because the remembered-item
            # picker writes to the same key.
            param_key = _param_key(namespace, endpoint, location, param["name"])
            if param_key not in st.session_state:
                st.session_state[param_key] = UI.param_input_text(
                    given[key]["value"] if key in given else param.get("default"))
            value = st.text_input(
                f"{param['name']} · {location} · {required}"
                + (f" · {param_format}" if param_format else ""),
                placeholder=f"e.g. {sample}" if sample else None,
                help=hint,
                key=param_key,
            )
            destinations[location][param["name"]] = value

        def is_optional(param: dict[str, Any]) -> bool:
            """Folded away: not required, not one of a required choice, and not given in Chat."""
            return not (param.get("required") or param["in"] == "path"
                        or (param["in"], param["name"]) in given
                        or any(param["name"] in (group.get("names") or [])
                               for group in info.get("param_any_of") or []))

        for param in ordered_params:
            if not is_optional(param):
                render_param(param)

        body_text = ""
        uploads: dict[str, list[A.FilePart]] = {}
        if info.get("request") is not None:
            content_type = info.get("content_type") or A.JSON_TYPE
            mode = A.body_mode(content_type, info["request"])
            file_inputs = A.file_fields(info["request"])
            if mode == "raw":
                file_inputs = {"file": False}
            if not mode:
                st.error(f"This endpoint expects {content_type}, which the app can't send.")
            about.caption(f"The app sends the body as `{content_type}`.")
            other_fields = set(A._object_properties(info["request"])) - set(file_inputs)
            if mode == "json" or (mode in ("form", "multipart") and other_fields):
                body_key = _body_key(namespace, endpoint)
                starter = UI.request_body_example(endpoint, values, needs)
                if body_key not in st.session_state:
                    st.session_state[body_key] = json.dumps(
                        starter if starter is not None else {}, indent=2, ensure_ascii=False)
                blanks = UI.blank_fields(info["request"], starter)
                to_type = [name for name in blanks if name not in file_inputs]
                if to_type:
                    help_for = UI.blank_help(info["request"], to_type)
                    st.markdown("**To fill in**\n" + "".join(
                        f"\n- `{name}`" + (f": {UI.short_note(help_for[name])}" if help_for[name] else "")
                        for name in to_type))
                body_text = st.text_area(
                    "Request body (JSON)" + ("" if blanks or info.get("body_required") else " · optional"),
                    height=min(400, max(110, 26 * (st.session_state[body_key].count("\n") + 1) + 30)),
                    key=body_key,
                    help="Starts with the required fields only. **About this request** lists every field "
                         "you can add.",
                )
                if needs:
                    st.caption("Suggested fields you leave blank aren't sent.")
                notes = A.body_notes(info["request"])
                if notes:
                    about.markdown("**What each field means**")
                    # A list, not a table: table cells cut long notes off.
                    about.container(height=320).markdown("\n".join(
                        f"- **`{n['field']}`** ({'required' if n['required'] else 'optional'}) "
                        + (A.describe_field(n["note"], n["sample"], n["choices"]) or "*no note*")
                        for n in sorted(notes, key=lambda n: not n["required"])))
                    about.caption("From the API's own documentation.")
            if mode in ("multipart", "raw"):
                needed = set(A._object_required(info["request"]))
                for name, several in file_inputs.items():
                    picked = st.file_uploader(
                        ("Choose a file" if name == "file" else f"Choose a file for {name}") + " · "
                        + ("required" if name in needed or mode == "raw" else "optional"),
                        accept_multiple_files=several,
                        key=_call_key(
                            namespace, f"file::{endpoint.method}::{endpoint.path}::{name}"),
                    )
                    chosen = picked if several else [picked] if picked else []
                    uploads[name] = [
                        A.FilePart(f.name, f.getvalue(), f.type or "application/octet-stream")
                        for f in chosen or []
                    ]

        folded = [param for param in ordered_params
                  if is_optional(param) and param["in"] in destinations]
        if folded:
            with st.expander(f"Optional settings ({len(folded)})"):
                for param in folded:
                    render_param(param)

        prepared = st.form_submit_button(
            "Prepare request",
            type="primary",
            width="stretch",
            disabled=requires_auth and selected_auth is None,
        )

    if prepared:
        prepare_trace = _start_trace(
            "prepare_api_call",
            {
                "endpoint": _endpoint_label(endpoint),
                "path_values": path_values,
                "query_values": query_values,
                "header_values": header_values,
                "cookie_values": cookie_values,
                "body": redact_body_text(body_text),
                "files": {name: [p.label() for p in parts] for name, parts in uploads.items()},
            },
            source=st.session_state.source,
        )
        try:
            for param in ordered_params:
                if param["in"] == "query" and param["name"] in query_values:
                    query_values[param["name"]] = UI.parse_param_input(param, query_values[param["name"]])
            body = json.loads(body_text) if body_text.strip() else None
            optional = [n["name"] for n in needs or [] if n["name"] not in
                        UI.blank_fields(info.get("request") or {}, UI.request_body_example(endpoint))]
            undecided = [v for v in given.values() if "suggest" in v and v["value"] is None and UI.is_blank(
                body, v, {"path": path_values, "query": query_values, "header": header_values})]
            if undecided:
                raise ValueError("Choose a value for " + ", ".join(f"`{v['name']}`" for v in undecided) + " first.")
            body = UI.drop_blanks(body, optional)
            pending = UI.prepare_call(
                endpoint,
                spec.base_url,
                path_values=path_values,
                query_values=query_values,
                header_values=header_values,
                cookie_values=cookie_values,
                body=body,
                files=uploads,
                include_auth=True,
                auth_required=requires_auth and send_auth,
                auth_scheme=selected_auth["name"] if selected_auth else "",
            )
            st.session_state[pending_key] = pending
            st.session_state[pending_origin_key] = origin
            st.session_state[result_key] = None
            _log("INFO", "api_call", "Request prepared", endpoint=_endpoint_label(endpoint))
            _finish_trace(
                prepare_trace,
                status="ok",
                output={"masked_request_preview": pending.model_view()},
            )
        except Exception as exc:
            st.session_state[pending_key] = None
            _log("ERROR", "api_call", str(exc), endpoint=_endpoint_label(endpoint))
            _finish_trace(prepare_trace, status="error", error=str(exc))
            st.error(f"Could not prepare request: {exc}")

    pending: UI.PreparedCall | None = st.session_state.get(pending_key)
    if pending is None:
        return None
    if not hasattr(pending, "extra_auth"):
        st.session_state[pending_key] = None
        st.info("The call builder was updated. Prepare the request once more.")
        return None
    if _endpoint_label(pending.endpoint) != selected:
        st.info("The prepared request belongs to another endpoint. Prepare this endpoint to replace it.")
        return None

    st.markdown("**Check, then send**")
    st.code(pending.preview(), language="http")
    # Only for IDs still in the request: the user may have changed them.
    unchecked = [v for v in given.values() if v.get("item")
                 and re.search(rf"(?<!\w){re.escape(str(v['value']))}(?!\w)", pending.preview())]
    unnamed = UI.extension_warning(pending)
    if unnamed:
        st.warning(unnamed)
    numbers = [v for v in given.values() if v.get("docs") and v["value"] is not None
               and re.search(rf"(?<!\w){re.escape(str(v['value']))}(?!\w)", pending.preview())]
    if numbers:
        st.info("**Check the numbers.** " + " ".join(
            f"`{v['name']}` is `{v['value']}`. The docs say: “{v['docs']}”" for v in numbers))
    if unchecked:
        st.warning("**Check before sending:** " + "; ".join(
            f"`{v['name']}` is `{v['value']}`, the {v['item']}" for v in unchecked)
            + ". Is that the right one?")
    credential, credential_source = (
        _credential_for(spec, pending.url, pending.auth_scheme)
        if pending.auth_scheme else ("", "")
    )
    if credential and credential_source != pending.host.lower():
        st.info(f"Your `{credential_source}` credential will be sent to `{pending.host}`, as you "
                "approved.")
    extra = [_credential_for(spec, pending.url, name)[0] for name in pending.extra_auth]
    missing_credential = pending.needs_credential and not all([credential, *extra])
    if missing_credential:
        st.caption("⚠️ Save the credential first. Then you can send this.")

    # Reading changes nothing, so the preview and the button are enough.
    confirmed = endpoint.method.upper() in ("GET", "HEAD") or st.checkbox(
        "I understand this sends a real request to the API.",
        key=_call_key(
            namespace,
            f"confirm::{endpoint.method}::{endpoint.path}",
        ),
    )
    send = st.button(
        "Send real request",
        type="primary",
        disabled=not confirmed or missing_credential,
        width="stretch",
        key=_call_key(
            namespace,
            f"send::{endpoint.method}::{endpoint.path}",
        ),
    )
    if send:
        return_to_chat = st.session_state.get(pending_origin_key, origin) == "chat"
        call_trace = _start_trace(
            "execute_api_call",
            {
                "endpoint": _endpoint_label(endpoint),
                "masked_request_preview": pending.model_view(),
                "origin": "chat" if return_to_chat else "manual",
            },
            source=st.session_state.source,
        )
        bar = st.progress(15, text="Sending request")
        _add_span(call_trace, "http_request", {
            "method": pending.endpoint.method,
            "url": pending.model_view().splitlines()[0],
            "masked_preview": pending.model_view(),
        })
        started = time.perf_counter()
        chat_update = guidance = ""
        try:
            result = (UI.execute_call(pending, credential, extra) if extra
                      else UI.execute_call(pending, credential))
            st.session_state[result_key] = result
            safe_result = _session_safe_text(result)
            first_line = result.splitlines()[0] if result else "No result"
            request_succeeded = first_line.startswith("Status: 2")
            level = "INFO" if request_succeeded else "WARNING"
            _log(level, "api_call", first_line, endpoint=_endpoint_label(endpoint))
            _add_span(call_trace, "http_response", {
                "output": result,
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            })
            _record_call(endpoint, pending, result, return_to_chat)
            if return_to_chat:
                summary = UI.api_result_chat_message(pending, safe_result)
                if request_succeeded:
                    chat_update = summary
                else:
                    bar.progress(85, text="Agent is reviewing the API error")
                    try:
                        with st.spinner(
                            "Agent is reviewing the failed call and drafting a correction"
                        ):
                            guidance = UI.analyze_api_result(
                                spec,
                                pending,
                                safe_result,
                                trace=lambda name, payload: _add_span(
                                    call_trace, name, payload
                                ),
                            )
                        chat_update = (
                            f"{summary}\n\n{guidance}"
                        )
                    except Exception as review_exc:
                        chat_update = (
                            f"{summary}\n\nAutomatic correction guidance was unavailable: "
                            f"{review_exc}"
                        )
                        _add_span(call_trace, "api_error_review", {
                            "status": "fallback",
                            "error": str(review_exc),
                        })
                        _log(
                            "WARNING",
                            "api_call",
                            f"Automatic error review unavailable: {review_exc}",
                            endpoint=_endpoint_label(endpoint),
                        )
            st.session_state.last_api_exchange = {
                "endpoint": _endpoint_label(endpoint),
                "masked_request_preview": pending.model_view(),
                "response": safe_result,
                "status_code": UI.parse_http_result(result)["status_code"],
                "values": UI.sent_values(pending),
                "origin": "chat" if return_to_chat else "manual",
                "available_to_chat": return_to_chat,
                "timestamp": datetime.now().astimezone().isoformat(
                    timespec="milliseconds"
                ),
            }
            if return_to_chat:
                st.session_state.last_endpoint = endpoint
                M.remember_endpoint(st.session_state.conversation, endpoint)
                follow_up = ({"fill_in": _endpoint_label(UI.endpoint_to_use(guidance, endpoint, spec))}
                             if guidance else {"next": UI.next_question(endpoint)}
                             if request_succeeded and endpoint.method.upper() != "DELETE" else {})
                _add_chat_message("assistant", chat_update, kind="api_result", **follow_up)
            bar.progress(100, text="Request completed")
            trace_output = {"response": result}
            if chat_update:
                trace_output["chat_guidance"] = chat_update
            _finish_trace(
                call_trace,
                status="ok" if request_succeeded else "error",
                output=trace_output,
                error="" if request_succeeded else first_line,
            )
            if return_to_chat:
                _log(
                    "INFO",
                    "chat",
                    "API result added to Chat",
                    endpoint=_endpoint_label(endpoint),
                )
        except Exception as exc:
            bar.progress(100, text="Request failed")
            failure_result = f"Request failed: {exc}"
            st.session_state[result_key] = failure_result
            _record_call(endpoint, pending, failure_result, return_to_chat)
            _log("ERROR", "api_call", str(exc), endpoint=_endpoint_label(endpoint))
            _add_span(call_trace, "http_response", {
                "error": str(exc),
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            })
            if return_to_chat:
                chat_update = UI.api_result_chat_message(pending, failure_result)
            st.session_state.last_api_exchange = {
                "endpoint": _endpoint_label(endpoint),
                "masked_request_preview": pending.model_view(),
                "response": _session_safe_text(failure_result),
                "status_code": None,
                "values": UI.sent_values(pending),
                "origin": "chat" if return_to_chat else "manual",
                "available_to_chat": return_to_chat,
                "timestamp": datetime.now().astimezone().isoformat(
                    timespec="milliseconds"
                ),
            }
            if return_to_chat:
                st.session_state.last_endpoint = endpoint
                M.remember_endpoint(st.session_state.conversation, endpoint)
                _add_chat_message("assistant", chat_update, kind="api_result")
            _finish_trace(
                call_trace,
                status="error",
                output={"chat_guidance": chat_update} if chat_update else None,
                error=str(exc),
            )
            if return_to_chat:
                _log(
                    "INFO",
                    "chat",
                    "Request failure added to Chat",
                    endpoint=_endpoint_label(endpoint),
                )
        if return_to_chat:
            st.toast("API result and next-step guidance were added to Chat.")
        st.rerun()
    return pending


def _render_result(spec: A.ApiSpec, pending: UI.PreparedCall, namespace: str) -> None:
    raw_result = st.session_state[_call_key(namespace, "last_call_result")]
    parsed_result = UI.parse_http_result(raw_result)
    status_code = parsed_result["status_code"]
    if status_code is not None:
        status_label = f"HTTP {status_code}"
        if parsed_result["status_text"]:
            status_label += f" — {parsed_result['status_text']}"
        if 200 <= status_code < 300:
            st.success(status_label)
        else:
            st.error(status_label)
    if parsed_result["truncated"]:
        st.warning(
            "This result was captured with the older 500-character response limit, so its JSON "
            "is incomplete and cannot be prettified. Run the request once more to capture the "
            "full response."
        )

    pretty_tab, raw_tab = st.tabs(["Pretty response", "Raw response"])
    with pretty_tab:
        if parsed_result["is_json"]:
            pretty_body = json.dumps(
                parsed_result["json_body"],
                ensure_ascii=False,
                indent=2,
            )
            st.code(pretty_body, language="json", wrap_lines=True, height=_code_height(pretty_body))
        elif parsed_result["is_html"]:
            st.info(f"{A.HTML_NOTICE} Its source is in the **Raw response** tab.")
        else:
            st.code(
                parsed_result["body_text"] or "(empty response body)",
                language="text",
                wrap_lines=True,
                height=_code_height(parsed_result["body_text"]),
            )
    with raw_tab:
        st.code(raw_result, language="text", wrap_lines=True, height=_code_height(raw_result))

    succeeded = status_code is not None and 200 <= status_code < 300
    if succeeded and not parsed_result["is_html"] and parsed_result["body_text"].strip():
        _render_ask_about_result(spec, pending, raw_result, namespace)
    if status_code == 404:
        gone = M.items_used_in(st.session_state.remembered_calls, pending.url, pending.body)
        if gone:
            names = ", ".join(f"{i['type']} {i['name'] or i['id']}" for i in gone)
            st.warning(f"The API didn't find something this request used. It may have been "
                       f"deleted: {names}.")
            st.button("Remove from the remembered list", on_click=_forget_items, args=(gone,),
                      key=_call_key(namespace, f"forget::{_endpoint_label(pending.endpoint)}"))

    exchange = st.session_state.get("last_api_exchange") or {}
    manual_failure = (
        exchange.get("endpoint") == _endpoint_label(pending.endpoint)
        and exchange.get("origin") == "manual"
        and not exchange.get("available_to_chat", False)
        and (status_code is None or status_code >= 400)
    )
    if manual_failure:
        st.caption(
            "This request was prepared directly in API Call, so its result was not added "
            "to Chat."
        )
        if st.button(
            "Ask agent to diagnose this response",
            key=(
                f"diagnose::{pending.endpoint.method}::{pending.endpoint.path}::"
                f"{exchange.get('timestamp', '')}"
            ),
            width="stretch",
        ):
            diagnose_trace = _start_trace(
                "diagnose_api_call",
                {
                    "endpoint": _endpoint_label(pending.endpoint),
                    "masked_request_preview": pending.model_view(),
                    "response": _session_safe_text(raw_result),
                },
                source=st.session_state.source,
                origin="manual",
            )
            safe_result = _session_safe_text(raw_result)
            guidance = ""
            summary = UI.api_result_chat_message(pending, safe_result)
            try:
                with st.spinner(
                    "Agent is reviewing the failed call and drafting a correction"
                ):
                    guidance = UI.analyze_api_result(
                        spec,
                        pending,
                        safe_result,
                        trace=lambda name, payload: _add_span(
                            diagnose_trace,
                            name,
                            payload,
                        ),
                    )
                chat_update = (
                    f"{summary}\n\n{guidance}"
                )
                _finish_trace(
                    diagnose_trace,
                    status="ok",
                    output={"chat_guidance": chat_update},
                )
            except Exception as review_exc:
                chat_update = (
                    f"{summary}\n\nAutomatic correction guidance was unavailable: "
                    f"{review_exc}"
                )
                _finish_trace(
                    diagnose_trace,
                    status="error",
                    output={"chat_guidance": chat_update},
                    error=str(review_exc),
                )
                _log(
                    "WARNING",
                    "api_call",
                    f"Manual error review unavailable: {review_exc}",
                    endpoint=_endpoint_label(pending.endpoint),
                )
            _add_chat_message("assistant", chat_update, kind="api_result",
                              fill_in=_endpoint_label(UI.endpoint_to_use(guidance, pending.endpoint, spec)))
            M.remember_endpoint(st.session_state.conversation, pending.endpoint)
            for failure in st.session_state.conversation["failures"]:
                if failure["endpoint"] == _endpoint_label(pending.endpoint):
                    failure["available"] = True      # the user chose to share this one
                    break
            st.session_state.last_endpoint = pending.endpoint
            st.session_state.last_api_exchange["available_to_chat"] = True
            st.session_state.last_api_exchange["origin"] = "manual_promoted"
            _log(
                "INFO",
                "chat",
                "Manual API result added to Chat for diagnosis",
                endpoint=_endpoint_label(pending.endpoint),
            )
            st.toast("The response and correction guidance were added to Chat.")
            st.rerun()


def _transcript_markdown() -> str:
    lines = ["# SaaS API Onboarding Agent transcript", ""]
    for message in st.session_state.messages:
        role = "User" if message["role"] == "user" else "Assistant"
        lines += [f"## {role}", "", _session_safe_text(message["content"]), ""]
    return "\n".join(lines)


def _public_trace(trace: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in trace.items() if not key.startswith("_")}


def _debug_bundle() -> dict[str, Any]:
    spec: A.ApiSpec | None = st.session_state.spec
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "runtime": {
            "python": platform.python_version(),
            "streamlit": st.__version__,
            "platform": platform.platform(),
        },
        "session": {
            "source": _session_safe_text(st.session_state.source),
            "provenance": A.SPEC_PROVENANCE,
            "endpoint_count": len(spec.endpoints) if spec else 0,
            "base_url": spec.base_url if spec else "",
            "coverage": A.spec_coverage(spec) if spec else "",
        },
        "transcript_markdown": _transcript_markdown(),
        "traces": [_public_trace(trace) for trace in st.session_state.traces],
        "event_log": st.session_state.logs,
    }


def _trace_category(trace: dict[str, Any]) -> str:
    return {
        "onboarding": "Onboarding",
        "chat_turn": "Chat",
        "prepare_api_call": "API calls",
        "execute_api_call": "API calls",
        "diagnose_api_call": "Chat",
        "ask_about_result": "Chat",
    }.get(trace.get("name", ""), "Other")


def _trace_label(trace: dict[str, Any]) -> str:
    """A collapsed trace label that identifies the operation without exposing credentials."""
    status = trace.get("status", "running").upper()
    duration = trace.get("duration_ms", 0)
    trace_id = trace.get("trace_id", "")[:8]
    name = trace.get("name", "")
    trace_input = trace.get("input") or {}

    if name in {"prepare_api_call", "execute_api_call"}:
        endpoint = trace_input.get("endpoint") or "API request"
        preview = (
            trace_input.get("masked_request_preview")
            or (trace.get("output") or {}).get("masked_request_preview")
            or ""
        )
        request_line = preview.splitlines()[0] if preview else ""
        query_names = []
        if request_line and " " in request_line:
            request_url = request_line.split(" ", 1)[1]
            query_names = list(dict.fromkeys(name for name, _ in parse_qsl(
                urlparse(request_url).query,
                keep_blank_values=True,
            )))
        query_note = (
            f" · query: {', '.join(query_names[:4])}"
            + ("…" if len(query_names) > 4 else "")
            if query_names else ""
        )
        http_note = ""
        response = ((trace.get("output") or {}).get("response") or "")
        parsed_response = UI.parse_http_result(response) if response else {}
        if parsed_response.get("status_code") is not None:
            http_note = f" · HTTP {parsed_response['status_code']}"
        action = "API call" if name == "execute_api_call" else "API prepared"
        return (
            f"{status} · {action} · {endpoint}{query_note}{http_note} · "
            f"{duration} ms · {trace_id}"
        )

    return (
        f"{status} · {_trace_category(trace)} · {name} · "
        f"{duration} ms · {trace_id}"
    )


def _render_logs() -> None:
    st.subheader("Debug & Traces")
    st.markdown(
        """
        - **Chat transcript** — only the visible user/assistant conversation.
        - **Detailed traces** — every high-level action: onboarding, chat routing/LLM spans, request
          preparation, and HTTP calls.
        - **Event log** — a short INFO/WARNING/ERROR timeline. An error appears here *and* in its
          detailed trace intentionally: the log locates it; the trace explains it.
        """
    )
    st.warning(
        "Debug traces contain complete chat input/output, model prompts, retrieved candidates, "
        "timings, and API response text. Credentials are redacted, but API data may contain personal "
        "information. Review the bundle before sharing it."
    )
    bundle = json.dumps(_debug_bundle(), ensure_ascii=False, indent=2)
    st.download_button(
        "Download complete debug bundle",
        data=bundle,
        file_name="saas-onboarding-debug-bundle.json",
        mime="application/json",
        type="primary",
    )

    transcript_tab, traces_tab, operations_tab = st.tabs(
        ["Chat transcript", "Detailed traces", "Event log"]
    )
    with transcript_tab:
        transcript = _transcript_markdown()
        st.caption("Use the copy icon in the top-right of this block, or download the Markdown file.")
        st.code(transcript, language="markdown")
        st.download_button(
            "Download transcript",
            data=transcript,
            file_name="saas-onboarding-transcript.md",
            mime="text/markdown",
        )

    with traces_tab:
        st.caption(
            "Traces are not API-call-only. Filter to one action, then use the copy icon in its JSON "
            "block or download that trace alone."
        )
        categories = ["Onboarding", "Chat", "API calls", "Other"]
        selected_categories = st.multiselect(
            "Trace types",
            categories,
            default=categories,
            key="trace_type_filter",
        )
        shown_traces = [
            trace for trace in st.session_state.traces
            if not selected_categories or _trace_category(trace) in selected_categories
        ]
        left, middle, right = st.columns(3)
        left.metric("Traces", len(shown_traces))
        middle.metric(
            "Spans",
            sum(len(trace.get("spans", [])) for trace in shown_traces),
        )
        right.metric(
            "Errors",
            sum(trace.get("status") == "error" for trace in shown_traces),
        )
        filtered_trace_json = json.dumps(
            [_public_trace(trace) for trace in shown_traces],
            ensure_ascii=False,
            indent=2,
        )
        st.download_button(
            "Download filtered traces only",
            data=filtered_trace_json,
            file_name="saas-onboarding-filtered-traces.json",
            mime="application/json",
        )
        if st.button("Clear traces"):
            st.session_state.traces = []
            st.rerun()
        if not shown_traces:
            st.info("No traces yet. Onboard an API or submit a chat turn.")
        for trace in reversed(shown_traces):
            with st.expander(_trace_label(trace)):
                trace_json = json.dumps(_public_trace(trace), ensure_ascii=False, indent=2)
                input_tab, output_tab, full_trace_tab = st.tabs(
                    ["Input", "Output", "Complete trace"]
                )
                with input_tab:
                    trace_input = trace.get("input")
                    masked_preview = (
                        trace_input.get("masked_request_preview")
                        if isinstance(trace_input, dict) else ""
                    )
                    if masked_preview:
                        st.code(masked_preview, language="http", wrap_lines=True)
                    else:
                        st.code(
                            json.dumps(trace_input, ensure_ascii=False, indent=2),
                            language="json",
                            wrap_lines=True,
                        )
                with output_tab:
                    st.code(
                        json.dumps(trace.get("output"), ensure_ascii=False, indent=2),
                        language="json",
                        wrap_lines=True,
                    )
                with full_trace_tab:
                    st.caption("Use the copy icon in the top-right of this block.")
                    st.code(trace_json, language="json", wrap_lines=True)
                st.download_button(
                    "Download this trace",
                    data=trace_json,
                    file_name=f"trace-{trace['name']}-{trace['trace_id'][:8]}.json",
                    mime="application/json",
                    key=f"download_trace_{trace['trace_id']}",
                )

    with operations_tab:
        st.caption(
            "Successful activity is INFO; fallbacks, grounding warnings, and non-2xx calls are "
            "WARNING; failed operations are ERROR."
        )
        actions, filters = st.columns([1, 3])
        levels = sorted({record["level"] for record in st.session_state.logs})
        selected_levels = filters.multiselect("Levels", levels, default=levels)
        shown = [
            record for record in st.session_state.logs
            if not selected_levels or record["level"] in selected_levels
        ]
        if actions.button("Clear event log"):
            st.session_state.logs = []
            st.rerun()

        if shown:
            rows = [{
                "time": record["time"],
                "level": record["level"],
                "stage": record["stage"],
                "message": record["message"],
            } for record in reversed(shown)]
            st.dataframe(rows, width="stretch", hide_index=True)
            jsonl = "\n".join(json.dumps(record, ensure_ascii=False) for record in shown)
            st.download_button(
                "Download event log",
                data=jsonl,
                file_name="saas-onboarding-ui-logs.jsonl",
                mime="application/x-ndjson",
            )
        else:
            st.info("No operational log events yet.")


_init_state()
protect(_session_secrets())      # checked again in front of every model call

# Confirm the LLM backend ONCE per browser session (a rerun happens on every interaction, and
# probing each time would bill an API call per click). A fallback to the local 7B model is logged
# as WARNING and shown in the sidebar for the rest of the session: unannounced, it would keep
# answering in the same authoritative voice at a fraction of the capability.
if not st.session_state.provider_checked:
    st.session_state.provider_checked = True
    try:
        provider_status = A.verify_provider()
        _log(
            "WARNING" if provider_status["fell_back"] else "INFO",
            "provider",
            provider.status_line(),
            requested=provider_status["requested"],
            active=provider_status["active"],
            model=provider_status["model"],
            reason=provider_status["reason"] or "-",
        )
    except Exception as exc:  # never let a backend check replace the app with a traceback
        _log("ERROR", "provider", f"Provider check failed: {type(exc).__name__}: {exc}")

if st.session_state.spec is not None:
    if st.session_state.agent_runtime is not None:
        _restore_agent(st.session_state.agent_runtime)
    elif len(A.ENDPOINT_SCHEMAS) == len(st.session_state.spec.endpoints):
        # Upgrade an already-open session created before runtime snapshots existed.
        st.session_state.agent_runtime = _agent_snapshot()
    else:
        # Never render a half-alive spec: endpoint names without schemas/auth produced confident
        # "[no request body]" falsehoods. Keep the source/transcript, but require one clean onboard.
        st.session_state.spec = None
        st.session_state.last_endpoint = None
        st.session_state.runtime_notice = (
            "The previous UI session did not contain a complete schema snapshot. "
            "Onboard the source once more before asking API questions."
        )
        _log("WARNING", "runtime", st.session_state.runtime_notice)
_log_index_result()


def _render_model_status(badge, notice) -> None:
    with badge.container():
        if provider.PROVIDER_STATUS["fell_back"]:
            st.warning("**Model fallback in effect**\n\n" + provider.PROVIDER_STATUS["reason"])
        else:
            st.caption(provider.status_line())
    with notice.container():
        local = provider.PROVIDER_STATUS["active"] != "deepseek"
        if local:
            st.caption("The AI model runs locally with Ollama, so what it reads stays on this computer.")
        else:
            st.caption("Your chat, the API docs and requests that fail may be sent to DeepSeek, an outside "
                       "service. Saved credentials never are.")
        with st.popover("What the AI model can see"):
            st.markdown(UI.PRIVACY_DETAILS)


with st.sidebar:
    st.title("🔌 Setup")
    model_badge = st.empty()
    loaded = st.session_state.spec
    clicked = _render_loaded_api(loaded) if loaded else _render_source()
    if clicked or st.session_state.load_requested:
        st.session_state.load_requested = False         # cleared first, so a failure isn't repeated
        _onboard(st.session_state.onboarding_source)
        if st.session_state.spec is not loaded:
            st.rerun()          # redraw the sidebar for the new API
    if loaded:
        _render_credentials(loaded)
        # Filled at the end of the run, so it includes the call that was just made.
        remembered_slot = st.container()
    st.divider()
    privacy_notice = st.empty()
_render_model_status(model_badge, privacy_notice)
model_at_start = provider.PROVIDER_STATUS["active"]

if st.session_state.spec is None:
    st.title("SaaS API Onboarding Agent")
    st.write("Understand a new API and make your first real call, without digging through the docs.")
    if st.session_state.runtime_notice:
        st.warning(st.session_state.runtime_notice)
    st.info("Paste a link to an API's docs in the sidebar to begin.")
    last = st.query_params.get("api", "")
    if last and _can_go_in_address(last):       # a click, not automatic: anyone can write a link to this page
        st.button("Load your last API again", type="primary", on_click=_request_load, args=(last,))
        st.text(last)
    st.markdown(
        """
        **How it works**

        1. Paste a docs link or an OpenAPI file path.
        2. Ask what you want to do, in plain English.
        3. Check the request, then send it.
        """
    )
    # Before an API is loaded there are no tabs, so a failed load needs its details here.
    if any(trace["status"] == "error" for trace in st.session_state.traces):
        with st.expander("See what went wrong"):
            _render_logs()
else:
    spec = st.session_state.spec
    st.header("SaaS API Onboarding Agent")
    st.markdown(f"Loaded: **{urlparse(spec.base_url or '').netloc or 'your API'}**. Ask a question in plain "
                "English, explore its endpoints, or send a real request.")
    workspace_tabs = ["Chat", "Endpoint Explorer", "API Call", "Debug & Traces"]
    chat_tab, explorer_tab, call_tab, logs_tab = st.tabs(
        workspace_tabs,
        key="workspace_tab",
        on_change="rerun",
    )
    with chat_tab:
        _render_chat(spec)
    with explorer_tab:
        _render_explorer(spec)
    with call_tab:
        _render_call_builder(spec)
    with logs_tab:
        _render_logs()
    with remembered_slot:
        _render_remembered()

# The model can change in the middle of a turn. Correct the sidebar in the same run.
if provider.PROVIDER_STATUS["active"] != model_at_start:
    _log("WARNING", "provider", provider.status_line(), reason=provider.PROVIDER_STATUS["reason"])
    _render_model_status(model_badge, privacy_notice)
