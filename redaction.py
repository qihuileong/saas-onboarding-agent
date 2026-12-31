"""Credential redaction shared by the terminal, the browser UI, logs, traces and model prompts.

Best effort by design: credential fields are never logged or prompted at all. This catches what
arrives some other way, such as a token echoed by an API or pasted into Chat by mistake.
"""
from __future__ import annotations

import base64
import json
import re
import threading
from typing import Any, Iterable
from urllib.parse import quote

REDACTED = "<redacted>"
_MASKED = r"<(?:redacted|credential)>"
_LABELS = (r"authorization|api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret"
           r"|password|passwd|token")
_SECRET_KEY_RE = re.compile(
    r"(?i)(?:^|[_-])(?:authorization|api[_-]?key|token|secret|password|passwd|credentials?)$"
    r"|(?:Token|Secret|Password|ApiKey)$|^apikey$"
)

# Recognisable on their own, with no label in front. Anchored on a vendor prefix (or a JWT's shape)
# so ordinary words can't match.
_BARE_KEYS = (
    (re.compile(r"\b((?:sk|pk|rk)[_-](?:test|live|org)?[_-]?)[A-Za-z0-9]{12,}"), r"\1" + REDACTED),
    (re.compile(r"\b(gh[pousr]_|github_pat_|xox[abposr]-)[A-Za-z0-9_-]{10,}"), r"\1" + REDACTED),
    (re.compile(r"\bAKIA[A-Z0-9]{16}\b"), REDACTED),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*"), REDACTED),
)

# Words that follow "token is ..." in an ordinary question rather than being the secret itself.
_NOT_A_SECRET = {
    "a", "an", "the", "not", "required", "needed", "optional", "used", "valid", "invalid", "wrong",
    "expired", "missing", "in", "for", "sent", "set", "stored", "passed", "correct", "incorrect",
    "being", "it", "that", "this", "to", "from", "my", "your", "there", "where", "what", "generated",
}


# "Next page" markers are named like credentials but aren't: hiding them breaks paging.
_PAGING_KEY_RE = re.compile(r"(?i)(?:page|next|prev|previous|continuation|sync|cursor|truncated)[_-]?token$")
_NOT_PAGING = "".join(f"(?<!{word}{joint})" for word in
                      ("page", "next", "prev", "previous", "continuation", "sync", "cursor")
                      for joint in ("", "_", "-"))


def mask_placeholders(value: Any) -> str:
    return re.sub(r"(?i)(?:\{\{|%7B%7B)TOKEN\d*(?:\}\}|%7D%7D)", "<credential>", str(value))


def is_secret_name(name: str) -> bool:
    """True for field names that hold a credential (`client_secret`, `accessToken`)."""
    return bool(_SECRET_KEY_RE.search(name or "")) and not _PAGING_KEY_RE.search(name or "")


def redact_log_text(value: Any) -> str:
    text = mask_placeholders(value)
    text = re.sub(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/\-=]+", r"\1 " + REDACTED, text)
    # Other login types appear only after an Authorization label; "token" is also an ordinary word.
    text = re.sub(
        r"(?i)(authorization[\"']?\s*[:=]\s*[\"']?(?:token|digest|apikey)\s+)[^\"'\r\n}]+",
        r"\1" + REDACTED, text)
    # The login type stays readable: `Bearer <credential>` is already masked, so leave it alone.
    text = re.sub(
        rf"(?i){_NOT_PAGING}({_LABELS})([\"']?\s*[:=]\s*[\"']?)"
        rf"(?!(?:Bearer|Basic|Token|Digest|ApiKey)\s+{_MASKED}|{_MASKED})([^,\s}}\"']+)",
        r"\1\2" + REDACTED, text)
    for pattern, replacement in _BARE_KEYS:
        text = pattern.sub(replacement, text)
    return text


def redact_chat_text(value: Any, secrets: Iterable[str] = ()) -> str:
    """Redact a Chat message, where people write "my token is abc123" rather than `token=abc123`."""
    text = str(value)
    for secret in sorted((s for s in secrets if s), key=len, reverse=True):
        text = text.replace(secret, REDACTED)
    text = redact_log_text(text)

    def spoken(match: re.Match) -> str:
        label, joiner, candidate = match.group(1), match.group(2), match.group(3)
        bare = candidate.strip("\"'`.,;:!?()")
        if not bare or bare.lower() in _NOT_A_SECRET or bare.startswith("<"):
            return match.group(0)
        linked = bool(re.search(r"\b(?:is|was)\b|[:=]", joiner))
        looks_secret = (
            (linked and (any(c.isdigit() for c in bare) or len(bare) >= 20
                         or label.lower().startswith(("pass", "secret"))))
            or (len(bare) >= 16 and any(c.isdigit() for c in bare) and "/" not in bare)
        )
        return f"{label}{joiner}{REDACTED}" if looks_secret else match.group(0)

    return re.sub(
        r"(?i)\b(password|passwd|passcode|secret|api[ _-]?key|token|credentials?)"
        r"(\s*(?:\bis\b|\bwas\b|[:=])\s*|\s+)(\S+)",
        spoken, text)


def _redact_all(value: Any) -> Any:
    """Everything under a secret's name, whatever its shape. Blanks stay, so a missing one is visible."""
    if isinstance(value, dict):
        return {key: _redact_all(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_all(item) for item in value]
    return value if value in (None, "") else REDACTED


def redact_url(url: str) -> str:
    """Hide the values of secret-named query parameters; the rest stays readable."""
    base, mark, query = url.partition("?")
    if not mark:
        return url
    pairs = []
    for pair in query.split("&"):
        name = pair.split("=", 1)[0]
        pairs.append(f"{name}={REDACTED}" if "=" in pair and is_secret_name(name)
                     and "<credential>" not in pair else pair)
    return f"{base}?{'&'.join(pairs)}"


# --- the last check in front of every model call ------------------------------------------------

_known = threading.local()      # each browser session runs in its own thread


def protect(secrets: Iterable[str]) -> None:
    """Name the credentials held right now, so `scrub` can remove them from any prompt."""
    forms: set[str] = set()
    for secret in (str(s) for s in secrets if s):
        forms |= {secret, quote(secret, safe=""), json.dumps(secret)[1:-1],
                  base64.b64encode(secret.encode("utf-8")).decode("ascii")}
        password = secret.partition(":")[2]         # HTTP Basic: the password alone is a secret too
        if len(password) >= 6:
            forms.add(password)
    _known.forms = sorted(forms, key=len, reverse=True)


def scrub(text: str) -> str:
    """Remove every known credential, in any form it may take. Doesn't depend on how the prompt was built."""
    for form in getattr(_known, "forms", ()):
        text = text.replace(form, REDACTED)
    return text


def redact_json(value: Any) -> Any:
    """Redact by field name as well as by shape, so a secret containing spaces is still removed."""
    if isinstance(value, dict):
        return {key: _redact_all(item) if is_secret_name(str(key)) else redact_json(item)
                for key, item in value.items()}
    if isinstance(value, list):
        return [redact_json(item) for item in value]
    return redact_log_text(value) if isinstance(value, str) else value


def redact_body_text(text: str) -> str:
    """Redact an API response body: by structure when it is JSON, by shape otherwise."""
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return redact_log_text(text)
    return json.dumps(redact_json(parsed), ensure_ascii=False, indent=2)
