"""Slot extraction (month) and the client for the HR system.
MOCK_URL empty (the release default): the mock HR service runs inside this process, so nothing else is deployed.
MOCK_URL set (for example http://127.0.0.1:8100): call a separately started mock, as in Phase 2."""
import datetime as dt
import difflib
import logging
import os
import re

log = logging.getLogger("cortexhr")
MOCK_URL = os.getenv("MOCK_URL", "")
TODAY = dt.date(2026, 10, 1)            # "today" in the mock world; the data runs to Sep 2026

NAMES = ["january", "february", "march", "april", "may", "june",
         "july", "august", "september", "october", "november", "december"]
SHORT = {n[:3]: i + 1 for i, n in enumerate(NAMES)}
SHORT["sept"] = 9


def _ym(year, month):
    return f"{year:04d}-{month:02d}"


def _shift(today, delta):
    idx = today.year * 12 + (today.month - 1) + delta
    return _ym(idx // 12, idx % 12 + 1)


def _recent(month, today):
    """A bare month name means its most recent occurrence up to today."""
    return _ym(today.year if month <= today.month else today.year - 1, month)


def extract_month(text, today=TODAY):
    """Returns 'YYYY-MM' or None. Understands 2026-03, 'March', 'last month', and typos like 'febuary'."""
    t = text.lower()
    m = re.search(r"\b(20\d{2})-(0[1-9]|1[0-2])\b", t)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    if re.search(r"\b(last|previous) month\b", t):
        return _shift(today, -1)
    if re.search(r"\b(this|current) month\b", t):
        return _shift(today, 0)
    if re.search(r"\b(the )?month before( that| last)?\b", t):
        return None
    for tok in re.findall(r"[a-z]+", t):
        if tok == "may":
            nxt = re.search(r"\bmay\s+(\w+)", t)
            if nxt and nxt.group(1) in {"i", "we", "you", "he", "she", "they", "it", "be", "not", "have", "also"}:
                continue                              # "may I know..." is a verb, not the month
        if tok in NAMES:
            return _recent(NAMES.index(tok) + 1, today)
        if tok in SHORT:
            return _recent(SHORT[tok], today)
        if len(tok) >= 5:
            close = difflib.get_close_matches(tok, NAMES, n=1, cutoff=0.8)
            if close:
                return _recent(NAMES.index(close[0]) + 1, today)
    return None


def call_mock(path, user, **params):
    """Returns (data, status). status: ok, not_found, unauthorized, down, error."""
    try:
        if MOCK_URL:
            import httpx
            r = httpx.get(MOCK_URL + path, params=params, headers={"X-Demo-User": user}, timeout=5)
        else:
            from starlette.testclient import TestClient
            from mock_service.mock_server import app as mock_app
            with TestClient(mock_app) as c:
                r = c.get(path, params=params, headers={"X-Demo-User": user})
    except Exception as e:
        log.warning("HR system call failed for %s: %r", path, e)       # shows up in the logs
        return None, "down"
    if r.status_code == 200:
        return r.json(), "ok"
    return None, {404: "not_found", 401: "unauthorized"}.get(r.status_code, "error")