"""Caches kept in the LangGraph Store (Supabase Postgres in production, in-memory locally).

- Adzuna responses, 24 h: a repeated search makes no API call.
- Per-posting analysis (skills + relevance), 30 days, keyed by role and posting id: a posting analysed
  once is never sent to the LLM again. Saves time and free-tier quota.
Entries carry their own timestamp, so expiry works the same on every Store backend.
"""

import hashlib
import json
import logging
import time
from typing import Any

from langgraph.store.base import BaseStore, GetOp, PutOp

log = logging.getLogger(__name__)
ADZUNA_NS = ("cache", "adzuna")
ADZUNA_TTL_S = 24 * 3600
ANALYSIS_TTL_S = 30 * 24 * 3600


def _fresh(value: dict | None, ttl_s: float) -> bool:
    return bool(value) and time.time() - value.get("cached_at", 0) < ttl_s


def query_key(*parts: Any) -> str:
    return hashlib.sha256(json.dumps([str(p).lower() for p in parts]).encode()).hexdigest()[:32]


def get_adzuna(store: BaseStore | None, key: str) -> dict | None:
    if store is None:
        return None
    try:
        item = store.get(ADZUNA_NS, key)
    except Exception as e:  # a cache failure must never break a run
        log.warning("cache read failed: %s", e)
        return None
    return item.value["data"] if item and _fresh(item.value, ADZUNA_TTL_S) else None


def put_adzuna(store: BaseStore | None, key: str, data: dict) -> None:
    if store is None:
        return
    try:
        store.put(ADZUNA_NS, key, {"data": data, "cached_at": time.time()})
    except Exception as e:
        log.warning("cache write failed: %s", e)


def _analysis_ns(role: str) -> tuple[str, ...]:
    return ("cache", "analysis", query_key(role.strip()))


def get_analyses(store: BaseStore | None, role: str, posting_ids: list[str]) -> dict[str, dict]:
    """Cached {posting_id: {"relevant": bool, "skills": [...]}} in one round trip."""
    if store is None or not posting_ids:
        return {}
    ns = _analysis_ns(role)
    try:
        items = store.batch([GetOp(ns, pid) for pid in posting_ids])
    except Exception as e:
        log.warning("cache read failed: %s", e)
        return {}
    return {pid: it.value for pid, it in zip(posting_ids, items) if it and _fresh(it.value, ANALYSIS_TTL_S)}


def put_analyses(store: BaseStore | None, role: str, analyses: dict[str, dict]) -> None:
    if store is None or not analyses:
        return
    ns, now = _analysis_ns(role), time.time()
    try:
        store.batch([PutOp(ns, pid, {**v, "cached_at": now}) for pid, v in analyses.items()])
    except Exception as e:
        log.warning("cache write failed: %s", e)
