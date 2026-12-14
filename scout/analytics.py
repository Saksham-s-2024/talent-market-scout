"""Usage analytics for the admin page, kept in the same LangGraph Store as the cache and preferences.

Each run is one item in ("analytics", "runs") keyed by thread_id; each visitor-day is one item in
("analytics", "visits"). Only anonymous browser ids are stored (no IPs, no names). Tracking never
breaks a run: every write is wrapped and logged.
"""

import logging
import statistics
from collections import Counter
from datetime import datetime, timedelta, timezone

from langgraph.store.base import BaseStore

log = logging.getLogger("scout.analytics")

RUNS = ("analytics", "runs")
VISITS = ("analytics", "visits")
PLAN_QUESTION = "Approve the search plan?"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def _merge(store: BaseStore, ns: tuple, key: str, fields: dict) -> None:
    item = store.get(ns, key)
    store.put(ns, key, {**(item.value if item else {}), **fields})


def track_run_start(store: BaseStore, thread_id: str, user_id: str, request: str) -> None:
    try:
        store.put(RUNS, thread_id, {"thread_id": thread_id, "user_id": user_id, "request": request[:300],
                                    "started_at": _iso(_now()), "status": "running", "agent_seconds": 0.0})
    except Exception:
        log.exception("analytics: start not recorded")


def run_fields(values: dict, interrupts) -> dict:
    """What a run's checkpointed state says about it, in plain fields."""
    out: dict = {}
    clarity = values.get("clarity")
    if clarity is not None:
        r = clarity.request
        out.update(role=r.role, location=r.location, country=(r.country or "").upper() or None)
    qas = values.get("clarifications") or []
    out["questions_asked"] = sum(q.question != PLAN_QUESTION for q in qas)
    plan = [q for q in qas if q.question == PLAN_QUESTION]
    if plan:
        out["plan_edited"] = plan[-1].answer != "Approved"
    out["retries"] = values.get("retry_count", 0)
    out["postings_fetched"] = len(values.get("postings") or {})
    if (m := values.get("metrics")) is not None:
        out.update(relevant_postings=m.relevant_postings, distinct_employers=m.distinct_employers)
    out["errors_handled"] = len(values.get("errors") or [])
    if interrupts:
        out.update(status="needs_input", waiting_for=interrupts[0].value.get("type"))
    elif (b := values.get("brief")) is not None:
        out.update(status="done", waiting_for=None, outlook=b.hiring_outlook.label, finished_at=_iso(_now()))
    return out


def track_run_step(store: BaseStore, thread_id: str, values: dict, interrupts, seconds: float,
                   error: str | None = None) -> None:
    """Called after each request that advanced the run (start or resume)."""
    try:
        item = store.get(RUNS, thread_id)
        prev = item.value if item else {"thread_id": thread_id, "started_at": _iso(_now())}
        fields = run_fields(values, interrupts) if values else {}
        fields["agent_seconds"] = round(prev.get("agent_seconds", 0.0) + seconds, 1)
        fields["updated_at"] = _iso(_now())
        if error:
            fields.update(status="error", error=error[:200])
        store.put(RUNS, thread_id, {**prev, **fields})
    except Exception:
        log.exception("analytics: step not recorded")


def track_visit(store: BaseStore, user_id: str, page: str) -> None:
    try:
        now = _now()
        day = now.strftime("%Y-%m-%d")
        key = f"{day}:{user_id}"
        item = store.get(VISITS, key)
        v = item.value if item else {"day": day, "user_id": user_id, "views": 0, "first_seen": _iso(now)}
        pages = v.get("pages", {})
        pages[page] = pages.get(page, 0) + 1
        store.put(VISITS, key, {**v, "views": v["views"] + 1, "pages": pages, "last_seen": _iso(now)})
    except Exception:
        log.exception("analytics: visit not recorded")


def _all(store: BaseStore, ns: tuple, cap: int = 20000) -> list[dict]:
    out, offset = [], 0
    while offset < cap:
        page = store.search(ns, limit=500, offset=offset)
        out += [i.value for i in page]
        if len(page) < 500:
            break
        offset += 500
    return out


def _top(counter: Counter, n: int = 8) -> list[dict]:
    return [{"label": k, "count": c} for k, c in counter.most_common(n)]


def stats(store: BaseStore, days: int | None, daily_limit: int) -> dict:
    """Everything the admin page shows, for the last `days` days (None = all time)."""
    now = _now()
    since = (now - timedelta(days=days)).strftime("%Y-%m-%d") if days else "0000"
    runs = [r for r in _all(store, RUNS) if r.get("started_at", "")[:10] >= since]
    visits = [v for v in _all(store, VISITS) if v.get("day", "") >= since]
    runs.sort(key=lambda r: r.get("started_at", ""), reverse=True)

    done = [r for r in runs if r.get("status") == "done"]
    errored = [r for r in runs if r.get("status") == "error"]
    agent_times = [r["agent_seconds"] for r in done if r.get("agent_seconds")]
    visitors = {v["user_id"] for v in visits}
    runners = {r.get("user_id") for r in runs}
    today = now.strftime("%Y-%m-%d")

    # one row per day in the range, zero-filled, so the time axis has no gaps
    span = days or max(1, (now.date() - datetime.fromisoformat(
        min([r["started_at"][:10] for r in runs] + [v["day"] for v in visits] + [today])).date()).days + 1)
    span = min(span, 120)
    per_day_runs = Counter(r["started_at"][:10] for r in runs)
    per_day_done = Counter(r["started_at"][:10] for r in done)
    per_day_visitors: dict[str, set] = {}
    for v in visits:
        per_day_visitors.setdefault(v["day"], set()).add(v["user_id"])
    daily = []
    for i in range(span - 1, -1, -1):
        d = (now - timedelta(days=i)).strftime("%Y-%m-%d")
        daily.append({"day": d, "runs": per_day_runs[d], "completed": per_day_done[d],
                      "visitors": len(per_day_visitors.get(d, ()))})

    hours = Counter(int(r["started_at"][11:13]) for r in runs if len(r.get("started_at", "")) >= 13)
    returning = sum(1 for u in visitors if sum(v["user_id"] == u for v in visits) > 1)

    funnel = [
        {"label": "Runs started", "count": len(runs)},
        {"label": "Asked clarifying questions", "count": sum(1 for r in runs if r.get("questions_asked"))},
        {"label": "Reached the plan review", "count": sum(1 for r in runs if "plan_edited" in r or r.get("waiting_for") == "approve_plan")},
        {"label": "Edited the plan", "count": sum(1 for r in runs if r.get("plan_edited"))},
        {"label": "Brief delivered", "count": len(done)},
    ]
    return {
        "generated_at": _iso(now),
        "range_days": days,
        "kpis": {
            "visitors": len(visitors),
            "returning_visitors": returning,
            "page_views": sum(v.get("views", 0) for v in visits),
            "runs": len(runs),
            "users_who_ran": len(runners),
            "completed": len(done),
            "completion_rate": round(len(done) / len(runs), 3) if runs else None,
            "errors": len(errored),
            "abandoned": sum(1 for r in runs if r.get("status") == "needs_input"),
            "median_agent_seconds": round(statistics.median(agent_times), 1) if agent_times else None,
            "avg_relevant_postings": round(statistics.mean([r["relevant_postings"] for r in done if r.get("relevant_postings") is not None]), 1) if done else None,
            "runs_today": per_day_runs[today],
            "daily_limit": daily_limit,
        },
        "daily": daily,
        "hours": [{"hour": h, "runs": hours[h]} for h in range(24)],
        "funnel": funnel,
        "top_roles": _top(Counter((r.get("role") or "").strip().title() for r in runs if r.get("role"))),
        "top_locations": _top(Counter((r.get("location") or "Whole country").strip().title() for r in runs if r.get("role"))),
        "top_countries": _top(Counter(r.get("country") or "Not covered" for r in runs if r.get("role"))),
        "outlooks": [{"label": k, "count": sum(1 for r in done if r.get("outlook") == k)}
                     for k in ("Favourable", "Competitive", "Hard to fill")],
        "recent": [{k: r.get(k) for k in ("started_at", "request", "role", "location", "country", "status",
                                         "waiting_for", "questions_asked", "plan_edited", "relevant_postings",
                                         "outlook", "agent_seconds", "retries", "errors_handled", "error", "user_id")}
                   for r in runs[:60]],
    }
