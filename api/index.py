"""FastAPI app (Vercel serverless entrypoint). Each request runs the graph until the next pause or the end;
state lives in the checkpointer, so any instance can resume any thread."""

import hmac
import json
import time
import logging
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, Header, HTTPException  # noqa: E402
from fastapi.responses import JSONResponse, StreamingResponse  # noqa: E402
from langchain_core.messages import ToolMessage  # noqa: E402
from langgraph.types import Command  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from scout import analytics  # noqa: E402
from scout.config import get_settings, missing_keys  # noqa: E402
from scout.graph import get_app, run_config  # noqa: E402
from scout.llm import LLMConfigError  # noqa: E402

log = logging.getLogger("scout.api")
app = FastAPI(title="Talent Market Scout Agent")


class StartRun(BaseModel):
    request: str = Field(min_length=3, max_length=300)
    user_id: str = Field(default="anonymous", max_length=64)


class Resume(BaseModel):
    value: Any


class Visit(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    page: str = Field(default="home", pattern=r"^[a-z_]{1,20}$")


def _track_step(thread_id: str, started: float, error: str | None = None) -> None:
    """Record what this request did to the run, for the admin page. Never raises."""
    try:
        snap = get_app().get_state(run_config(thread_id))
        analytics.track_run_step(get_app().store, thread_id, snap.values or {}, snap.interrupts,
                                 time.monotonic() - started, error)
    except Exception:
        log.exception("analytics: could not read state thread=%s", thread_id)


def _start(thread_id: str, body: "StartRun") -> dict:
    analytics.track_run_start(get_app().store, thread_id, body.user_id, body.request.strip())
    return {"raw_request": body.request.strip(), "user_id": body.user_id}


def _response(thread_id: str) -> dict:
    snapshot = get_app().get_state(run_config(thread_id))
    if not snapshot.values:
        raise HTTPException(404, "Unknown thread")
    if snapshot.interrupts:
        return {"thread_id": thread_id, "status": "needs_input", "interrupt": snapshot.interrupts[0].value}
    values = snapshot.values
    if values.get("brief") is not None:
        metrics = values.get("metrics")
        return {"thread_id": thread_id, "status": "done",
                "brief": values["brief"].model_dump(mode="json"), "brief_markdown": values.get("brief_markdown", ""),
                "metrics": metrics.model_dump(mode="json") if metrics else None}
    return {"thread_id": thread_id, "status": "running"}


def _run(thread_id: str, payload: Any) -> dict:
    started = time.monotonic()
    try:
        get_app().invoke(payload, run_config(thread_id))
    except LLMConfigError as e:
        _track_step(thread_id, started, str(e))
        raise HTTPException(503, str(e))
    except Exception as e:
        log.exception("run failed thread=%s", thread_id)
        _track_step(thread_id, started, type(e).__name__)
        raise HTTPException(500, f"The agent hit an error (ref {thread_id}). Please try again.")
    _track_step(thread_id, started)
    return _response(thread_id)


def _describe(node: str, update: dict) -> str | None:
    """One human-readable line per graph step, for the live agent log in the UI."""
    update = update or {}
    if node == "intake":
        prefs = update.get("preferences") or {}
        return f"Loaded saved preferences: {prefs}" if prefs else "Started a new run"
    if node == "assess_request":
        c = update.get("clarity")
        return "Request is clear" if c and c.is_clear else "Request is ambiguous; preparing questions"
    if node == "clarify":
        return f"Got your answers ({len(update.get('clarifications', []))})"
    if node == "plan_search":
        plan = update.get("search_plan")
        return f"Drafted a search plan: {', '.join(plan.title_variants)}" if plan else "Drafted a search plan"
    if node == "approve_plan":
        qa = (update.get("clarifications") or [None])[0]
        return "Plan approved" if qa and qa.answer == "Approved" else "Plan updated with your edits"
    if node == "fetch_agent":
        msg = (update.get("messages") or [None])[-1]
        calls = getattr(msg, "tool_calls", None) or []
        if not calls:
            return "Finished searching"
        return "Searching: " + "; ".join(f"{c['args'].get('what')} p{c['args'].get('page', 1)}" for c in calls)
    if node == "tools":
        msgs = [m for m in update.get("messages", []) if isinstance(m, ToolMessage)]
        n = sum(len(m.artifact or []) for m in msgs)
        cached = sum("(cached)" in str(m.content) for m in msgs)
        errors = sum(str(m.content).startswith("ERROR") for m in msgs)
        extra = f", {cached} from cache" if cached else ""
        extra += f", {errors} failed" if errors else ""
        return f"Fetched {n} postings from Adzuna ({len(msgs)} search{'' if len(msgs) == 1 else 'es'}{extra})"
    if node == "collect_and_dedupe":
        return f"Deduplicated: {len(update.get('postings', {}))} unique postings"
    if node == "broaden_search":
        return f"Too few postings, broadening the search (retry {update.get('retry_count')}/2)"
    if node == "analyse_batch":
        res = (update.get("batch_results") or [None])[0]
        return f"Analysed a batch of {len(res.postings) if res else 0} postings"
    if node == "compute_metrics":
        m = update.get("metrics")
        return f"Computed metrics from {m.relevant_postings} relevant postings" if m else "Computed metrics"
    if node == "write_brief":
        return "Wrote the market brief"
    if node == "finalize":
        return "Saved your preferences"
    return None


def _event(data: dict) -> str:
    return f"data: {json.dumps(data, default=str)}\n\n"


def _stream(thread_id: str, payload: Any):
    """Server-sent events: one 'step' per graph node as it finishes, then the final 'state'."""
    started = time.monotonic()
    try:
        for chunk in get_app().stream(payload, run_config(thread_id), stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    continue
                text = _describe(node, update if isinstance(update, dict) else {})
                if text:
                    yield _event({"type": "step", "node": node, "text": text})
        _track_step(thread_id, started)
        yield _event({"type": "state", **_response(thread_id)})
    except LLMConfigError as e:
        _track_step(thread_id, started, str(e))
        yield _event({"type": "error", "detail": str(e)})
    except Exception as e:
        log.exception("stream failed thread=%s", thread_id)
        _track_step(thread_id, started, type(e).__name__)
        yield _event({"type": "error", "detail": f"The agent hit an error (ref {thread_id}). Please try again."})


def _require_keys() -> None:
    if missing := missing_keys():
        raise HTTPException(503, f"Server is missing {', '.join(missing)}. Add them to .env (see README > Setup).")


def _check_daily_cap() -> None:
    """Count new runs per UTC day in the shared Store so a public deployment can't drain the free API quotas."""
    limit = get_settings().daily_run_limit
    if limit <= 0:
        return
    store = get_app().store
    ns, key = ("quota", datetime.now(timezone.utc).strftime("%Y-%m-%d")), "runs"
    item = store.get(ns, key)
    used = item.value["count"] if item else 0
    if used >= limit:
        raise HTTPException(429, f"The demo's daily limit of {limit} runs is used up; it resets at 00:00 UTC. "
                                 "To test without limits, run it locally with your own free keys (see README > Setup).")
    store.put(ns, key, {"count": used + 1})


@app.post("/api/runs/stream")
def start_run_stream(body: StartRun) -> StreamingResponse:
    _require_keys()
    _check_daily_cap()
    thread_id = str(uuid.uuid4())
    return StreamingResponse(_stream(thread_id, _start(thread_id, body)),
                             media_type="text/event-stream")


@app.post("/api/runs/{thread_id}/resume/stream")
def resume_run_stream(thread_id: str, body: Resume) -> StreamingResponse:
    if _response(thread_id)["status"] != "needs_input":
        raise HTTPException(409, "This run is not waiting for input")
    return StreamingResponse(_stream(thread_id, Command(resume=body.value)), media_type="text/event-stream")


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


@app.post("/api/runs")
def start_run(body: StartRun) -> dict:
    _require_keys()
    _check_daily_cap()
    thread_id = str(uuid.uuid4())
    return _run(thread_id, _start(thread_id, body))


@app.post("/api/runs/{thread_id}/resume")
def resume_run(thread_id: str, body: Resume) -> dict:
    current = _response(thread_id)
    if current["status"] != "needs_input":
        raise HTTPException(409, "This run is not waiting for input")
    return _run(thread_id, Command(resume=body.value))


@app.post("/api/visit", status_code=204)
def visit(body: Visit) -> None:
    analytics.track_visit(get_app().store, body.user_id, body.page)


def _require_admin(authorization: str | None) -> None:
    token = get_settings().admin_token
    if not token:
        raise HTTPException(503, "The admin page is off. Set ADMIN_TOKEN on the server to turn it on.")
    given = (authorization or "").removeprefix("Bearer ").strip()
    if not hmac.compare_digest(given.encode(), token.encode()):
        raise HTTPException(401, "Wrong admin token")


@app.get("/api/admin/stats")
def admin_stats(days: int | None = None, authorization: str | None = Header(default=None)) -> dict:
    _require_admin(authorization)
    if days is not None and not 1 <= days <= 365:
        raise HTTPException(422, "days must be between 1 and 365")
    return analytics.stats(get_app().store, days, get_settings().daily_run_limit)


@app.get("/api/runs/{thread_id}")
def get_run(thread_id: str) -> dict:
    return _response(thread_id)


# Local dev: serve the UI from the same server (on Vercel the CDN serves public/).
_public = Path(__file__).resolve().parent.parent / "public"
if _public.is_dir():
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=_public, html=True), name="ui")


@app.exception_handler(Exception)
def unhandled(_, exc: Exception) -> JSONResponse:
    log.exception("unhandled error: %s", exc)
    return JSONResponse(status_code=500, content={"detail": "Unexpected error"})
