"""Graph nodes and routers. Routers are pure functions of state; nodes return partial state updates."""

import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Send, interrupt

from scout import cache, prompts
from scout.adzuna import search_jobs
from scout.analysis import (canonical_skill, compute_metrics, confidence_for, dedupe, keyword_skills,
                            salary_consistent)
from scout.config import ADZUNA_COUNTRIES, CURRENCY_SYMBOLS, get_settings
from scout.llm import LLMError, models, raise_if_auth_error, short_error, structured_call
from scout.render import render_markdown
from scout.schemas import (QA, BatchExtraction, BriefDraft, ClarityCheck, HiringOutlook, HiringRequest, Insight,
                           InsightDraft, MarketBrief, MarketMetrics, PostingSkills, Recommendations, RunNotes,
                           SalaryBand, SearchPlan)
from scout.state import BatchInput, ScoutState

log = logging.getLogger(__name__)
PREFS_KEY = "default"


# ======================= 1. intake =======================

def intake(state: ScoutState, runtime: Runtime) -> dict:
    """Start a run: load saved preferences (long-term memory) and initialise counters."""
    user_id = state.get("user_id") or "anonymous"
    prefs: dict[str, Any] = {}
    if runtime.store is not None:
        item = runtime.store.get(("prefs", user_id), PREFS_KEY)
        prefs = dict(item.value) if item else {}
    return {"user_id": user_id, "preferences": prefs, "clarify_rounds": 0, "retry_count": 0,
            "round_tool_calls": 0, "postings": {}}


# ======================= 2. clarity check + HITL pause =======================

def _must_ask(state: ScoutState) -> bool:
    clarity = state["clarity"]
    return (not clarity.is_clear and bool(clarity.questions)
            and state.get("clarify_rounds", 0) < get_settings().max_clarify_rounds)


def assess_request(state: ScoutState) -> dict:
    """Parse the request (plus any answers so far) and judge whether it is clear enough to search."""
    prefs = state.get("preferences") or {}
    qa = "\n".join(f"Q: {x.question}\nA: {x.answer}" for x in state.get("clarifications", [])) or "none"
    msgs = [SystemMessage(prompts.ASSESS_SYSTEM),
            HumanMessage(f"<user_request>{state['raw_request']}</user_request>\n"
                         f"Answers so far:\n{qa}\nSaved preferences: {prefs or 'none'}")]
    out: dict[str, Any] = {}
    try:
        clarity = structured_call(ClarityCheck, msgs)
    except LLMError as e:
        role, _, location = state["raw_request"].partition(",")
        clarity = ClarityCheck(request=HiringRequest(role=role.strip() or state["raw_request"],
                                                     location=location.strip()),
                               is_clear=True,
                               fallback_assumptions=["Request read as 'role, location' because the model was unavailable."])
        out["errors"] = [f"Request parsing fell back to a simple split: {e}"]

    req = clarity.request  # saved preferences fill optional fields the user did not give
    req.currency = req.currency or prefs.get("currency")
    req.pay_period = req.pay_period or prefs.get("pay_period")
    if req.country:
        req.country = req.country.lower()
    out["clarity"] = clarity

    if not _must_ask({**state, "clarity": clarity}):  # moving on: record what we had to assume
        assumptions = list(clarity.fallback_assumptions)
        if not clarity.is_clear and not assumptions:
            assumptions = [f"Still unclear after {state.get('clarify_rounds', 0)} round(s): {a}" for a in clarity.ambiguities]
        out["assumptions"] = assumptions
    return out


def route_clarity(state: ScoutState) -> str:
    """Decision 1: pause to ask the user, or skip straight to planning."""
    return "clarify" if _must_ask(state) else "plan_search"


def _answers_as_list(answer: Any, n: int) -> list[str]:
    if isinstance(answer, dict):
        answer = list(answer.values())
    if isinstance(answer, list):
        answers = [str(a).strip()[:500] for a in answer]
    else:
        answers = [str(answer or "").strip()[:500]] * n
    answers += [""] * (n - len(answers))
    return [a or "(no answer)" for a in answers[:n]]


def clarify(state: ScoutState) -> dict:
    """HITL pause 1. No side effects before interrupt(): on resume this node re-runs from the top."""
    questions = state["clarity"].questions
    answer = interrupt({"type": "clarify", "request": state["raw_request"], "questions": questions})
    answers = _answers_as_list(answer, len(questions))
    return {"clarifications": [QA(question=q, answer=a) for q, a in zip(questions, answers)],
            "clarify_rounds": state.get("clarify_rounds", 0) + 1}


# ======================= 3. plan + HITL pause =======================

def plan_search(state: ScoutState) -> dict:
    req = state["clarity"].request
    msgs = [SystemMessage(prompts.PLAN_SYSTEM),
            HumanMessage(f"Request: {req.model_dump_json()}\nAssumptions: {state.get('assumptions') or 'none'}")]
    try:
        plan = structured_call(SearchPlan, msgs)
        return {"search_plan": plan}
    except LLMError as e:
        plan = SearchPlan(title_variants=[req.role], location=req.location, country=req.country or "")
        return {"search_plan": plan, "errors": [f"Search plan built from the request directly: {e}"]}


def approve_plan(state: ScoutState) -> dict:
    """HITL pause 2: the user approves or edits the search plan before anything is fetched."""
    plan = state["search_plan"]
    decision = interrupt({"type": "approve_plan", "plan": plan.model_dump()})
    out: dict[str, Any] = {}
    if isinstance(decision, dict) and decision.get("action") == "edit" and isinstance(decision.get("plan"), dict):
        try:
            plan = SearchPlan.model_validate({**plan.model_dump(), **decision["plan"]})
            answer = f"Edited: {plan.model_dump_json()}"
        except Exception as e:
            answer = f"Edit rejected ({str(e)[:120]}); original plan used"
    else:
        answer = "Approved"
    out["clarifications"] = [QA(question="Approve the search plan?", answer=answer)]
    out["search_plan"] = plan
    out["messages"] = [HumanMessage(f"Search plan: {plan.model_dump_json()}\nFetch postings for it now.")]
    return out


# ======================= 4. fetch (tool calling) =======================

def _covered(state: ScoutState) -> bool:
    return state["search_plan"].country in ADZUNA_COUNTRIES


def fetch_agent(state: ScoutState) -> dict:
    """The model decides which search_jobs calls to make for the current plan."""
    s = get_settings()
    if not _covered(state):  # nothing can be fetched; don't spend calls finding that out
        c = state["search_plan"].country or "unknown"
        return {"messages": [AIMessage(f"Country '{c}' is not covered by Adzuna; nothing to fetch.")],
                "errors": [f"Adzuna has no data for country '{c}', so no postings could be fetched."]}
    used = state.get("round_tool_calls", 0)
    remaining = s.max_tool_calls_per_round - used
    if remaining <= 0:
        return {"messages": [AIMessage("Tool-call budget for this round reached.")]}

    try:
        primary, fallback = models()
        llm = primary.bind_tools([search_jobs]).with_fallbacks([fallback.bind_tools([search_jobs])])
        ai = llm.invoke([SystemMessage(prompts.FETCH_SYSTEM)] + state["messages"])
    except Exception as e:
        raise_if_auth_error(e)
        log.warning("fetch_agent model failed: %s", short_error(e))
        if used:  # already fetched something this round: stop and use it
            return {"messages": [AIMessage("Model unavailable; stopping fetch.")],
                    "errors": [f"Fetch agent stopped early: {short_error(e)}"]}
        plan = state["search_plan"]  # nothing fetched yet: search each title once, deterministically
        calls = [{"name": "search_jobs", "id": f"fallback-{uuid.uuid4().hex[:8]}",
                  "args": {"what": t, "where": plan.location, "country": plan.country,
                           "page": 1, "max_days_old": plan.max_days_old}}
                 for t in plan.title_variants[:remaining]]
        return {"messages": [AIMessage(content="", tool_calls=calls)], "round_tool_calls": used + len(calls),
                "errors": [f"Fetch agent model unavailable ({short_error(e)}); searched the plan titles directly."]}

    if len(ai.tool_calls) > remaining:
        ai.tool_calls = ai.tool_calls[:remaining]
    return {"messages": [ai], "round_tool_calls": used + len(ai.tool_calls)}


def route_fetch(state: ScoutState) -> str:
    last = state["messages"][-1]
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else "collect_and_dedupe"


def collect_and_dedupe(state: ScoutState) -> dict:
    """Gather postings from every tool result so far and deduplicate (idempotent across retries)."""
    raw = [p for m in state["messages"] if isinstance(m, ToolMessage) and isinstance(m.artifact, list)
           for p in m.artifact]
    return {"postings": dedupe(raw)}


def route_enough(state: ScoutState):
    """Decision 2: broaden and fetch again (at most twice), or fan out to parallel analysis."""
    s = get_settings()
    postings = list(state["postings"].values())
    if not _covered(state):  # broadening cannot fix an uncovered country
        return "compute_metrics"
    if len(postings) < s.min_postings and state.get("retry_count", 0) < s.max_retries:
        return "broaden_search"
    if not postings:
        return "compute_metrics"
    role = state["clarity"].request.role
    return [Send("analyse_batch", {"batch": postings[i:i + s.batch_size], "batch_id": i // s.batch_size, "role": role})
            for i in range(0, len(postings), s.batch_size)]


def broaden_search(state: ScoutState) -> dict:
    plan, n = state["search_plan"], len(state["postings"])
    attempt = state.get("retry_count", 0) + 1
    msgs = [SystemMessage(prompts.BROADEN_SYSTEM),
            HumanMessage(f"Request: {state['clarity'].request.model_dump_json()}\n"
                         f"Previous plan: {plan.model_dump_json()}\nUnique postings found: {n}\n"
                         f"Broadening attempt {attempt} of {get_settings().max_retries}.")]
    out: dict[str, Any] = {}
    try:
        new = structured_call(SearchPlan, msgs)
    except LLMError as e:
        new = plan.model_copy(update={"max_days_old": min(90, plan.max_days_old * 2),
                                      "location": "" if attempt >= 2 else plan.location})
        out["errors"] = [f"Broadened plan by rule (model unavailable): {e}"]
    if new.country not in ADZUNA_COUNTRIES:
        new.country = plan.country
    if new.location.strip().lower() == new.country:  # "IN" is not a place name; "" means the whole country
        new.location = ""
    out.update({
        "search_plan": new, "retry_count": attempt, "round_tool_calls": 0,
        "assumptions": [f"Only {n} postings found; broadened the search (retry {attempt}): titles "
                        f"{new.title_variants}, location '{new.location or 'all of ' + new.country.upper()}', last {new.max_days_old} days."],
        "messages": [HumanMessage(f"Only {n} unique postings so far, which is too few. "
                                  f"New broader plan: {new.model_dump_json()}\nFetch postings for it now.")],
    })
    return out


# ======================= 5. analysis =======================

def analyse_batch(inp: BatchInput, runtime: Runtime) -> dict:
    """One batch of postings -> skills + relevance. Runs in parallel via Send.
    Postings already analysed for this role come from the cache; only new ones go to the LLM."""
    batch, role = inp["batch"], inp["role"]
    cached = cache.get_analyses(runtime.store, role, [p["id"] for p in batch])
    todo = [p for p in batch if p["id"] not in cached]
    got = {pid: PostingSkills(posting_id=pid, relevant=v["relevant"], skills=v["skills"]) for pid, v in cached.items()}
    errors: list[str] = []

    if todo:
        text = "\n".join(f'<posting id="{p["id"]}">\nTitle: {p["title"]}\nCompany: {p["company"]}\n'
                         f'{p["description"]}\n</posting>' for p in todo)
        msgs = [SystemMessage(prompts.ANALYSE_SYSTEM), HumanMessage(f"Requested role: {role}\n\n{text}")]
        try:
            result = structured_call(BatchExtraction, msgs)
        except LLMError as e:
            result = BatchExtraction(postings=[])
            errors.append(f"Batch {inp['batch_id']}: model unavailable, skills found by keyword match instead ({e}).")
        ids = {p["id"] for p in todo}
        fresh = {ps.posting_id: ps for ps in result.postings if ps.posting_id in ids}
        # only real model output is cached; keyword fallbacks are retried by the LLM next time
        cache.put_analyses(runtime.store, role, {pid: {"relevant": ps.relevant, "skills": ps.skills}
                                                 for pid, ps in fresh.items()})
        missing = [p for p in todo if p["id"] not in fresh]
        for p in missing:  # anything the model skipped gets keyword extraction
            fresh[p["id"]] = PostingSkills(posting_id=p["id"], relevant=True, skills=keyword_skills(p))
        if missing and result.postings:
            errors.append(f"Batch {inp['batch_id']}: {len(missing)} posting(s) missing from model output, keyword fallback used.")
        got.update(fresh)
    return {"batch_results": [BatchExtraction(postings=list(got.values()))], "errors": errors}


def compute_metrics_node(state: ScoutState) -> dict:
    s = get_settings()
    req, plan = state["clarity"].request, state["search_plan"]
    metrics = compute_metrics(state["postings"], state.get("batch_results", []), plan.country,
                              req.pay_period or "annual", state.get("retry_count", 0))
    n = metrics.relevant_postings
    if not _covered(state):
        metrics.outlook = "Hard to fill"
        metrics.outlook_drivers = ["no data: the jobs source does not cover this country"]
        metrics.notes.append(f"Adzuna does not cover country '{plan.country}', so no market evidence exists for this request.")
    elif n == 0:
        metrics.notes.append("No relevant postings were found, so there is no evidence for this market.")
    elif n < s.min_postings:
        metrics.notes.append(f"Only {n} relevant postings after {state.get('retry_count', 0)} broadened search(es); "
                             "findings are directional.")
    if req.currency and req.currency.upper() != metrics.salary.currency:
        metrics.notes.append(f"Requested currency {req.currency.upper()} differs from the postings' currency "
                             f"{metrics.salary.currency}; pay is shown in {metrics.salary.currency} without conversion.")
    return {"metrics": metrics}


# ======================= 6. brief =======================

def _template_draft(m: MarketMetrics, req: HiringRequest) -> BriefDraft:
    """Used only if the model cannot write the brief: plain sentences from the metrics."""
    sal = m.salary
    insights = [InsightDraft(dimension="demand", finding=f"{m.relevant_postings} relevant postings from "
                             f"{m.distinct_employers} employers; {m.posted_last_30d} posted in the last 30 days.")]
    if sal.median:
        insights.append(InsightDraft(dimension="compensation", finding=f"Median disclosed pay is {sal.median:,.0f} "
                                     f"{sal.currency} ({sal.period}) across {sal.disclosed_count} postings."))
    else:
        insights.append(InsightDraft(dimension="compensation", finding="Too few postings disclose pay to report a range."))
    for sk in m.top_skills[:3]:
        insights.append(InsightDraft(dimension="skills", skill=sk.name,
                                     finding=f"{sk.name} appears in {sk.count} of the {m.postings_listing_skills} postings that list skills."))
    return BriefDraft(summary=f"{m.relevant_postings} relevant postings were found for {req.role} in "
                              f"{req.location or 'the selected country'}.",
                      insights=insights, suggested_job_title=req.role,
                      outlook_reason="; ".join(m.outlook_drivers))


def _no_evidence_draft(state: ScoutState) -> BriefDraft:
    """Zero relevant postings: a short, plain brief written in code. Nothing to ask the model to describe."""
    req, plan, retries = state["clarity"].request, state["search_plan"], state.get("retry_count", 0)
    where = req.location or plan.country.upper()
    if not _covered(state):
        covered = ", ".join(c.upper() for c in ADZUNA_COUNTRIES)
        return BriefDraft(
            summary=f"No brief could be built for {req.role} in {where}: the jobs data source (Adzuna) does not cover "
                    f"this country, so no postings were fetched. Covered countries: {covered}.",
            insights=[InsightDraft(dimension="demand", finding="No postings could be fetched: this country is not covered "
                                   "by the jobs data source. This says nothing about the real market.")],
            suggested_job_title=req.role,
            outlook_reason="Not assessed from data: the country is not covered. The label is a placeholder, not a finding.")
    return BriefDraft(
        summary=f"No relevant postings for {req.role} in {where} were found, even after broadening the search "
                f"{retries} time(s) across titles, time window and area. There is no market evidence to report.",
        insights=[InsightDraft(dimension="demand", finding=f"0 relevant postings found after {retries} broadened "
                               f"search(es), up to the last {plan.max_days_old} days.")],
        suggested_job_title=req.role,
        outlook_reason="No postings even after broadening points to a niche role with a small talent pool; "
                       "treat this as directional only.")


def _ground(drafts: list[InsightDraft], m: MarketMetrics) -> list[Insight]:
    """Confidence and posting counts are set by code from the metrics, never by the model."""
    skills = {s.name.lower(): s.count for s in m.top_skills}
    out = []
    for d in drafts:
        if d.dimension == "demand":
            count, conf = m.relevant_postings, confidence_for(m.relevant_postings)
        elif d.dimension == "compensation":
            count = m.salary.disclosed_count
            conf = confidence_for(count, salary_consistent(m.salary))
        elif d.skill:
            key = canonical_skill(d.skill).lower()
            if key not in skills and d.skill.lower() not in skills:
                continue  # skill not in the counted data: drop rather than report an unbacked claim
            count = skills.get(key, skills.get(d.skill.lower(), 0))
            conf = confidence_for(count)
        else:
            count, conf = m.relevant_postings, confidence_for(m.relevant_postings)
        out.append(Insight(dimension=d.dimension, finding=d.finding.strip(), confidence=conf, postings_count=count))
    return out


def write_brief(state: ScoutState) -> dict:
    m, req = state["metrics"], state["clarity"].request
    symbol = CURRENCY_SYMBOLS.get(m.salary.currency, m.salary.currency + " ")
    errors: list[str] = []
    if m.relevant_postings == 0:
        draft = _no_evidence_draft(state)
    else:
        msgs = [SystemMessage(prompts.BRIEF_SYSTEM),
                HumanMessage(f"Role: {req.role}\nLocation: {req.location or req.country}\n"
                             f"Write every money amount with the {symbol.strip()} symbol, e.g. {symbol.strip()}82,500.\n"
                             f"Hiring outlook label (fixed): {m.outlook}\nMetrics: {m.model_dump_json()}")]
        try:
            draft = structured_call(BriefDraft, msgs)
        except LLMError as e:
            draft = _template_draft(m, req)
            errors.append(f"Brief text built from a template (model unavailable): {e}")

    def fix(text: str) -> str:
        return re.sub(r"#(?=\d)", symbol.strip(), text)  # models sometimes write "#82,500" for £82,500

    draft.summary = fix(draft.summary)
    for d in draft.insights:
        d.finding = fix(d.finding)
    insights = _ground(draft.insights, m) or _ground(_template_draft(m, req).insights, m)

    sal = m.salary
    band = None
    if sal.p25 and sal.p75 and sal.disclosed_count >= get_settings().medium_confidence_min:
        band = SalaryBand(min=sal.p25, max=sal.p75, currency=sal.currency, period=sal.period,
                          basis=f"Middle 50% of disclosed pay in {sal.disclosed_count} postings")

    messages = state.get("messages", [])
    searches = [f"{c['args'].get('what')} | {c['args'].get('where') or c['args'].get('country', '').upper()} | "
                f"page {c['args'].get('page', 1)} | last {c['args'].get('max_days_old', 30)} days"
                for msg in messages if isinstance(msg, AIMessage) for c in msg.tool_calls]
    tool_errors = [str(msg.content) for msg in messages if isinstance(msg, ToolMessage)
                   and str(msg.content).startswith("ERROR")]

    brief = MarketBrief(
        role=req.role,
        location=req.location or (state["search_plan"].country.upper()),
        generated_at=datetime.now(timezone.utc),
        summary=draft.summary.strip(),
        insights=insights,
        recommendations=Recommendations(job_title=draft.suggested_job_title.strip() or req.role,
                                        salary_band=band, lead_skills=[s.name for s in m.top_skills[:5]]),
        hiring_outlook=HiringOutlook(label=m.outlook, reason=draft.outlook_reason.strip()),
        run_notes=RunNotes(
            clarifications=state.get("clarifications", []),
            searches_run=searches,
            postings_fetched=m.postings_fetched,
            postings_analysed=m.relevant_postings,
            retries=state.get("retry_count", 0),
            assumptions=list(state.get("assumptions", [])) + m.notes,
            errors=list(state.get("errors", [])) + errors + tool_errors,
        ),
    )
    return {"brief": brief, "errors": errors}


def finalize(state: ScoutState, runtime: Runtime) -> dict:
    """Render Markdown and remember preferences the user stated (long-term memory)."""
    req = state["clarity"].request
    if runtime.store is not None:
        prefs = dict(state.get("preferences") or {})
        if req.currency:
            prefs["currency"] = req.currency.upper()
        if req.pay_period:
            prefs["pay_period"] = req.pay_period
        if prefs:
            runtime.store.put(("prefs", state["user_id"]), PREFS_KEY, prefs)
    return {"brief_markdown": render_markdown(state["brief"])}
