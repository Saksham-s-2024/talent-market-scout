# Talent Market Scout Agent

A human-in-the-loop agent built with **LangGraph** and **LangChain**. It turns a hiring request such as
`"Data Analyst, Bangalore"` into an evidence-backed talent market brief covering:
- how many jobs are open
- what they pay
- which skills employers ask for
- how hard the role will be to hire

**Live demo:** https://talent-market-scout-zeta.vercel.app (capped at 20 new runs a day to protect the free-tier keys;
for unlimited testing, run it locally with your own free keys as described in Setup).

The brief comes out as **JSON and Markdown**.

It asks clarifying questions when the request is ambiguous (e.g. `"Engineer, Texas"`) and lets you approve or
edit the search plan before fetching. It then fetches real postings from the **Adzuna API** through tool calling,
analyses them in parallel batches, and writes a structured brief. Every insight in the brief has a confidence tag
and the number of postings behind it.

**Write-up:** [WRITEUP.md](WRITEUP.md), covering architecture, human-in-the-loop, failure modes and what's next.

## How it works

```mermaid
graph TD
    START([start]) --> intake
    intake --> assess_request
    assess_request -. unclear .-> clarify["clarify ⏸ interrupt()"]
    clarify --> assess_request
    assess_request -. clear / rounds used up .-> plan_search
    plan_search --> approve_plan["approve_plan ⏸ interrupt()"]
    approve_plan --> fetch_agent
    fetch_agent -. tool calls .-> tools["tools (search_jobs)"]
    tools --> fetch_agent
    fetch_agent -. done .-> collect_and_dedupe
    collect_and_dedupe -. too few, retries left .-> broaden_search
    broaden_search --> fetch_agent
    collect_and_dedupe -. Send per batch .-> analyse_batch
    collect_and_dedupe -. no postings .-> compute_metrics
    analyse_batch --> compute_metrics
    compute_metrics --> write_brief --> finalize --> END([end])
```

| Requirement | Where |
|---|---|
| `StateGraph` with typed state | `scout/state.py` (`ScoutState`, every field commented), `scout/graph.py` |
| Clarify pause: `interrupt()` + `Command(resume=...)` | `nodes.clarify`; resumed in `scout/cli.py` and `api/index.py` |
| Checkpointer | `InMemorySaver` locally, `PostgresSaver` (Supabase) when `DATABASE_URL` is set: `graph.get_app` |
| Decision 1: clarify or skip | `nodes.route_clarity` (at most 2 clarify rounds, then explicit assumptions) |
| Decision 2: enough postings or broaden | `nodes.route_enough` (fewer than 30 postings → broaden, **at most 2 retries**, then continue and say so) |
| Tool calling | `scout/adzuna.py`: `@tool search_jobs`, bound with `bind_tools` in `nodes.fetch_agent`; the model picks titles and pages |
| Structured output | `scout/schemas.py`: Pydantic models via `with_structured_output`; final `MarketBrief` |
| Second pause (approve/edit plan) | `nodes.approve_plan` |
| Parallel batches with `Send` | `nodes.route_enough` → `analyse_batch` (100 postings per batch) |
| Retries / fallback model | `scout/llm.py`: retry with the validation error fed back, Gemini primary → fallback model |
| Long-term memory (`Store`) | `nodes.intake` / `nodes.finalize`: remembers currency and pay period per user. The same Store caches Adzuna responses (24 h) and per-posting analysis (30 days): `scout/cache.py` |
| Web UI | `public/index.html` + `api/index.py` (FastAPI) |

**Design choices**
- **The LLM extracts and Python computes.** Gemini reads postings and returns skills and relevance per posting.
  Counts, medians, quartiles, recency and top employers are computed in `scout/analysis.py`. Confidence tags,
  posting counts, the salary band and the outlook label are set by code, so every number traces back to
  specific postings.
- **Salary hygiene.** Adzuna's estimated salaries (`salary_is_predicted`) are excluded. Hourly and monthly pay
  is converted to annual, then shown in one currency and one period.
- **Confidence thresholds**, by the number of postings behind an insight:
  - **High:** 30 or more postings, and consistent. For pay, consistent means the middle 50% spans no more than 60% of the median.
  - **Medium:** 10–29 postings, or 30 or more that are mixed.
  - **Low:** fewer than 10 postings.
- **Hiring outlook** is a rule over demand signals (postings, distinct employers, recency): see `analysis.hiring_outlook`.

## Setup

Requires Python 3.11+.

```bash
git clone <this repo> && cd <repo>
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in the keys
```

| Variable | Where to get it |
|---|---|
| `GOOGLE_API_KEY` | https://aistudio.google.com/apikey (free tier) |
| `GEMINI_MODEL`, `GEMINI_FALLBACK_MODEL` | Model ids from AI Studio (defaults: `gemini-2.5-flash`, `gemini-2.5-flash-lite`) |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | https://developer.adzuna.com (free) |
| `DATABASE_URL` | Optional. Supabase → Connect → **Session pooler** URI. Leave empty to use in-memory storage. |

## Run

**CLI**:

```bash
python -m scout.cli "Data Analyst, Bangalore"
python -m scout.cli "Engineer, Texas" --save samples/ambiguous_engineer-texas
```

**Web UI and API, locally:**

```bash
uvicorn api.index:app --reload   # open http://127.0.0.1:8000
```

API endpoints:

| Endpoint | Body | What it does |
|---|---|---|
| `POST /api/runs` | `{"request": "...", "user_id": "..."}` | Starts a run |
| `POST /api/runs/{thread_id}/resume` | `{"value": ...}` | Resumes a paused run |
| `GET /api/runs/{thread_id}` | — | Returns the run's current state |

Every response has a `status` of `needs_input` (with the pause payload) or `done` (with the brief).

## Deploy (Vercel + Supabase, free tiers)

1. Create a Supabase project and copy the Session pooler URI. The tables are created automatically on first run.
2. Import this repo in Vercel.
3. Add the variables from `.env.example` under Project → Settings → Environment Variables.
4. Deploy. `public/` is served as the UI, and `api/index.py` serves `/api/*`.

The checkpointer lives in Postgres, so each request runs the graph to its next pause or to the end, and any
serverless instance can resume any thread.
`DAILY_RUN_LIMIT` (default 20) caps new runs per UTC day; the count is kept in the same Postgres store.

**Admin dashboard:** `/admin.html`, unlocked with `ADMIN_TOKEN`. It shows visitors, runs per day and hour, the run journey
(questions → plan review → brief), top roles, locations and countries, outlooks given, errors, and the latest runs.
Only anonymous browser ids are stored, in the same Postgres store (`scout/analytics.py`).

## Samples

`samples/` contains two runs:
- **Clear:** `"Data Analyst, Bangalore"` goes straight through.
- **Ambiguous:** `"Engineer, Texas"` triggers the clarifying pause.

Each run has `brief.json`, `brief.md` and `transcript.md`. The transcript has the questions asked, the answers
and the plan decision.

## Known limitations

- **Adzuna descriptions are truncated** (about 500 characters), so skill counts undercount skills mentioned later in a posting.
- **Pay coverage varies by country.** Many postings don't disclose pay. When fewer than 10 do, no salary band is recommended.
- **Period detection is heuristic.** Hourly and monthly pay is detected from value thresholds and text cues, and can misread unusual postings.
- **No currency conversion.** Pay is reported in the currency Adzuna returns for that country. A different requested currency is noted, not converted.
- **The hiring outlook only sees demand,** not candidate supply. It is a documented heuristic, not a forecast.
- **Recency uses Adzuna's `created` date,** which can reflect a repost rather than the original posting.
- **Free-tier rate limits** (Gemini, Adzuna) can slow or interrupt runs. Retries, a fallback model and deterministic fallbacks keep the run going, and any fallback used is listed in the brief's run notes.
- **Only countries Adzuna covers** can be searched (`scout/config.py`).

Job data by [Adzuna](https://www.adzuna.com).
