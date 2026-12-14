# Talent Market Scout: Write-up

## Architecture
A LangGraph `StateGraph` of single-purpose nodes:
**intake → assess_request ⇄ clarify → plan_search → approve_plan → fetch_agent ⇄ tools → collect_and_dedupe → (broaden_search ↺ | analyse_batch ×N via `Send`) → compute_metrics → write_brief → finalize**.

**Routing.** Pure-function routers make the two required decisions:
- `route_clarity`: is the request clear enough to search?
- `route_enough`: are there at least 30 postings? If not, broaden and refetch, at most twice, then continue and say so.

**Tool calling.** Gemini is bound to `@tool search_jobs` (Adzuna) and chooses the titles and pages; the searches in each turn run in parallel. The tool returns `content_and_artifact`: the model sees a one-line summary, and the full postings go into state, which keeps prompts small.

**State** is a typed dict:
- the parsed request and an append-only Q&A log
- the plan and tool messages
- postings keyed by Adzuna id, so dedupe is idempotent across retries
- the metrics and the brief

Each loop has a counter, so every path terminates.

**The LLM extracts and Python computes.** Gemini parses the request, plans, extracts skills and relevance per posting, and writes prose. Code computes the counts, median and middle 50% of pay, the share that disclose pay, recency, the confidence tags, the salary band and the outlook label, then overwrites the brief's numeric fields. That's why the numbers trace back to postings.

**Confidence tags:**
- **High:** 30 or more postings and consistent.
- **Medium:** 10–29 postings.
- **Low:** fewer than 10.

Around 30 postings, medians and shares stop moving much; under 10 is anecdotal.

**Persistence.** A Postgres checkpointer and `Store` on Supabase (in-memory locally). The Store holds:
- user preferences such as currency and pay period (long-term memory)
- a 24-hour cache of Adzuna responses
- a 30-day cache of per-posting analysis

With the cache, repeat searches drop from about 21 seconds to about 9 and make no Adzuna or analysis calls.

## Human-in-the-loop
Two `interrupt()` pauses:
1. **`clarify`:** 1–3 targeted questions when the role or place is ambiguous ("Engineer, Texas").
2. **`approve_plan`:** approve or edit the plan before anything is fetched.

State is checkpointed per `thread_id`. The CLI or UI resumes with `Command(resume=answers)` on the same thread, and the paused node re-runs from its start. Those nodes do nothing before `interrupt()`, so re-running is safe.

Because the checkpointer is Postgres, any process can resume any thread, so a stateless API works.

If an answer is still vague, the agent asks once more, then proceeds with assumptions it records in the run notes.

## Failure modes
- **Skills are undercounted.** Adzuna returns about 500 characters of each description, often boilerplate. In the Bangalore sample, only 15 of 54 postings name a skill, so skill findings are shares of those postings and usually Low.
- **Pay data is thin, and period detection is a heuristic.** In Bangalore, only 3 of 54 postings disclose pay, so no band is given. Hourly and monthly pay is detected by thresholds and text cues. There is no currency conversion.
- **The outlook sees demand, not supply.** The rule: under 10 postings after broadening means *Hard to fill*, 15 or more employers means *Competitive*, otherwise *Favourable*. Talent scarcity is inferred, not measured.
- **Numbers in the prose aren't verified.** Tags, counts and the band are set by code, but the sentences are LLM-written and could misquote a metric.
- **Coverage is limited to Adzuna's 19 countries.** A request elsewhere (e.g. Tokyo) is asked about, then reported as a coverage gap with no fetching, never as a market finding.
- **Judgement calls can be wrong.** The relevance and ambiguity calls come from the LLM. The title-only search misses unusual titles. The `created` date may be a repost date.
- **The Gemini free tier returned frequent 503 and 429 errors.** The agent waits and retries, then switches to the fallback model, and for analysis finally falls back to keyword matching, which lowers skill quality. Every fallback is listed in the run notes, and runs don't crash.

## What's next
1. Check every number in the prose against the metrics, and link each insight to its postings.
2. Use a source with full descriptions that its terms allow us to process.
3. Add supply-side signals, such as candidate profiles or time-to-fill, to the outlook.
4. Build an evaluation set of 30 or more requests with expected behaviour, run on every prompt change.
5. Add dated currency conversion, and rate limits plus a daily cap on the deployed app.
