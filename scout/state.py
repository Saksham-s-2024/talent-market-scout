"""The typed graph state. Every field is listed with why it exists."""

from operator import add
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages

from scout.schemas import BatchExtraction, ClarityCheck, MarketBrief, MarketMetrics, QA, SearchPlan


class ScoutState(TypedDict, total=False):
    # --- input ---
    raw_request: str                       # exactly what the user typed
    user_id: str                           # key for long-term preferences in the Store
    preferences: dict[str, Any]            # loaded from the Store at intake

    # --- clarification (HITL pause 1) ---
    clarity: ClarityCheck                  # latest reading of the request; holds the parsed HiringRequest
    clarifications: Annotated[list[QA], add]   # every question asked and the answer given
    clarify_rounds: int                    # how many times we paused to ask (bounded)
    assumptions: Annotated[list[str], add]     # what we assumed instead of asking

    # --- planning (HITL pause 2) and fetching ---
    search_plan: SearchPlan                # current plan; replaced when edited or broadened
    messages: Annotated[list[AnyMessage], add_messages]  # fetch agent <-> search_jobs tool conversation
    round_tool_calls: int                  # tool calls in the current fetch round (bounded)
    retry_count: int                       # broaden-and-refetch retries used (max 2)
    postings: dict[str, Any]               # deduplicated postings keyed by Adzuna id
    errors: Annotated[list[str], add]      # failures we survived, shown in run notes

    # --- analysis ---
    batch_results: Annotated[list[BatchExtraction], add]  # one entry per parallel batch (Send fan-in)
    metrics: MarketMetrics                 # numbers computed in Python from the postings

    # --- output ---
    brief: MarketBrief                     # structured brief (-> JSON)
    brief_markdown: str                    # rendered brief (-> Markdown)


class BatchInput(TypedDict):
    """Payload each parallel analyse_batch task receives through Send."""
    batch: list[dict[str, Any]]
    batch_id: int
    role: str
