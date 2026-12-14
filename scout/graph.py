"""Builds the LangGraph StateGraph and picks the checkpointer/store (in-memory locally, Supabase Postgres when DATABASE_URL is set)."""

import atexit
from functools import lru_cache

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.memory import InMemoryStore

from scout import nodes, schemas
from scout.adzuna import search_jobs
from scout.config import get_settings
from scout.state import ScoutState


def build_graph() -> StateGraph:
    g = StateGraph(ScoutState)
    g.add_node("intake", nodes.intake)
    g.add_node("assess_request", nodes.assess_request)
    g.add_node("clarify", nodes.clarify)
    g.add_node("plan_search", nodes.plan_search)
    g.add_node("approve_plan", nodes.approve_plan)
    g.add_node("fetch_agent", nodes.fetch_agent)
    g.add_node("tools", ToolNode([search_jobs]))
    g.add_node("collect_and_dedupe", nodes.collect_and_dedupe)
    g.add_node("broaden_search", nodes.broaden_search)
    g.add_node("analyse_batch", nodes.analyse_batch)
    g.add_node("compute_metrics", nodes.compute_metrics_node)
    g.add_node("write_brief", nodes.write_brief)
    g.add_node("finalize", nodes.finalize)

    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_request")
    g.add_conditional_edges("assess_request", nodes.route_clarity, ["clarify", "plan_search"])
    g.add_edge("clarify", "assess_request")
    g.add_edge("plan_search", "approve_plan")
    g.add_edge("approve_plan", "fetch_agent")
    g.add_conditional_edges("fetch_agent", nodes.route_fetch, ["tools", "collect_and_dedupe"])
    g.add_edge("tools", "fetch_agent")
    g.add_conditional_edges("collect_and_dedupe", nodes.route_enough,
                            ["broaden_search", "analyse_batch", "compute_metrics"])
    g.add_edge("broaden_search", "fetch_agent")
    g.add_edge("analyse_batch", "compute_metrics")
    g.add_edge("compute_metrics", "write_brief")
    g.add_edge("write_brief", "finalize")
    g.add_edge("finalize", END)
    return g


def serializer() -> JsonPlusSerializer:
    """Allow our own Pydantic state types to be loaded back from checkpoints (and nothing else unexpected)."""
    allowed = [("scout.schemas", name) for name, obj in vars(schemas).items()
               if isinstance(obj, type) and issubclass(obj, schemas.BaseModel) and obj.__module__ == "scout.schemas"]
    return JsonPlusSerializer(allowed_msgpack_modules=allowed)


@lru_cache
def get_app():
    """Compiled graph with persistence. One instance per process."""
    url = get_settings().database_url
    if url:
        from langgraph.checkpoint.postgres import PostgresSaver
        from langgraph.store.postgres import PostgresStore
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        pool = ConnectionPool(url, min_size=1, max_size=4, open=True,
                              kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row})
        atexit.register(pool.close)
        checkpointer, store = PostgresSaver(pool, serde=serializer()), PostgresStore(pool)
        checkpointer.setup()  # idempotent: creates/migrates tables on first use
        store.setup()
    else:
        checkpointer, store = InMemorySaver(serde=serializer()), InMemoryStore()
    return build_graph().compile(checkpointer=checkpointer, store=store)


def run_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id},
            "max_concurrency": get_settings().max_concurrency,
            "recursion_limit": 80}
