"""The Adzuna jobs API, exposed to the model as a LangChain tool."""

import logging
from typing import Annotated, Any

import httpx
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedStore
from langgraph.store.base import BaseStore
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from scout import cache
from scout.config import ADZUNA_COUNTRIES, get_settings

log = logging.getLogger(__name__)
BASE_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
RESULTS_PER_PAGE = 50


def _retryable(e: BaseException) -> bool:
    if isinstance(e, httpx.HTTPStatusError):
        return e.response.status_code == 429 or e.response.status_code >= 500
    return isinstance(e, httpx.TransportError)  # timeouts, connection errors


@retry(retry=retry_if_exception(_retryable), stop=stop_after_attempt(3),
       wait=wait_exponential(multiplier=1, min=2, max=10), reraise=True)
def _get(url: str, params: dict) -> dict:
    with httpx.Client(timeout=httpx.Timeout(15.0, connect=10.0)) as client:
        r = client.get(url, params=params)
        r.raise_for_status()
        return r.json()


def _to_posting(raw: dict) -> dict[str, Any] | None:
    if not raw.get("id") or not raw.get("title"):
        return None
    return {
        "id": str(raw["id"]),
        "title": raw.get("title", "").strip(),
        "company": (raw.get("company") or {}).get("display_name", "") or "",
        "location": (raw.get("location") or {}).get("display_name", "") or "",
        "description": (raw.get("description") or "")[:600],
        "created": raw.get("created"),
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
        "url": raw.get("redirect_url", ""),
    }


def fetch_page(what: str, where: str, country: str, page: int, max_days_old: int,
               store: BaseStore | None = None) -> dict:
    """One Adzuna search page, served from the 24 h cache when possible.
    Returns {"count": total matches, "postings": [...], "cached": bool}."""
    key = cache.query_key(what, where, country, page, max_days_old)
    hit = cache.get_adzuna(store, key)
    if hit is not None:
        return {**hit, "cached": True}
    s = get_settings()
    if not (s.adzuna_app_id and s.adzuna_app_key):
        raise ValueError("Adzuna keys are not configured")
    params = {
        "app_id": s.adzuna_app_id, "app_key": s.adzuna_app_key,
        "results_per_page": RESULTS_PER_PAGE, "title_only": what,
        "max_days_old": max_days_old, "content-type": "application/json",
    }
    if where:
        params["where"] = where
    data = _get(BASE_URL.format(country=country, page=page), params)
    result = {"count": int(data.get("count", 0)),
              "postings": [p for p in (_to_posting(r) for r in data.get("results", [])) if p]}
    cache.put_adzuna(store, key, result)
    return {**result, "cached": False}


@tool(response_format="content_and_artifact")
def search_jobs(what: str, where: str, country: str, page: int = 1, max_days_old: int = 30,
                store: Annotated[BaseStore | None, InjectedStore()] = None) -> tuple[str, list[dict]]:
    """Search real job postings on Adzuna (50 per page) whose title matches `what`.

    Args:
        what: Job title to match, e.g. "data analyst".
        where: City or region, e.g. "Bangalore". Use "" for the whole country.
        country: Two-letter Adzuna country code, e.g. "in", "us", "gb".
        page: Results page, starting at 1. Ask for the next page only if more results exist.
        max_days_old: Only postings from the last N days.
    """
    country = country.strip().lower()
    if country not in ADZUNA_COUNTRIES:
        return f"ERROR: country '{country}' is not supported by Adzuna. Supported: {', '.join(ADZUNA_COUNTRIES)}.", []
    page = max(1, min(int(page), 10))
    max_days_old = max(1, min(int(max_days_old), 90))
    try:
        data = fetch_page(what.strip()[:80], where.strip()[:80], country, page, max_days_old, store)
    except httpx.HTTPStatusError as e:
        log.warning("Adzuna HTTP %s for %r", e.response.status_code, what)
        return f"ERROR: Adzuna returned HTTP {e.response.status_code} for '{what}' (page {page}).", []
    except Exception as e:  # timeouts after retries, bad JSON, missing keys
        log.warning("Adzuna call failed for %r: %s", what, e)
        return f"ERROR: Adzuna request failed for '{what}' (page {page}): {type(e).__name__}: {e}", []

    postings = data["postings"]
    more = data["count"] > page * RESULTS_PER_PAGE
    sample = "; ".join(p["title"] for p in postings[:5])
    summary = (f"'{what}' in '{where or country.upper()}', page {page}: {len(postings)} postings returned, "
               f"{data['count']} total matches, more pages available: {'yes' if more else 'no'}"
               f"{' (cached)' if data.get('cached') else ''}. Sample titles: {sample}")
    return summary, postings
