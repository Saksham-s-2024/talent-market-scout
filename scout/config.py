"""Settings loaded from environment / .env, plus the tunable thresholds the agent uses."""

from functools import lru_cache

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# Countries the Adzuna API covers, with the currency its salaries come back in.
ADZUNA_COUNTRIES: dict[str, str] = {
    "gb": "GBP", "us": "USD", "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL",
    "ca": "CAD", "ch": "CHF", "de": "EUR", "es": "EUR", "fr": "EUR", "in": "INR",
    "it": "EUR", "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD",
    "za": "ZAR",
}

CURRENCY_SYMBOLS: dict[str, str] = {
    "GBP": "£", "USD": "$", "INR": "₹", "EUR": "€", "AUD": "A$", "CAD": "C$", "NZD": "NZ$",
    "SGD": "S$", "CHF": "CHF ", "BRL": "R$", "MXN": "MX$", "PLN": "zł ", "ZAR": "R",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    # Keys / connections
    google_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_fallback_model: str = "gemini-2.5-flash-lite"
    adzuna_app_id: str = ""
    adzuna_app_key: str = ""
    database_url: str = ""  # empty -> in-memory checkpointer + store

    # Loop bounds
    max_clarify_rounds: int = 2   # clarify pauses before we proceed with stated assumptions
    max_retries: int = 2          # broaden-and-refetch retries (assessment rule: at most twice)
    max_tool_calls_per_round: int = 6

    # Data thresholds
    min_postings: int = 30        # below this we broaden the search
    batch_size: int = 100         # postings per LLM analysis batch (>200 postings -> 3+ batches)
    admin_token: str = ""           # unlocks /admin.html; empty = admin page disabled
    daily_run_limit: int = 20     # new runs per UTC day on a shared deployment; 0 = no limit
    max_concurrency: int = 2      # parallel batches, kept low for Gemini free-tier rate limits

    # Confidence thresholds: number of postings behind an insight
    high_confidence_min: int = 30
    medium_confidence_min: int = 10


# Also put .env into the process environment, so libraries that read it directly
# (LangSmith tracing: LANGSMITH_TRACING / LANGSMITH_API_KEY / LANGSMITH_PROJECT) see it. Real env vars win.
load_dotenv(override=False)


@lru_cache
def get_settings() -> Settings:
    return Settings()


def missing_keys() -> list[str]:
    """Required settings that are empty, so the CLI/API can say so plainly instead of failing mid-run."""
    s = get_settings()
    required = {"GOOGLE_API_KEY": s.google_api_key, "ADZUNA_APP_ID": s.adzuna_app_id, "ADZUNA_APP_KEY": s.adzuna_app_key}
    return [name for name, value in required.items() if not value]
