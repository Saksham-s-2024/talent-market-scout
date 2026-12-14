"""Pydantic models: what the LLM must return, and the final market brief."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Seniority = Literal["any", "intern", "junior", "mid", "senior", "lead"]
WorkMode = Literal["any", "remote", "hybrid", "onsite"]
PayPeriod = Literal["annual", "monthly", "hourly"]
Confidence = Literal["High", "Medium", "Low"]
OutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]
Dimension = Literal["demand", "compensation", "skills"]


# ---------- intake & clarification ----------

class HiringRequest(BaseModel):
    role: str = Field(description="The job role, cleaned up, e.g. 'Software Engineer'.")
    location: str = Field(description="City or region as the user means it, e.g. 'Austin, Texas'. Empty for the whole country.")
    country: str | None = Field(None, description="Two-letter Adzuna country code (e.g. 'in', 'us', 'gb') or null if unknown/unsupported.")
    seniority: Seniority = "any"
    work_mode: WorkMode = "any"
    currency: str | None = Field(None, description="ISO currency code only if the user asked for one, else null.")
    pay_period: PayPeriod | None = Field(None, description="Pay period only if the user asked for one, else null.")
    other_details: str | None = Field(None, description="Any other detail the user gave, else null.")


class ClarityCheck(BaseModel):
    request: HiringRequest = Field(description="The request as understood so far, including any answers already given.")
    is_clear: bool = Field(description="True only if role and location are specific enough to search for.")
    ambiguities: list[str] = Field(default_factory=list, description="What is still unclear. Empty if clear.")
    questions: list[str] = Field(default_factory=list, description="1-3 short, targeted questions for the user. Empty if clear.")
    fallback_assumptions: list[str] = Field(default_factory=list, description="What you would assume for each ambiguity if the user cannot answer.")

    @field_validator("questions")
    @classmethod
    def _max_three(cls, v: list[str]) -> list[str]:
        return [q for q in v if q.strip()][:3]


class QA(BaseModel):
    question: str
    answer: str


# ---------- search plan ----------

class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="1-4 job titles to search for, most specific first.")
    location: str = Field(description="Adzuna 'where' value: a city or region. Empty string searches the whole country.")
    country: str = Field(description="Two-letter Adzuna country code.")
    max_days_old: int = Field(30, description="Only postings from the last N days (7-90).")
    target_postings: int = Field(100, description="How many postings to aim for (30-300).")

    @field_validator("title_variants")
    @classmethod
    def _titles(cls, v: list[str]) -> list[str]:
        v = [t.strip()[:80] for t in v if t and t.strip()][:4]
        if not v:
            raise ValueError("at least one title variant is required")
        return v

    @field_validator("country")
    @classmethod
    def _country(cls, v: str) -> str:
        return v.strip().lower()

    @field_validator("max_days_old")
    @classmethod
    def _days(cls, v: int) -> int:
        return max(7, min(int(v), 90))

    @field_validator("target_postings")
    @classmethod
    def _target(cls, v: int) -> int:
        return max(30, min(int(v), 300))


# ---------- postings & analysis ----------

class Posting(BaseModel):
    id: str
    title: str
    company: str = ""
    location: str = ""
    description: str = ""
    created: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    url: str = ""


class PostingSkills(BaseModel):
    posting_id: str
    relevant: bool = Field(description="False if the posting is clearly a different role from the one requested.")
    skills: list[str] = Field(default_factory=list, description="Skills, tools and technologies the posting asks for, using standard names.")


class BatchExtraction(BaseModel):
    postings: list[PostingSkills]


class CountItem(BaseModel):
    name: str
    count: int


class SalaryStats(BaseModel):
    currency: str
    period: PayPeriod
    disclosed_count: int
    disclosure_share: float
    median: float | None = None
    p25: float | None = None
    p75: float | None = None


class MarketMetrics(BaseModel):
    """Every number in the brief comes from here, computed in Python from the postings."""
    postings_fetched: int
    relevant_postings: int
    posted_last_7d: int
    posted_last_30d: int
    distinct_employers: int
    top_employers: list[CountItem]
    salary: SalaryStats
    postings_listing_skills: int = Field(description="Relevant postings whose (truncated) text names at least one skill.")
    top_skills: list[CountItem]
    outlook: OutlookLabel
    outlook_drivers: list[str]
    notes: list[str] = Field(default_factory=list)


# ---------- the brief ----------

class InsightDraft(BaseModel):
    dimension: Dimension
    finding: str = Field(description="One specific finding, quoting numbers from the metrics only.")
    skill: str | None = Field(None, description="If the finding is about one skill, its exact name from top_skills, else null.")


class BriefDraft(BaseModel):
    """What the LLM writes. Numbers, confidence and outlook label are set by code, not here."""
    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[InsightDraft] = Field(description="4-7 findings covering demand, compensation and skills.")
    suggested_job_title: str
    outlook_reason: str = Field(description="One line explaining the given hiring outlook label.")


class Insight(BaseModel):
    dimension: Dimension
    finding: str
    confidence: Confidence
    postings_count: int = Field(description="Number of postings this finding rests on.")


class SalaryBand(BaseModel):
    min: float
    max: float
    currency: str
    period: PayPeriod
    basis: str


class Recommendations(BaseModel):
    job_title: str
    salary_band: SalaryBand | None
    lead_skills: list[str]


class HiringOutlook(BaseModel):
    label: OutlookLabel
    reason: str


class RunNotes(BaseModel):
    clarifications: list[QA]
    searches_run: list[str]
    postings_fetched: int
    postings_analysed: int
    retries: int
    assumptions: list[str]
    errors: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: datetime
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
