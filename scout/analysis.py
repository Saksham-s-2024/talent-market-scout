"""Deterministic analysis: dedupe, salary normalisation, skill counting, confidence and outlook.

The LLM never computes numbers. It extracts skills per posting; everything countable is done here,
so every figure in the brief traces back to specific postings.
"""

import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Iterable

from scout.config import ADZUNA_COUNTRIES, get_settings
from scout.schemas import BatchExtraction, Confidence, CountItem, MarketMetrics, OutlookLabel, SalaryStats

# ---------------- dedupe ----------------

def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def dedupe(postings: Iterable[dict]) -> dict[str, dict]:
    """Drop repeats by Adzuna id, then by (title, company, location) for reposts under a new id."""
    by_id: dict[str, dict] = {}
    seen: set[tuple] = set()
    for p in postings:
        if p["id"] in by_id:
            continue
        fp = (_norm(p["title"]), _norm(p["company"]), _norm(p["location"]))
        if fp in seen:
            continue
        seen.add(fp)
        by_id[p["id"]] = p
    return by_id


# ---------------- salary ----------------

HOURS_PER_YEAR = 2080
# Below these annual-looking values a figure is treated as hourly / monthly, per currency.
# (hourly_below, monthly_below). Currencies not listed default to the USD-like row.
PERIOD_THRESHOLDS = {
    "INR": (2_000, 150_000),
    "BRL": (300, 30_000), "MXN": (1_000, 100_000), "ZAR": (1_000, 80_000), "PLN": (300, 25_000),
}
DEFAULT_THRESHOLDS = (200, 15_000)
HOURLY_TEXT = re.compile(r"per hour|an hour|/\s?hr\b|/\s?hour|hourly", re.I)
MONTHLY_TEXT = re.compile(r"per month|a month|/\s?month|monthly|\bp\.?m\.?\b", re.I)


def annual_salary(p: dict, currency: str) -> float | None:
    """Midpoint of disclosed pay, converted to annual. None if not disclosed or Adzuna-estimated."""
    if p.get("salary_is_predicted"):
        return None  # Adzuna's own estimate, not employer-disclosed pay
    lo, hi = p.get("salary_min"), p.get("salary_max")
    values = [float(v) for v in (lo, hi) if isinstance(v, (int, float)) and v > 0]
    if not values:
        return None
    value = sum(values) / len(values)
    text = f"{p.get('title', '')} {p.get('description', '')}"
    hourly_below, monthly_below = PERIOD_THRESHOLDS.get(currency, DEFAULT_THRESHOLDS)
    if HOURLY_TEXT.search(text) or value < hourly_below:
        return value * HOURS_PER_YEAR
    if MONTHLY_TEXT.search(text) or value < monthly_below:
        return value * 12
    return value


def to_period(annual: float, period: str) -> float:
    return {"annual": annual, "monthly": annual / 12, "hourly": annual / HOURS_PER_YEAR}[period]


def salary_stats(postings: list[dict], currency: str, period: str) -> tuple[SalaryStats, list[str]]:
    notes: list[str] = []
    values = [v for v in (annual_salary(p, currency) for p in postings) if v is not None]
    if len(values) >= 5:  # drop obvious data errors, far from the middle
        med = statistics.median(values)
        kept = [v for v in values if med / 5 <= v <= med * 5]
        if len(kept) < len(values):
            notes.append(f"Dropped {len(values) - len(kept)} salary outlier(s) more than 5x away from the median.")
        values = kept
    n = len(postings)
    stats = SalaryStats(currency=currency, period=period, disclosed_count=len(values),
                        disclosure_share=round(len(values) / n, 3) if n else 0.0)
    if values:
        stats.median = round(to_period(statistics.median(values), period), 2)
        if len(values) >= 4:
            q1, _, q3 = statistics.quantiles(values, n=4)
            stats.p25, stats.p75 = round(to_period(q1, period), 2), round(to_period(q3, period), 2)
    return stats, notes


# ---------------- skills ----------------

# Spelling variants -> one canonical name. Keys are normalised (lowercase, no spaces/punctuation).
SKILL_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "ts": "TypeScript", "typescript": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js", "react": "React", "reactjs": "React",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes", "aws": "AWS", "amazonwebservices": "AWS",
    "gcp": "Google Cloud", "googlecloud": "Google Cloud", "googlecloudplatform": "Google Cloud",
    "azure": "Azure", "microsoftazure": "Azure", "excel": "Excel", "msexcel": "Excel",
    "microsoftexcel": "Excel", "advancedexcel": "Excel", "powerbi": "Power BI", "msPowerbi": "Power BI",
    "microsoftpowerbi": "Power BI", "tableau": "Tableau", "python": "Python", "python3": "Python",
    "sql": "SQL", "mysql": "MySQL", "mssql": "SQL Server", "sqlserver": "SQL Server",
    "ml": "Machine Learning", "machinelearning": "Machine Learning", "ai": "AI",
    "artificialintelligence": "AI", "golang": "Go", "go": "Go", "c#": "C#", "csharp": "C#",
    "c++": "C++", "cpp": "C++", "ci/cd": "CI/CD", "cicd": "CI/CD", "gitlab": "GitLab", "git": "Git",
    "autocad": "AutoCAD", "solidworks": "SolidWorks", "communication": "Communication",
    "communicationskills": "Communication",
}
# Lower-cased keys, built once.
SKILL_ALIASES = {k.lower(): v for k, v in SKILL_ALIASES.items()}


def skill_key(skill: str) -> str:
    s = skill.strip().lower()
    s = re.sub(r"\s*\(.*?\)\s*", "", s)                       # drop "(advanced)" etc.
    s = re.sub(r"\b(skills?|programming|language)\b", "", s)  # "python programming" -> "python"
    return re.sub(r"[\s.\-_]+", "", s)


def canonical_skill(skill: str) -> str:
    key = skill_key(skill)
    return SKILL_ALIASES.get(key) or SKILL_ALIASES.get(skill.strip().lower()) or skill.strip()


def count_skills(results: list[BatchExtraction], relevant_ids: set[str]) -> Counter:
    """Count each skill once per posting, after merging spelling variants."""
    counts: Counter = Counter()
    display: dict[str, str] = {}
    for batch in results:
        for ps in batch.postings:
            if ps.posting_id not in relevant_ids:
                continue
            keys = set()
            for raw in ps.skills:
                if not raw or len(raw) > 40:
                    continue
                name = canonical_skill(raw)
                k = skill_key(name)
                display.setdefault(k, name)
                keys.add(k)
            counts.update(keys)
    return Counter({display[k]: c for k, c in counts.items()})


# ---------------- confidence & outlook ----------------

def confidence_for(count: int, consistent: bool = True) -> Confidence:
    """High: >=30 postings and consistent. Medium: 10-29, or >=30 but mixed. Low: <10."""
    s = get_settings()
    if count >= s.high_confidence_min:
        return "High" if consistent else "Medium"
    if count >= s.medium_confidence_min:
        return "Medium"
    return "Low"


def salary_consistent(stats: SalaryStats) -> bool:
    """Middle 50% spread within 60% of the median counts as consistent."""
    if not (stats.median and stats.p25 and stats.p75):
        return False
    return (stats.p75 - stats.p25) / stats.median <= 0.6


def hiring_outlook(relevant: int, distinct_employers: int, last_7d: int, retries: int) -> tuple[OutlookLabel, list[str]]:
    """Rule-based label from demand signals in the postings. We see demand only, not candidate supply.

    Hard to fill: under 10 postings even after broadening. A niche role: the talent pool is likely small.
    Competitive:  15+ distinct employers chasing the same profile.
    Favourable:   otherwise; demand is modest and concentrated in few employers.
    """
    weekly_share = last_7d / relevant if relevant else 0.0
    drivers = [f"{relevant} relevant postings", f"{distinct_employers} distinct employers",
               f"{weekly_share:.0%} posted in the last 7 days"]
    if relevant < 10 and retries > 0:
        return "Hard to fill", drivers + ["very few postings even after broadening: niche role, likely a small talent pool"]
    if distinct_employers >= 15:
        return "Competitive", drivers + ["many employers chasing the same profile"]
    return "Favourable", drivers + ["modest demand from few employers"]


# ---------------- metrics ----------------

def _age_days(created: str | None, now: datetime) -> float | None:
    if not created:
        return None
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return (now - dt).total_seconds() / 86400


def compute_metrics(postings: dict[str, dict], results: list[BatchExtraction], country: str,
                    period: str, retries: int) -> MarketMetrics:
    flagged_irrelevant = {ps.posting_id for b in results for ps in b.postings if not ps.relevant}
    relevant = [p for pid, p in postings.items() if pid not in flagged_irrelevant]
    relevant_ids = {p["id"] for p in relevant}
    notes: list[str] = []
    if flagged_irrelevant:
        notes.append(f"{len(flagged_irrelevant & postings.keys())} fetched postings were judged a different role and excluded.")

    now = datetime.now(timezone.utc)
    ages = [a for a in (_age_days(p.get("created"), now) for p in relevant) if a is not None]
    last_7 = sum(1 for a in ages if a <= 7)
    last_30 = sum(1 for a in ages if a <= 30)

    employers = Counter(p["company"] for p in relevant if p.get("company"))
    currency = ADZUNA_COUNTRIES.get(country, "USD")
    salary, salary_notes = salary_stats(relevant, currency, period)
    notes += salary_notes
    skills = count_skills(results, relevant_ids)

    label, drivers = hiring_outlook(len(relevant), len(employers), last_7, retries)
    with_skills = sum(1 for b in results for ps in b.postings if ps.posting_id in relevant_ids and ps.skills)
    return MarketMetrics(
        postings_fetched=len(postings),
        relevant_postings=len(relevant),
        posted_last_7d=last_7,
        posted_last_30d=last_30,
        distinct_employers=len(employers),
        top_employers=[CountItem(name=n, count=c) for n, c in employers.most_common(5)],
        salary=salary,
        postings_listing_skills=with_skills,
        top_skills=[CountItem(name=n, count=c) for n, c in skills.most_common(10)],
        outlook=label,
        outlook_drivers=drivers,
        notes=notes,
    )


def keyword_skills(posting: dict[str, Any]) -> list[str]:
    """Fallback skill extraction when the LLM is unavailable: match known skill names in the text."""
    text = f" {_norm(posting.get('title', ''))} {_norm(posting.get('description', ''))} "
    found = {canon for alias, canon in SKILL_ALIASES.items()
             if len(_norm(alias)) > 2 and f" {_norm(alias)} " in text}
    return sorted(found)
