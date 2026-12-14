"""MarketBrief -> readable Markdown."""

from scout.schemas import MarketBrief


def _money(v: float, currency: str) -> str:
    return f"{v:,.0f} {currency}"


def render_markdown(b: MarketBrief) -> str:
    r, notes = b.recommendations, b.run_notes
    lines = [
        f"# Talent Market Brief: {b.role}, {b.location}",
        f"_Generated {b.generated_at:%Y-%m-%d %H:%M} UTC from {notes.postings_analysed} analysed postings (Adzuna)._",
        "",
        "## Summary",
        b.summary,
        "",
        f"## Hiring outlook: **{b.hiring_outlook.label}**",
        b.hiring_outlook.reason,
        "",
        "## Insights",
        "| Confidence | Area | Finding | Postings |",
        "|---|---|---|---|",
    ]
    lines += [f"| {i.confidence} | {i.dimension} | {i.finding.replace('|', '/')} | {i.postings_count} |" for i in b.insights]
    lines += ["", "## Recommendations", f"- **Job title:** {r.job_title}"]
    if r.salary_band:
        s = r.salary_band
        lines.append(f"- **Salary band:** {_money(s.min, s.currency)} to {_money(s.max, s.currency)} "
                     f"per {s.period.replace('ly', '').replace('annual', 'year')} ({s.basis})")
    else:
        lines.append("- **Salary band:** not enough disclosed pay to recommend a band")
    lines.append(f"- **Lead the job description with:** {', '.join(r.lead_skills) or 'n/a'}")
    lines += ["", "## Run notes",
              f"- Postings fetched: {notes.postings_fetched}; analysed (relevant): {notes.postings_analysed}; "
              f"broadened retries: {notes.retries}"]
    if notes.clarifications:
        lines.append("- Questions asked:")
        lines += [f"  - **Q:** {qa.question}  \n    **A:** {qa.answer}" for qa in notes.clarifications]
    else:
        lines.append("- Questions asked: none (request was clear)")
    if notes.searches_run:
        lines.append("- Searches run:")
        lines += [f"  - {s}" for s in notes.searches_run]
    if notes.assumptions:
        lines.append("- Assumptions:")
        lines += [f"  - {a}" for a in notes.assumptions]
    if notes.errors:
        lines.append("- Errors handled:")
        lines += [f"  - {e}" for e in notes.errors]
    return "\n".join(lines) + "\n"
