"""Command-line runner. Handles both pauses interactively and can save a run to samples/.

    python -m scout.cli "Data Analyst, Bangalore" --save samples/clear_data-analyst-bangalore
"""

import argparse
import json
import logging
import uuid
from pathlib import Path

from langgraph.types import Command

from scout.config import missing_keys
from scout.llm import LLMConfigError
from scout.graph import get_app, run_config


def ask_clarify(payload: dict) -> list[str]:
    print("\nThe agent needs a few details:")
    return [input(f"  {q}\n  > ").strip() for q in payload["questions"]]


def ask_plan(payload: dict) -> dict:
    plan = payload["plan"]
    print("\nProposed search plan:")
    for k, v in plan.items():
        print(f"  {k}: {v}")
    choice = input("Press Enter to approve, or type 'e' to edit: ").strip().lower()
    if choice != "e":
        return {"action": "approve"}
    edits: dict = {}
    titles = input(f"  title_variants (comma-separated) [{', '.join(plan['title_variants'])}]: ").strip()
    if titles:
        edits["title_variants"] = [t.strip() for t in titles.split(",")]
    for field in ("location", "max_days_old", "target_postings"):
        value = input(f"  {field} [{plan[field]}]: ").strip()
        if value:
            edits[field] = value
    return {"action": "edit", "plan": edits}


def main() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("request", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--user", default="cli-user", help="User id for remembered preferences")
    parser.add_argument("--thread", default=None, help="Thread id (defaults to a new one)")
    parser.add_argument("--save", default=None, help="Folder to write brief.json, brief.md, transcript.md")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if missing := missing_keys():
        raise SystemExit(f"Missing {', '.join(missing)} in .env. Copy .env.example to .env and add your free keys "
                         "(see README > Setup).")

    app = get_app()
    thread_id = args.thread or str(uuid.uuid4())
    config = run_config(thread_id)
    transcript = [f"# Transcript\n\n**Request:** {args.request}\n\n**Thread:** {thread_id}\n"]

    try:
        print(f"Thread {thread_id}: working...")
        result = app.invoke({"raw_request": args.request, "user_id": args.user}, config)
        while "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            if payload["type"] == "clarify":
                answers = ask_clarify(payload)
                transcript.append("## Clarifying questions (pause 1)\n")
                transcript += [f"- **Q:** {q}\n  **A:** {a}" for q, a in zip(payload["questions"], answers)]
                resume = answers
            else:
                resume = ask_plan(payload)
                transcript.append("\n## Search plan (pause 2)\n")
                transcript.append(f"```json\n{json.dumps(payload['plan'], indent=2)}\n```\n\n**Decision:** {json.dumps(resume)}\n")
            print("Working...")
            result = app.invoke(Command(resume=resume), config)

    except LLMConfigError as e:
        raise SystemExit(str(e))

    markdown = result["brief_markdown"]
    print("\n" + markdown)
    if args.save:
        out = Path(args.save)
        out.mkdir(parents=True, exist_ok=True)
        (out / "brief.json").write_text(result["brief"].model_dump_json(indent=2))
        (out / "brief.md").write_text(markdown)
        if len(transcript) == 1:
            transcript.append("No clarifying questions were asked: the request was clear.\n")
        (out / "transcript.md").write_text("\n".join(transcript) + "\n")
        print(f"Saved to {out}/")


if __name__ == "__main__":
    main()
