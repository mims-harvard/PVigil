"""Command line entry point.

    python -m pvigil --model <name> "Is this reaction expected for drug X?"
    python -m pvigil --model <name> --case case.txt --options "Yes,No,Cannot be determined" "..."
    python -m pvigil --model <name> --json "..."

Needs a served model and a running PVAtlas; see guide/configuration.md.
"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pvigil", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", help="the assessment question")
    ap.add_argument("--model", required=True, help="model name as the endpoint knows it")
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint")
    ap.add_argument("--atlas-url", default=None, help="PVAtlas base URL")
    ap.add_argument("--case", default="", help="report narrative, or a file containing it")
    ap.add_argument("--options", default="", help="comma-separated options for a multiple-choice task")
    ap.add_argument("--task-name", default="", help="task type, when known")
    ap.add_argument("--max-turns", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = ap.parse_args(argv)

    from .inference import PVigil

    case = args.case
    if case:
        try:
            with open(case, encoding="utf-8") as f:
                case = f.read()
        except OSError:
            pass  # not a path; treat it as the narrative itself

    options = [o.strip() for o in args.options.split(",") if o.strip()]

    try:
        agent = PVigil(model=args.model, base_url=args.base_url,
                       atlas_url=args.atlas_url, max_turns=args.max_turns,
                       temperature=args.temperature)
    except ValueError as e:
        print(f"pvigil: {e}", file=sys.stderr)
        return 2

    result = agent.answer(args.question, case=case, options=options,
                          task_name=args.task_name)

    if args.json:
        print(json.dumps({
            "answer": result.answer,
            "option": result.option,
            "turns": result.turns,
            "finished": result.finished,
            "steps": [{"text": s.text, "records": s.records, "supported": s.supported}
                      for s in result.steps],
            "actions": result.actions,
            "records": result.records,
        }, indent=2, ensure_ascii=False))
        return 0

    if not result.finished:
        print("No answer: the episode reached the turn limit.\n", file=sys.stderr)

    for i, step in enumerate(result.steps, 1):
        mark = "" if step.supported is not False else "  [cites a record no query returned]"
        print(f"{i}. {step.text}")
        if step.records:
            print(f"   records: {', '.join(step.records)}{mark}")
    if result.steps:
        print()
    print(result.answer or "(no answer)")
    print(f"\n{len(result.actions)} queries, {result.turns} turns, "
          f"{len(result.cited)} records cited")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
