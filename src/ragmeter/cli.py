"""Command line: `ragmeter report` and `ragmeter compare`.

    ragmeter report results.json --html report.html
    ragmeter compare baseline.json results.json --max-drop 0.05 \
        --systems "Hybrid + rerank" --metrics hit_rate,mrr --html report.html

Exit codes: 0 = passed, 1 = a gated score dropped by more than --max-drop, 2 = bad input.
"""
import argparse
import sys
from pathlib import Path

from ragmeter.report import compare, html_report, load_results, markdown_summary


def _split(text):
    return [part.strip() for part in text.split(",") if part.strip()] if text else None


def _write(path, text, mode="w"):
    """Write (or with mode="a", append) text to path. Does nothing if path is empty."""
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, mode, encoding="utf-8") as f:
            f.write(text)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ragmeter", description="Report and compare RAG eval results.")
    sub = parser.add_subparsers(dest="command", required=True)

    rep = sub.add_parser("report", help="Write an HTML report for one results file.")
    rep.add_argument("results")
    rep.add_argument("--html", default="ragmeter-report.html")
    rep.add_argument("--title", default="ragmeter report")

    cmp_ = sub.add_parser("compare", help="Fail if a gated score dropped by more than --max-drop.")
    cmp_.add_argument("baseline")
    cmp_.add_argument("current")
    cmp_.add_argument("--max-drop", type=float, default=0.05,
                      help="Largest allowed drop, in score units (0.05 = 5 points). Default 0.05.")
    cmp_.add_argument("--metrics", help="Comma-separated metrics to gate. Default: all.")
    cmp_.add_argument("--systems", help="Comma-separated systems to gate. Default: all.")
    cmp_.add_argument("--html", help="Also write an HTML report here.")
    cmp_.add_argument("--summary", help="Append the Markdown summary to this file "
                                         "(in GitHub Actions: $GITHUB_STEP_SUMMARY).")
    cmp_.add_argument("--missing-baseline-ok", action="store_true",
                      help="If the baseline file does not exist, report only and pass.")
    cmp_.add_argument("--title", default="ragmeter report")

    args = parser.parse_args(argv)
    try:
        current = load_results(args.results if args.command == "report" else args.current)
        if args.command == "report":
            _write(args.html, html_report(current, title=args.title))
            print(f"Wrote {args.html}")
            return 0

        if not Path(args.baseline).exists() and args.missing_baseline_ok:
            print(f"No baseline at {args.baseline}: nothing to compare, passing.")
            note = "## ragmeter: no baseline\n\nThe base branch has no results file yet, so nothing was compared.\n"
            _write(args.summary, note, mode="a")
            _write(args.html, html_report(current, title=args.title))
            return 0

        baseline = load_results(args.baseline)
        result = compare(baseline, current, max_drop=args.max_drop,
                         metrics=_split(args.metrics), systems=_split(args.systems))
    except (OSError, ValueError) as err:  # json.JSONDecodeError is a ValueError
        print(f"ragmeter: {err}", file=sys.stderr)
        return 2

    summary = markdown_summary(result)
    print(summary)
    _write(args.summary, summary, mode="a")
    if args.html:
        _write(args.html, html_report(current, comparison=result, title=args.title))
        print(f"Wrote {args.html}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
