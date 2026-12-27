"""Run evaluations offline unless both environment gates and --live are set."""
import argparse
from dataclasses import replace
import json

from evaluation.metrics import calibrate, pdf_cases, retrieval, summarize
from evaluation.comparison import METHODS, compare
from evaluation.runner import evaluate
from evaluation.settings import LIVE, Settings


def run(live=False, guides=False, *, dry_run=False, split="holdout", cached=False,
        comparison=False, retrieval_mode=None):
    cfg = Settings.load()
    if cached:
        cfg = replace(cfg, mode="cached", allow_live=False)
    if comparison or retrieval_mode:
        if live or dry_run or cfg.mode in LIVE:
            raise PermissionError("Retrieval comparisons require offline or cached mode")
        return compare(cfg, guides, split, METHODS if comparison else (retrieval_mode,))
    if not dry_run and (live or cfg.mode in LIVE):
        if not (live and cfg.mode in LIVE and cfg.allow_live):
            raise PermissionError("Live runs require --live, a live EVAL_MODE and EVAL_ALLOW_LIVE_API=true")
    return evaluate(cfg, guides, split, dry_run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--live", action="store_true", help="Confirm authorized live mode")
    modes.add_argument("--cached", action="store_true", help="Force cache-only retrieval")
    strategies = parser.add_mutually_exclusive_group()
    strategies.add_argument("--compare", action="store_true", help="Local dense/BM25/RRF comparison")
    strategies.add_argument("--retrieval", choices=METHODS, help="Local retrieval benchmark")
    parser.add_argument("--dry-run", action="store_true", help="Estimate costs without provider calls")
    parser.add_argument("--guides", action="store_true", help="Use both labeled PDF guides")
    parser.add_argument("--split", choices=["holdout", "calibration", "both"], default="holdout")
    parser.add_argument("--details", action="store_true", help="Include per-question results")
    args = parser.parse_args()
    try:
        report = run(args.live, args.guides, dry_run=args.dry_run, split=args.split,
                     cached=args.cached, comparison=args.compare, retrieval_mode=args.retrieval)
    except PermissionError:
        if args.compare or args.retrieval:
            parser.error("Use --compare or --retrieval only offline or cached, without --live or --dry-run")
        parser.error("Live runs require --live, a live EVAL_MODE and EVAL_ALLOW_LIVE_API=true")
    except Exception as exc:
        raise SystemExit(f"Evaluation failed ({type(exc).__name__}). Check local settings and fixtures.") from None
    if not args.details:
        for key in ("calibration", "holdout"):
            report.pop(key, None)
    print(json.dumps(report, indent=2))
    if report.get("status") == "partial":
        raise SystemExit(2)
