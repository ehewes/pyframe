from __future__ import annotations

import argparse
import sys

from .errors import (
    BackendUnavailableError,
    MediaDecodeError,
    PyFrameError,
    UnsupportedMediaError,
)
from .results import ScanResult, Severity

_ICON = {
    Severity.CLEAN: "[clean]",
    Severity.UNCERTAIN: "[?]",
    Severity.NSFW: "[NSFW]",
    Severity.ERROR: "[error]",
}


def _print_human(result: ScanResult) -> None:
    head = f"{result.source}  {_ICON[result.verdict]}  score {result.max_score:.2f}"
    if result.prescreen_used:
        head += f"  (screened {result.frames_screened}, classified {result.frames_classified}"
        head += ", escalated)" if result.escalated else ", short-circuit clean)"
    print(head)

    if result.verdict is Severity.ERROR:
        reason = next((f.error for f in result.frames if f.error), None)
        if reason:
            # Flush first: stdout is block-buffered when piped but stderr isn't, so
            # without this the reason lands above the line it explains.
            sys.stdout.flush()
            print(f"    could not classify: {reason}", file=sys.stderr)

    for frame in result.flagged_frames:
        names = ", ".join(label.name for label in frame.labels) or "flagged"
        print(f"    t={frame.timestamp:.2f}s  {frame.score:.2f}  {names}")

    if result.cost_usd:
        print(f"    cost: ${result.cost_usd:.4f}  ({', '.join(result.backends_used)})")


def build_parser() -> argparse.ArgumentParser:
    from . import __version__

    parser = argparse.ArgumentParser(
        prog="pyframe",
        description="Moderate GIFs, videos, and images for NSFW content.",
    )
    parser.add_argument("paths", nargs="+", help="file(s) to moderate")
    parser.add_argument("--version", action="version", version=f"pyframe {__version__}")
    parser.add_argument("--backend", default="auto", help="auto, local, aws, openai, or local:<model-id>")
    parser.add_argument("--model", default=None, help="HuggingFace model id (local backend)")
    parser.add_argument("--region", default="us-east-1", help="AWS region (aws backend)")
    parser.add_argument("--max-frames", type=int, default=10)
    parser.add_argument("--min-confidence", type=float, default=None, help="NSFW threshold (0-1); default is the backend's")
    parser.add_argument("--sampler", choices=("motion", "dense"), default="motion")
    parser.add_argument("--use-merged", action="store_true", help="merge frames into a grid before classifying")
    parser.add_argument("--frames-per-batch", type=int, default=2)
    parser.add_argument("--prescreen", action="store_true", help="enable the two-stage cascade")
    parser.add_argument("--escalate-threshold", type=float, default=0.15, help="cascade gate (low = recall-safe)")
    parser.add_argument(
        "--max-escalations", type=int, default=2, help="max calls to the second-stage backend per file (>= 1)"
    )
    parser.add_argument("--screen-fps", type=float, default=2.0, help="soft-screen sample rate")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--fail-on", choices=("nsfw", "uncertain", "never"), default="nsfw")
    return parser


def main() -> int:
    from .config import Config, PrescreenConfig
    from .scanner import Scanner

    args = build_parser().parse_args()

    config = Config(
        backend=args.backend,
        model=args.model,
        region=args.region,
        max_frames=args.max_frames,
        min_confidence=args.min_confidence,
        sampler=args.sampler,
        use_merged=args.use_merged,
        frames_per_batch=args.frames_per_batch,
        prescreen=PrescreenConfig(
            enabled=args.prescreen,
            screen_fps=args.screen_fps,
            escalate_threshold=args.escalate_threshold,
            max_escalations=args.max_escalations,
        ),
    )

    # Build the backend (and load the model) once, then reuse it for every file,
    # instead of reloading the model per path.
    try:
        scanner = Scanner.from_config(config)
    except BackendUnavailableError as exc:
        print(exc, file=sys.stderr)
        return 3
    except ValueError as exc:
        # Unknown --backend, or an out-of-range knob: bad input, not a missing extra.
        print(f"error: {exc}", file=sys.stderr)
        return 2

    rc = 0
    for path in args.paths:
        try:
            result = scanner.scan(path)
        except (UnsupportedMediaError, MediaDecodeError, FileNotFoundError, PyFrameError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            rc = max(rc, 2)
            continue

        if args.json:
            print(result.to_json())
        else:
            _print_human(result)

        if result.verdict is Severity.ERROR and args.fail_on != "never":
            # Nothing scored, so nothing was cleared. Exiting 0 here would make
            # `pyframe upload.gif || reject` accept every upload while the backend is
            # down. --fail-on never stays the explicit "don't gate me" escape hatch.
            rc = max(rc, 4)
        elif args.fail_on == "nsfw" and result.is_nsfw:
            rc = max(rc, 1)
        elif args.fail_on == "uncertain" and result.verdict in (Severity.NSFW, Severity.UNCERTAIN):
            rc = max(rc, 1)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
