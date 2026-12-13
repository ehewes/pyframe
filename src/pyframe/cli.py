from __future__ import annotations

import argparse
import sys

from .errors import (
    BackendUnavailableError,
    MediaDecodeError,
    PyFrameError,
    QueuePausedError,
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


def _add_scan_options(parser: argparse.ArgumentParser, default_backend: str) -> None:
    backends = "local, aws, openai, or local:<model-id>"
    if default_backend == "auto":
        backends = f"auto (prefers local, then AWS), {backends}"
    parser.add_argument("--backend", default=default_backend, help=f"{backends} (default: {default_backend})")
    parser.add_argument("--model", default=None, help="HuggingFace model id (local backend)")
    parser.add_argument("--region", default="us-east-1", help="AWS region (aws backend)")
    parser.add_argument("--max-frames", type=int, default=10)
    parser.add_argument("--min-confidence", type=float, default=None, help="NSFW threshold (0-1); default is the backend's")
    parser.add_argument("--sampler", choices=("motion", "dense"), default="motion")
    parser.add_argument("--use-merged", action="store_true", help="merge frames into a grid before classifying")
    parser.add_argument("--frames-per-batch", type=int, default=2)
    parser.add_argument(
        "--prescreen", action="store_true",
        help="screen GIFs and videos locally first. Stills go directly to the selected backend",
    )
    parser.add_argument("--escalate-threshold", type=float, default=0.15, help="local score triggering review (default: 0.15)")
    parser.add_argument(
        "--max-escalations", type=int, default=2, help="maximum grids per prescreened clip (default: 2)"
    )
    parser.add_argument("--screen-fps", type=float, default=2.0, help="target samples per second (default: 2)")


def _scan_options(args: argparse.Namespace) -> dict:
    return {name: getattr(args, name) for name in (
        "backend", "model", "region", "max_frames", "min_confidence", "sampler", "use_merged",
        "frames_per_batch", "prescreen", "escalate_threshold", "max_escalations", "screen_fps",
    )}


def build_parser() -> argparse.ArgumentParser:
    from . import __version__

    parser = argparse.ArgumentParser(
        prog="pyframe",
        description="Moderate GIFs, videos, and images for NSFW content.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Local scan: pyframe clip.gif --backend local\n"
            "Local screen with OpenAI review: pyframe clip.gif --backend openai --prescreen\n"
            "For rate limits and persistent jobs, see 'pyframe queue --help'."
        ),
    )
    parser.add_argument("paths", nargs="+", help="file(s) to moderate")
    parser.add_argument("--version", action="version", version=f"pyframe {__version__}")
    _add_scan_options(parser, "auto")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--fail-on", choices=("nsfw", "uncertain", "never"), default="nsfw")
    return parser


def _queue_main(argv: list[str]) -> int:
    import json
    import sqlite3
    from itertools import chain
    from pathlib import Path

    from .queue import ModerationQueue

    parser = argparse.ArgumentParser(
        prog="pyframe queue",
        description="Process file paths from a SQLite queue.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Local queue (default):\n"
            "  pyframe queue --db jobs.sqlite init\n"
            "Local screening with OpenAI review (250 attempts/min, 5,000 per rolling 24h):\n"
            "  pyframe queue --db review.sqlite init --backend openai --prescreen"
        ),
    )
    parser.add_argument("--db", required=True, help="path to the queue database")
    actions = parser.add_subparsers(dest="action", required=True)
    init = actions.add_parser("init", help="create a queue with fixed scan options")
    _add_scan_options(init, "local")
    init.add_argument("--per-minute", type=int, help="attempts per minute (OpenAI: 250, local/AWS: 0 for unlimited)")
    init.add_argument("--per-day", type=int, help="attempts per rolling 24 hours (OpenAI: 5000, local/AWS: 0 for unlimited)")
    add = actions.add_parser("add", help="enqueue files and print their job IDs")
    add.add_argument("paths", nargs="*")
    add.add_argument("--paths-from", type=Path, help="manifest containing one path per line")
    run = actions.add_parser("run", help="process jobs in order")
    run.add_argument("--watch", action="store_true", help="keep waiting for new submissions after the queue empties")
    status = actions.add_parser("status", help="print queue status or an individual job as JSON")
    status.add_argument("job_id", type=int, nargs="?")
    retry = actions.add_parser("retry", help="resubmit a failed job and print its new ID")
    retry.add_argument("job_id", type=int)
    args = parser.parse_args(argv)

    try:
        if args.action == "init":
            queue = ModerationQueue.create(
                args.db, per_minute=args.per_minute, per_day=args.per_day, **_scan_options(args),
            )
            print(f"Created queue at {queue.path}")
            return 0

        queue = ModerationQueue(args.db)
        if args.action == "add":
            if args.paths_from is not None:
                with args.paths_from.open(encoding="utf-8") as manifest:
                    paths = (line.rstrip("\r\n") for line in manifest)
                    for job_id in queue.add_many(chain(args.paths, filter(None, paths))):
                        print(job_id)
            elif args.paths:
                for job_id in queue.add_many(args.paths):
                    print(job_id)
            else:
                add.error("provide file paths or --paths-from")
        elif args.action == "run":
            print(f"Processed {queue.run(watch=args.watch)} job(s).")
        elif args.action == "status":
            print(json.dumps(queue.status(args.job_id), indent=2))
        elif args.action == "retry":
            print(queue.retry(args.job_id))
    except QueuePausedError as exc:
        print(str(exc), file=sys.stderr)
        return 4
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0


def main() -> int:
    if sys.argv[1:2] == ["queue"]:
        return _queue_main(sys.argv[2:])

    from .pipe import Pipe
    from .scanner import Scanner

    args = build_parser().parse_args()

    config = Pipe(None, **_scan_options(args)).config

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
