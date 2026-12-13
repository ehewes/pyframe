# PyFrame

NSFW moderation for GIFs, videos, and images with local HuggingFace models, AWS Rekognition, or OpenAI.

PyFrame uses **temporal segmentation** to avoid moderating every frame: it splits an animation into equal time buckets and extracts the most significant frame from each, capturing diverse scene coverage at a fraction of the cost. It also offers an optional **two-stage cascade** (`--prescreen`): a free local model soft-screens densely, and only the flagged time windows get escalated to the precise (e.g. AWS) backend. See the [pipeline diagram](#pipeline) for a visual of the approach.

<div align="center">

[![PyPI version](https://img.shields.io/pypi/v/pyframe-gif-video-image-moderation)](https://pypi.org/project/pyframe-gif-video-image-moderation/)
[![PyPI Downloads](https://img.shields.io/pepy/dt/pyframe-gif-video-image-moderation?label=PyPI%20Downloads)](https://pepy.tech/project/pyframe-gif-video-image-moderation)
[![Python versions](https://img.shields.io/pypi/pyversions/pyframe-gif-video-image-moderation)](https://pypi.org/project/pyframe-gif-video-image-moderation/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](https://github.com/ehewes/pyframe/blob/main/LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/ehewes/pyframe/ci.yml?branch=main&label=CI)](https://github.com/ehewes/pyframe/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-eden.report/docs-blueviolet)](https://www.eden.report/docs)

</div>

## Install

```bash
pip install "pyframe-gif-video-image-moderation[local]"    # free local HuggingFace backend
pip install "pyframe-gif-video-image-moderation[aws]"      # AWS Rekognition backend
pip install "pyframe-gif-video-image-moderation[openai]"   # free OpenAI moderation API
pip install "pyframe-gif-video-image-moderation[all]"      # all backends and video conversion
```

Or with [uv](https://docs.astral.sh/uv/):

```bash
uv add "pyframe-gif-video-image-moderation[local]"
# or, ad-hoc:  uv pip install "pyframe-gif-video-image-moderation[local]"
```

The base install includes `opencv-python-headless`, `numpy`, and `Pillow`. Backend SDKs, local models, and video conversion are optional extras.

## Python API

`Pipe` is the high-level facade: build it, call `run()`.

```python
from pyframe import Pipe

result = Pipe("clip.gif", backend="local").run()

print(result.verdict)   # clean
print(result.is_nsfw)   # False
```

Swap the backend, or turn on the two-pass cascade:

```python
Pipe("clip.gif", backend="aws").run()                  # AWS Rekognition
Pipe("clip.gif", backend="openai").run()               # OpenAI moderation
Pipe("clip.gif", backend="aws", prescreen=True).run()  # local screens, AWS confirms
```

Scan raw bytes (e.g. a download) with **no disk touched** at all:

```python
from pyframe import scan_bytes

result = scan_bytes(gif_bytes, backend="local")  # GIF/image decoded in memory
```

### Tuning the two-pass

Every knob is a `Pipe` param with a sensible default:

```python
Pipe(
    "clip.gif",
    backend="aws",            # precise backend used on escalation
    prescreen=True,           # two-pass cascade on
    escalate_threshold=0.15,  # escalate on the faintest local signal (lower = more recall, more cost)
    max_escalations=2,        # hard cap on AWS calls per file
    frames_per_batch=2,       # frames merged into each grid sent to AWS
    screen_fps=2.0,           # soft-screen sample rate
    min_confidence=0.5,       # NSFW threshold (defaults to the backend's recall-safe value)
).run()
```

## CLI

The same pipeline as a command, no script to edit:

```bash
pyframe clip.gif                                   # auto backend, prints a verdict
pyframe clip.gif --backend local                   # free local model
pyframe clip.gif --backend aws --region us-east-1   # AWS Rekognition
pyframe clip.gif --backend openai                  # uses OPENAI_API_KEY
pyframe clip.gif --prescreen --backend aws         # local screens, AWS confirms
pyframe clip.gif --prescreen --backend openai      # local screens, OpenAI confirms
pyframe a.gif b.gif c.png --json                    # batch, machine-readable
```

Exit code: `0` clean, `1` NSFW (per `--fail-on`), `2` bad input, `3` backend not installed, `4` could not classify, so it drops straight into a shell gate: `pyframe upload.gif || reject`. A broken backend exits `4` rather than `0` — if nothing scored, nothing was cleared. Equivalent module form: `python -m pyframe clip.gif`.

### Options

| Flag | Default | Meaning |
|------|---------|---------|
| `--backend` | `auto` | `local`, `aws`, `openai`, or `local:<model-id>`. Select `openai` explicitly. |
| `--model` | model default | HuggingFace model id (local backend) |
| `--region` | `us-east-1` | AWS region (aws backend) |
| `--max-frames` | `10` | frames to extract from a GIF/video (must be ≥ 1) |
| `--min-confidence` | backend default | NSFW threshold (0-1), `0.5` for local and OpenAI, `0.8` for AWS |
| `--sampler` | `motion` | `motion` (bucketing) or `dense` (uniform) |
| `--prescreen` | off | enable the two-stage cascade |
| `--escalate-threshold` | `0.15` | cascade gate (low = recall-safe) |
| `--max-escalations` | `2` | hard cap on calls to the second-stage backend per file (must be ≥ 1) |
| `--screen-fps` | `2.0` | soft-screen sample rate |
| `--use-merged` / `--frames-per-batch` | off / `2` | merge frames into a grid before classifying |
| `--json` / `--fail-on` | off / `nsfw` | output format / exit-code policy |

## Persistent moderation queue

Use a local SQLite queue to process a backlog of images, GIFs, and videos. Each queue has one backend and fixed scan options. One worker scans files in submission order and reuses its scanner and model. Producers can add paths while the worker runs.

```bash
pyframe queue --db jobs.sqlite init --backend local
pyframe queue --db jobs.sqlite add clip.mp4 photo.jpg
pyframe queue --db jobs.sqlite add --paths-from files.txt
pyframe queue --db jobs.sqlite run
pyframe queue --db jobs.sqlite status
```

Write one path per line in a manifest. Relative paths are resolved from the producer's working directory. `add` prints job IDs. Run `status JOB_ID` to retrieve a job's state and result or error as JSON. `retry JOB_ID` submits a failed job again with a new ID. Use `run --watch` to keep the worker running after the queue empties.

```python
from pyframe import ModerationQueue

queue = ModerationQueue.create("jobs.sqlite", backend="local", max_frames=10)
job_id = queue.add("clip.mp4")
queue.run()
print(queue.status(job_id))
```

Use `ModerationQueue("jobs.sqlite")` to reopen the queue. Keep input files in place until the worker finishes. It checks file metadata at submission and before and after processing. The queue holds file paths and results on disk and streams a frame or grid batch from the active file. The scan retains that file's timeline metadata in memory.

Configure `--per-minute` and `--per-day` at `init` or use the corresponding Python keyword arguments. OpenAI defaults to 250 attempts per minute and 5,000 per rolling 24 hours. Local and AWS start with one inference in flight and no numeric caps. A limit of `0` disables that limit. Frames, merged grids, and retries consume slots for the configured backend. OpenAI can also throttle on token limits or other traffic sharing the project's quota. [OpenAI limits](https://developers.openai.com/api/docs/models/omni-moderation-latest#rate-limits) · [AWS quotas](https://docs.aws.amazon.com/rekognition/latest/dg/limits.html)

The worker honors provider cooldowns and records attempts before submission. A restarted worker resumes the pending backlog and reprocesses any interrupted file. A file with an invalid input or a failed frame is recorded as failed. Exhausted transient retries or credentials that need attention stop the worker with unfinished jobs still queued. Restart `run` after resolving the issue.

## How it works

- `Pipe` - facade you construct (mirrors the old main.py flow)
  - `Scanner` - engine: single-pass, or the two-stage cascade
    - `Backend` - local (HuggingFace), aws (Rekognition), or openai (Omni Moderation), normalized results
    - `Sampler` - motion bucketing, dense uniform, or suspicion

**Single-pass** (default): extract `max_frames` via motion bucketing, then classify each with one backend.

Decoding is split in two so memory tracks the sample rather than the clip: one pass reads the whole timeline as per-frame metadata (index, timestamp, motion), sampling picks from that, and a second pass fetches pixels for the selected frames only. A 900-frame 640x480 video scans in ~12 MB of frame memory instead of ~444 MB, so long videos are bounded rather than fatal. See [performance](docs/performance.md#memory) for the measurements and what the second pass costs.

**Cascade** (`--prescreen`): a free local model densely soft-screens the whole clip; if any frame scores above `--escalate-threshold` (a deliberately *low* recall gate), the most-suspicious frames are merged into grids and sent to the precise backend, capped at `--max-escalations` calls per file (default 2) so a heavily-flagged clip can never cost more than a single-pass scan. Clean media short-circuits to ~$0 and never hits the expensive backend. Because the soft-screen looks at *content* (not motion), it won't discard a unique suspicious frame the way motion bucketing can, and it fails *open*: a decode/inference error escalates rather than silently clearing.

## Cost

AWS Rekognition bills ~$1.00 / 1,000 images. A 150-frame GIF costs $0.15 to moderate every frame; PyFrame's 10-bucket extraction drops that to ~$0.01 (a ~93% reduction). With `--prescreen`, clean clips cost $0 (local only) and flagged clips incur at most `--max-escalations` AWS calls (default 2), so the cascade never costs more than a single-pass scan.

Set `OPENAI_API_KEY` and select the `openai` backend to use `omni-moderation-latest`. The API is free and subject to account rate limits. [OpenAI model documentation](https://developers.openai.com/api/docs/models/omni-moderation-latest#rate-limits)

PyFrame uploads still images, sampled GIF and video frames, or merged grids as JPEGs of up to 20 MB each. It compares the highest applicable image-category score to `min_confidence` and keeps the original response in `Verdict.raw`. See the supported image categories and child-safety restrictions in the [OpenAI moderation guide](https://developers.openai.com/api/docs/guides/moderation).

> Tune the cascade on labeled data before relying on it: the local gate's recall bounds the system's recall. Keep `--escalate-threshold` low (catch anything *potentially* NSFW) and sample densely enough (`--screen-fps`) that brief events don't fall between samples.

## Pipeline

A 150-frame GIF flows through temporal segmentation down to a handful of extracted frames, optionally merged into grids, then sent to the backend:

![PyFrame pipeline: GIF frames to temporal buckets to extracted frames to merged grids to AWS Rekognition](https://raw.githubusercontent.com/ehewes/pyframe/main/media/HCBHD36W0AI3Hz4.jpeg)

A short, annotated **live** version of this diagram is at **[eden.report/docs](https://www.eden.report/docs)**.

## Documentation

The documentation home is **[eden.report/docs](https://www.eden.report/docs)**: the fullest guides plus a short annotated live diagram of the pipeline.

Reference docs also live in [`docs/`](https://github.com/ehewes/pyframe/tree/main/docs); start with the [output reference](https://github.com/ehewes/pyframe/blob/main/docs/output.md) for the complete JSON / `ScanResult` schema.

## Citation

PyFrame's temporal sampling design is informed by the temporal action segmentation survey of Ding, Sener, and Yao ([arXiv:2210.10352](https://arxiv.org/abs/2210.10352)). Full citation and BibTeX: [`docs/README.md`](https://github.com/ehewes/pyframe/blob/main/docs/README.md#references).

## Notes

- The `aws` backend needs credentials: install with `pip install "pyframe-gif-video-image-moderation[aws]"`, then run `aws configure` (or set `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `AWS_DEFAULT_REGION`).
- `[video]` (video to GIF) needs `moviepy`, which requires a system **ffmpeg** (`brew install ffmpeg`).
- HuggingFace **model weights** have their own licenses, separate from this package's MIT license.

## Development

```bash
uv pip install -e ".[dev]"   # or: pip install -e ".[dev]"
pytest
python -m build              # or: uv build
twine check dist/*           # or: uv publish  (to PyPI)
```
