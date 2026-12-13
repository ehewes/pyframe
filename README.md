# PyFrame

PyFrame is a Python library and command-line tool for NSFW moderation of GIFs, videos, and still images. Run a Hugging Face model locally or use OpenAI or AWS Rekognition.

PyFrame uses **temporal segmentation** to avoid moderating every frame. By default, it samples across the clip and uses motion to select up to 10 representative frames. You can score them individually or merge them into grids to reduce the number of requests. [See the pipeline diagram](#pipeline).

For GIFs and videos, the optional **two-stage cascade** (`--prescreen`) checks samples locally at about two frames per second. If a sample crosses the review threshold, PyFrame sends the highest-scoring frames in up to two JPEG grids to OpenAI or AWS Rekognition for a final verdict. Still images go directly to the selected backend.

For large batches, the optional [SQLite queue](#persistent-moderation-queue) stores file paths and results on disk. One worker reuses the model, streams a frame or grid at a time, and paces requests across retries and restarts.

<div align="center">

[![PyPI version](https://img.shields.io/pypi/v/pyframe-gif-video-image-moderation)](https://pypi.org/project/pyframe-gif-video-image-moderation/)
[![PyPI Downloads](https://img.shields.io/pepy/dt/pyframe-gif-video-image-moderation?label=PyPI%20Downloads)](https://pepy.tech/project/pyframe-gif-video-image-moderation)
[![Python versions](https://img.shields.io/pypi/pyversions/pyframe-gif-video-image-moderation)](https://pypi.org/project/pyframe-gif-video-image-moderation/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](https://github.com/ehewes/pyframe/blob/main/LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/ehewes/pyframe/ci.yml?branch=main&label=CI)](https://github.com/ehewes/pyframe/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-eden.report/docs-blueviolet)](https://www.eden.report/docs)

</div>

## Quickstart

### Install

**Start locally.** With Python 3.10 or newer, install the local backend and scan a file. The model downloads on first use. Your media stays on your machine and you can scan without an API key.

```bash
python -m pip install "pyframe-gif-video-image-moderation[local]"
pyframe clip.gif --backend local
```

```python
from pyframe import Pipe

result = Pipe("clip.gif", backend="local").run()
print(result.verdict, result.max_score)
```

With the local dependencies installed, `pyframe clip.gif` also uses the local model. The default `auto` setting prefers local, then AWS if only boto3 is available. It scores up to 10 samples per clip in a single pass. OpenAI requires explicit selection.

### Recommended next step · Local screening with OpenAI review

For GIFs and videos, add OpenAI review to limit uploads and avoid per-image moderation fees. PyFrame screens samples locally. If a sample triggers review, it sends up to two JPEG grids to OpenAI. Clips that pass the local screen stay on your machine.

For OpenAI and queue support, install from the repository. If you already have a checkout, run just the last command from its root.

```bash
git clone https://github.com/ehewes/pyframe.git
cd pyframe
python -m pip install -e ".[local,openai]"
```

Set `OPENAI_API_KEY` in the environment of the process running the scan or queue worker.

```bash
pyframe clip.gif --backend openai --prescreen
```

In Python, use the same options on `Pipe`.

```python
from pyframe import Pipe

result = Pipe("clip.gif", backend="openai", prescreen=True).run()
print(result.verdict, result.frames_screened, result.frames_classified)
```

**Still images go directly to the selected backend**, even with `--prescreen`. Use `--backend local` to keep every image on your machine.

## Choose a backend

Use the extras in the table in place of `[local,openai]` in the install command. Use `[all]` for all three backends and video conversion.

| Goal | Install extras | Command |
|---|---|---|
| Keep media local | `[local]` | `pyframe clip.gif --backend local` |
| Minimize hosted requests for clips | `[local,openai]` | `pyframe clip.gif --backend openai --prescreen` |
| Review every selected sample with OpenAI | `[openai]` | `pyframe clip.gif --backend openai` |
| Use Rekognition labels after local screening | `[local,aws]` | `pyframe clip.gif --backend aws --prescreen` |
| Review a still with Rekognition | `[aws]` | `pyframe photo.jpg --backend aws --region us-east-1` |

Choose **AWS Rekognition** if you already use AWS or need Rekognition's moderation labels and parent categories. Configure credentials with `aws configure` or the worker's AWS role. In Python, set `backend="aws", prescreen=True`. Each scan uses one final backend.

A local NSFW model can miss content that a hosted provider would flag, including categories outside the model's training. For broader category coverage, omit `--prescreen` so the provider sees every selected sample. [How sampling and review work](#how-it-works)

## Persistent moderation queue

Use a queue for large batches. **New queues default to local processing** with one worker. Install the repository version with `[local]` for queue support. From a checkout, run `python -m pip install -e ".[local]"`.

```bash
pyframe queue --db jobs.sqlite init
pyframe queue --db jobs.sqlite add clip.mp4 animation.gif
pyframe queue --db jobs.sqlite run
pyframe queue --db jobs.sqlite status
pyframe queue --db jobs.sqlite status 1
```

`add` prints a job ID per file. Use one of those IDs in the last command. Check for `state: completed` and read `result.verdict`. A completed scan can be `clean`, `uncertain`, or `nsfw`.

For **local screening with OpenAI review**, create a separate queue. The worker automatically limits OpenAI requests to **250 attempts per minute and 5,000 per rolling 24 hours**, including retries. Direct CLI and `Pipe` scans bypass these limits.

```bash
pyframe queue --db review.sqlite init --backend openai --prescreen
pyframe queue --db review.sqlite add clip.mp4 animation.gif
pyframe queue --db review.sqlite run
```

The worker reuses its model and processes files in submission order. Keep files in place until processing finishes. See the [queue guide](https://github.com/ehewes/pyframe/blob/main/docs/queue.md) for manifests, continuous processing, custom limits, and recovery.

## Python API

Create a local queue once and reopen it with `ModerationQueue("clips.sqlite")` in other processes.

```python
from pyframe import ModerationQueue

queue = ModerationQueue.create("clips.sqlite")
job_id = queue.add("clip.mp4")
queue.run()
job = queue.status(job_id)
print(job["result"]["verdict"] if job["state"] == "completed" else job["error"])
```

For OpenAI review, use `ModerationQueue.create("review.sqlite", backend="openai", prescreen=True)` when creating a new queue.

For direct scans, `Pipe` takes a file path. `scan_bytes` accepts a GIF or still image already in memory.

```python
from pathlib import Path
from pyframe import Pipe, scan_bytes

result = Pipe("clip.gif", backend="local").run()
gif_bytes = Path("clip.gif").read_bytes()
result = scan_bytes(gif_bytes, backend="local")
```

### Tuning the two-pass scan

These are the starting values for local screening followed by OpenAI. They also work as keyword arguments to `ModerationQueue.create`.

```python
from pyframe import Pipe

result = Pipe(
    "clip.gif",
    backend="openai",
    prescreen=True,
    screen_fps=2.0,            # target local samples per second
    escalate_threshold=0.15,   # local score that triggers review
    frames_per_batch=2,        # frames per JPEG grid
    max_escalations=2,         # maximum grids per clip
    min_confidence=0.5,        # final OpenAI threshold
).run()
```

## CLI

```bash
pyframe clip.gif
pyframe clip.gif --backend openai --prescreen --json
pyframe a.gif b.gif c.png --backend local --fail-on uncertain
python -m pyframe clip.gif --backend aws --prescreen
```

Direct scans exit with `0` for clean or uncertain by default, `1` for NSFW, `2` for bad input or configuration, `3` for a missing backend, and `4` if every classification failed. Check per-frame errors for partial failures. [Output and exit codes](https://github.com/ehewes/pyframe/blob/main/docs/output.md)

### Options

| Flag | Default | Meaning |
|------|---------|---------|
| `--backend` | `auto` for scans, `local` for queues | Choose `local`, `aws`, `openai`, or `local:<model-id>` |
| `--model` | `AdamCodd/vit-base-nsfw-detector` | Hugging Face model for the local backend |
| `--region` | `us-east-1` | AWS region |
| `--max-frames` | `10` | Maximum samples in a single-pass GIF or video scan |
| `--min-confidence` | `0.5` local/OpenAI, `0.8` AWS | Final NSFW threshold, from 0 to 1 |
| `--sampler` | `motion` | Single-pass sampling strategy, `motion` or `dense` |
| `--prescreen` | off | Screen GIFs and videos locally before review |
| `--escalate-threshold` | `0.15` | Local score that triggers review |
| `--max-escalations` | `2` | Maximum grids per prescreened clip, excluding retries |
| `--screen-fps` | `2.0` | Target sample rate for local screening and time-based sampling |
| `--use-merged` | off | Combine samples into grids in single-pass mode |
| `--frames-per-batch` | `2` | Maximum frames per grid in either mode |
| `--json` / `--fail-on` | off / `nsfw` | Direct scan output and exit policy |

## How it works

**Single pass.** PyFrame reads timestamps and motion scores, then selects frames across the timeline using time and motion. It decodes the selected pixels for classification. A still image gets one classification. [Decode and memory measurements](https://github.com/ehewes/pyframe/blob/main/docs/performance.md#memory)

**Local screening.** With `--prescreen`, PyFrame samples GIFs and videos at about 2 frames per second. A 60-second clip can therefore require about 120 local inferences even with `--max-frames 10`. If every sample scores below `0.15`, the local scores determine the result. Otherwise PyFrame ranks flagged frames by score and sends up to two grids of two frames each for the final verdict. If only one frame triggers review, another frame can fill the first grid.

Increasing `--screen-fps` helps catch brief events and increases local work. Lowering `--escalate-threshold` sends more clips for review. Test both on labeled examples from your workload before adjusting the final decision threshold.

## Cost

| Backend | What leaves the machine | Estimated moderation charge |
|---|---|---|
| Local | No media | $0 |
| OpenAI | One JPEG per still, selected frame, or grid, up to 20 MB | $0 |
| AWS Rekognition | One JPEG per still, selected frame, or grid, up to 5 MB | $0.001 per classification |

OpenAI uses `omni-moderation-latest`. PyFrame compares the highest score across categories applicable to images with `min_confidence`. The Python verdict retains the provider's scores and flags in `Verdict.raw`. [OpenAI moderation guide](https://developers.openai.com/api/docs/guides/moderation) · [Rate limits](https://developers.openai.com/api/docs/models/omni-moderation-latest#rate-limits)

For a clip with 10 individually scored frames, PyFrame estimates $0.010 on AWS. With the default prescreen settings this becomes $0, $0.001, or $0.002 depending on the number of grids. Estimates exclude retries and local compute. Actual charges depend on region and usage. [AWS pricing](https://aws.amazon.com/rekognition/pricing/) · [Image limits](https://docs.aws.amazon.com/rekognition/latest/dg/limits.html)

## Pipeline

The default path uses temporal segmentation to select up to 10 frames from the example 150-frame GIF. With `--prescreen`, PyFrame samples the original timeline locally, ranks flagged frames, and groups them into grids for review. Each scan uses one final backend. The optional SQLite queue works with all three.

![PyFrame flow diagram showing the optional SQLite queue, temporal sampling, local prescreening, and verdicts from a choice of local, OpenAI, or AWS Rekognition](media/flow-diagram.png)

## Documentation

- [Queue setup, limits, and recovery](https://github.com/ehewes/pyframe/blob/main/docs/queue.md)
- [JSON and Python output reference](https://github.com/ehewes/pyframe/blob/main/docs/output.md)
- [Performance and memory](https://github.com/ehewes/pyframe/blob/main/docs/performance.md)
- [Interactive pipeline diagram](https://www.eden.report/docs)

## Citation

PyFrame's temporal sampling design is informed by the temporal action segmentation survey of Ding, Sener, and Yao ([arXiv:2210.10352](https://arxiv.org/abs/2210.10352)). Full citation and BibTeX: [`docs/README.md`](https://github.com/ehewes/pyframe/blob/main/docs/README.md#references).

## Notes

- `[video]` (video to GIF) needs `moviepy`, which requires a system **ffmpeg** (`brew install ffmpeg`).
- HuggingFace **model weights** have their own licenses, separate from this package's MIT license.

## Development

```bash
uv pip install -e ".[dev]"   # or: pip install -e ".[dev]"
pytest
python -m build              # or: uv build
twine check dist/*           # or: uv publish  (to PyPI)
```
