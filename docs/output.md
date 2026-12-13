# Output reference

Every PyFrame scan returns a `ScanResult`. This page documents its full JSON
shape, field by field.

## Getting the output

CLI (machine-readable):

```bash
pyframe clip.gif --backend local --json
```

Python:

```python
from pyframe import Pipe

result = Pipe("clip.gif", backend="local").run()

result.to_json()   # JSON string
result.to_dict()   # plain dict
result.is_nsfw     # True only for the NSFW verdict
result.verdict     # Severity -> prints as "clean" / "uncertain" / "nsfw" / "error"
result.max_score   # float 0..1
result.flagged_frames  # list of per-frame results where is_nsfw is True
```

## Example

A clean image scanned with the local backend:

```json
{
  "source": "media/example.jpeg",
  "media_kind": "image",
  "verdict": "clean",
  "is_nsfw": false,
  "max_score": 0.0204,
  "worst_frame": {
    "score": 0.0204,
    "is_nsfw": false,
    "backend": "local",
    "frame_index": 0,
    "timestamp": 0.0,
    "labels": [
      { "name": "sfw", "confidence": 0.9795508384704590 },
      { "name": "nsfw", "confidence": 0.0204491075128317 }
    ]
  },
  "frames": [ { "...": "same shape as worst_frame" } ],
  "backends_used": ["local"],
  "frames_total": 1,
  "frames_screened": 0,
  "frames_classified": 1,
  "cost_usd": 0.0,
  "prescreen_used": false,
  "escalated": null,
  "windows": 0,
  "elapsed_s": 0.656
}
```

## Top-level fields

| Field | Type | Meaning |
|-------|------|---------|
| `source` | string | Input path, absolute path for queued jobs, or label for byte input. |
| `media_kind` | string | `"image"` or `"animation"` (GIF/video). |
| `verdict` | string | Overall category: `clean`, `uncertain`, `nsfw`, or `error`. See [Verdict values](#verdict-values). |
| `is_nsfw` | bool | True only for `nsfw`. Check `verdict` to distinguish `clean`, `uncertain`, and `error`. |
| `max_score` | float | Highest NSFW score (0..1) across the classified frames, rounded to 4 dp. |
| `worst_frame` | object \| null | The single highest-scoring frame (a [frame object](#frame-object)), or `null` if nothing was classified. |
| `frames` | array | The [frame objects](#frame-object) that were classified. In a short-circuited clean cascade these are the soft-screen frames. |
| `backends_used` | string[] | Backends involved, e.g. `["local"]` or `["local", "openai"]`. |
| `frames_total` | int | Total frames decoded from the media (1 for an image). |
| `frames_screened` | int | Local prescreen samples. Zero for stills and single-pass scans. |
| `frames_classified` | int | Frames or grids submitted for final classification. Retries do not increase this count. |
| `cost_usd` | float | Estimated total cost based on each backend's per-image price. Local and OpenAI scans contribute `0.0`. |
| `prescreen_used` | bool | Whether prescreening was enabled in the configuration. Still images skip this step even when enabled. |
| `escalated` | bool \| null | Cascade only: `true` if it escalated to the precise backend, `false` if it short-circuited clean. `null` for single-pass and images. |
| `windows` | int | Cascade only: how many distinct flagged time-regions the soft-screen found. `0` otherwise. Informational; it does not drive cost. |
| `elapsed_s` | float \| null | Wall-clock seconds for the scan. |

## Frame object

Each entry in `frames` represents a frame or a merged grid. In Python, `result.frames[i].raw` holds the original backend response, including OpenAI's flags and category scores. JSON and saved queue results omit `raw`.

| Field | Type | Meaning |
|-------|------|---------|
| `score` | float | NSFW score 0..1 for this frame, rounded to 4 dp. |
| `is_nsfw` | bool | `true` if `score` met the active threshold (`min_confidence`). |
| `backend` | string | Backend that scored the frame. Built-in options are `"local"`, `"aws"`, and `"openai"`. |
| `frame_index` | int | Index of the frame in the decoded sequence. `-1` or a batch index for a merged grid. |
| `timestamp` | float | Seconds into the clip, rounded to 3 dp. `0.0` for images. |
| `labels` | array | Moderation [labels](#label-object) and their scores. For OpenAI, only categories applicable to images are included. |
| `error` | string | Present only if the backend errored on this frame (then `score` is `0` and `is_nsfw` is `false`). |

## Label object

| Field | Type | Meaning |
|-------|------|---------|
| `name` | string | Backend label, e.g. `nsfw` for local, `Explicit Nudity` for AWS, and `violence/graphic` for OpenAI. |
| `confidence` | float | The backend's confidence for that label, 0..1 (full precision). |
| `taxonomy` | string | Optional parent category. AWS only (its `ParentName`); absent for local backends. |

## Verdict values

PyFrame compares the unrounded maximum score to the thresholds. For OpenAI this is the highest score across all categories applicable to images. A category such as graphic violence can trigger an NSFW verdict.

| Value | Condition |
|-------|-----------|
| `nsfw` | `max_score >= min_confidence` (defaults to 0.5 for local and OpenAI, 0.8 for AWS) |
| `uncertain` | `uncertain_threshold <= max_score < min_confidence` (default `uncertain_threshold` 0.3) |
| `clean` | `max_score < uncertain_threshold` |
| `error` | every classified frame failed to score (CLI exit `4`) |

When only some frames fail in a direct scan, check each frame's `error` field. Successful frames can still produce an overall `clean` verdict. A [queued job](queue.md) requires all selected frames and grids to score successfully before it can complete. An input with zero decoded frames raises `MediaDecodeError` (direct CLI exit `2`).

## Single-pass vs cascade

For GIFs and videos, `--backend openai --prescreen` uses local scores to decide whether to request review. When a clip escalates, the final backend's grid scores determine the verdict. Still images go directly to the selected backend and have `escalated: null`.

| Field | Single-pass (default) | Cascade (`prescreen=True`) |
|-------|-----------------------|----------------------------|
| `prescreen_used` | `false` | `true` |
| `frames_screened` | `0` | number of soft-screen frames |
| `escalated` | `null` | `true` (hit precise backend) or `false` (short-circuited clean) |
| `windows` | `0` | number of flagged regions found |
| `frames_classified` | up to `max_frames` | up to `max_escalations` (merged grids) |
| `backends_used` | the selected backend | `["local"]` if review was skipped, otherwise e.g. `["local", "openai"]` or `["local", "aws"]` |
| `cost_usd` | estimated charge for classified frames or grids | `0` for local and OpenAI, `0.001` per AWS grid |

## CLI exit codes

For direct scans, the CLI returns the highest exit code across all inputs. The same rules apply with `--json`.

| Code | Meaning |
|------|---------|
| `0` | clean or uncertain under the default `--fail-on nsfw` policy |
| `1` | NSFW (subject to `--fail-on`) |
| `2` | bad input or configuration (unsupported type, decode error, missing file, unknown `--backend`, out-of-range option, missing `OPENAI_API_KEY`) |
| `3` | backend not installed (missing optional extra) |
| `4` | could not classify: every frame failed to score (`verdict` is `error`) |

Use `--fail-on uncertain` to return `1` for either uncertain or NSFW. With `--fail-on never`, verdicts including `error` return `0`. Input and setup errors still return `2` or `3`.

For `pyframe queue`, inspect `status JOB_ID` for each file's state and result. The worker exit code describes the run. [Queue recovery and exit behavior](queue.md#resume-or-retry)

```bash
pyframe upload.gif --backend local || echo "rejected"
```

---

More docs, including a short annotated live diagram of the pipeline, are at **[eden.report/docs](https://www.eden.report/docs)**.
