# Moderation queue

Use a SQLite queue when files arrive faster than one worker can process them, or when a hosted backend has a request limit. A queue runs on one machine with one worker and a fixed backend, model, and set of scan options. Other processes can add files while it runs.

## Start a local queue

Queues use the local model by default. Install PyFrame 0.6.0 or later with the `[local]` extra and create a database once.

```bash
python -m pip install --upgrade "pyframe-gif-video-image-moderation[local]"
pyframe queue --db jobs.sqlite init
pyframe queue --db jobs.sqlite add clip.mp4 animation.gif
pyframe queue --db jobs.sqlite run
pyframe queue --db jobs.sqlite status
pyframe queue --db jobs.sqlite status 1
```

Use the ID printed by `add` in place of `1`. The first `status` shows counts, the active job, limits, and `next_attempt_at` (Unix seconds, or `null` when ready). The second returns a job with `id`, `path`, `state`, `error`, and `result`.

**Check the job state before using the verdict.** A successful worker exit means the worker finished its run. Individual files may have failed or been flagged. Only a `completed` job has a [scan result](output.md). Look at `result.verdict` for `clean`, `uncertain`, or `nsfw`.

## Recommended next step for clips

For local screening followed by OpenAI review, [install both extras](../README.md#quickstart) and set `OPENAI_API_KEY` in the worker's environment. Use a separate database because each queue stores its settings at creation. The default OpenAI limits apply automatically.

```bash
pyframe queue --db review.sqlite init --backend openai --prescreen
pyframe queue --db review.sqlite add clip.mp4 animation.gif
pyframe queue --db review.sqlite run
pyframe queue --db review.sqlite status 1
```

**Still images always go straight to the configured backend**, even with `--prescreen`. A JPEG added to `jobs.sqlite` stays local. The same JPEG added to `review.sqlite` goes to OpenAI.

## Choose a backend

| Workload | Options after `init` | What gets reviewed |
|---|---|---|
| Local processing only | `--backend local` (default) | Local model scores each still or selected sample |
| GIFs and videos with limited uploads | `--backend openai --prescreen` | Local screening, then OpenAI for clips that trigger review |
| Stills or broader OpenAI category coverage | `--backend openai` | OpenAI receives each still or selected sample |
| Existing Rekognition workflow | `--backend aws --prescreen --region us-east-1` | Local screening, then Rekognition for clips that trigger review |

The worker loads the configured backend when it starts processing valid files. Install `[local,aws]` and configure AWS credentials for the Rekognition example.

## Set a request budget

| Backend | Attempts per minute | Attempts per rolling 24 hours |
|---|---:|---:|
| Local | No queue cap | No queue cap |
| OpenAI | 250 | 5,000 |
| AWS Rekognition | No queue cap | No queue cap |

Every worker runs one classification at a time. Limits apply to the selected backend. Each attempt to score a still, frame, or merged grid uses one slot, including retries. Local prescreening consumes no hosted slots.

For example, a clip that passes local screening uses zero OpenAI requests. A clip escalated as two grids uses two requests. Retrying one of those grids brings the total to three. At 250 attempts per minute the worker spaces starts at least 240 ms apart. At that pace, 5,000 attempts take about 20 minutes, then the daily limit holds further requests until slots expire.

These limits apply **per database**. Direct scans, other queues, and other applications can share the same provider quota. OpenAI also limits tokens per minute. Choose lower caps when you share capacity. For AWS, check the quota for your region and operation. [OpenAI limits](https://developers.openai.com/api/docs/models/omni-moderation-latest#rate-limits) · [Rekognition quotas](https://docs.aws.amazon.com/rekognition/latest/dg/limits.html)

Override either limit at creation. A value of `0` disables that limit. For example, reserve some OpenAI capacity for another application or pace local inference on a shared machine.

```bash
pyframe queue --db shared.sqlite init --backend openai --prescreen --per-minute 100 --per-day 3000
pyframe queue --db local.sqlite init --backend local --per-minute 60
```

## Submit a backlog

Keep the source files in place until the jobs finish. For large batches, put one path per line in a UTF-8 text file. Relative paths resolve from the directory where you run `add`. Redirect job IDs to a file to keep track of submissions.

```bash
pyframe queue --db jobs.sqlite add --paths-from files.txt > job-ids.txt
pyframe queue --db jobs.sqlite run --watch
```

`run` exits once the queue empties. `run --watch` waits for more files. Use another terminal to submit paths while it runs.

Submission reads file metadata in batches without decoding media. The worker reuses its scanner and streams one frame or grid batch at a time. The active file's timeline metadata and scan results still grow with its length. The database stores paths, metadata, state, results, and rate-limit records. Source media stays in place.

## Resume or retry

| Situation | What to do |
|---|---|
| Rate limit or provider cooldown | Leave the worker running. It waits automatically and honors `Retry-After`. |
| Interrupted worker | Start `run` again. The interrupted file can be rescanned. Previous attempts and cooldowns still count. |
| Missing credentials, unavailable backend, or repeated transient failures | Fix the cause and restart `run`. The worker exits with code `4` and keeps unfinished work pending. Transient hosted failures get up to four attempts per frame or grid per run. |
| Missing, changed, invalid, or partially scored file | Inspect the failed job's `error`, fix the file, then use `retry`. Other jobs continue. |

For example, if job 7 failed, resubmit the current file at the end of the queue. The new job gets its own ID.

```bash
pyframe queue --db jobs.sqlite status 7
pyframe queue --db jobs.sqlite retry 7
pyframe queue --db jobs.sqlite run
```

## Python

```python
from pyframe import ModerationQueue

queue = ModerationQueue.create("clips.sqlite")
job_id = queue.add("clip.mp4")
queue.run()

job = queue.status(job_id)
if job["state"] == "completed":
    print(job["result"]["verdict"])
else:
    print(job["state"], job["error"])
```

To add OpenAI review when creating a new queue, use `ModerationQueue.create("review.sqlite", backend="openai", prescreen=True)`. Set `per_minute` and `per_day` on `create` to override the defaults.

To reopen the local database, use `queue = ModerationQueue("clips.sqlite")`. For large inputs, iterate over `queue.add_many(paths)` to submit batches and consume their IDs. Use `queue.run(watch=True)` for a continuous worker and `queue.retry(job_id)` to resubmit a failed file.
