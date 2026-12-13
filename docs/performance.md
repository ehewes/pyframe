# Performance

How PyFrame's GIF moderation path (decode -> motion-sample -> local ViT prescreen ->
gate) performs, and how to reproduce it.

Absolute numbers are **illustrative** (single CPU core, single-threaded) and scale with
hardware and model. The library-relevant takeaway is the *shape*, which is
hardware-independent: the pipeline is **inference-bound**.

Pinned config for every number below: `prescreen` on, `screen_fps=2.0`,
`escalate_threshold=0.15`, `frames_per_batch=2`, model `AdamCodd/vit-base-nsfw-detector`,
torch CPU single-threaded, AWS stubbed (so this is local throughput only).

## Per-stage timing (the defining characteristic)

![PyFrame per-stage timing](https://raw.githubusercontent.com/ehewes/pyframe/main/media/perf_stages.png)

| Stage | Share | Illustrative |
|-------|-------|--------------|
| decode + sample | ~9% | 14 ms |
| preprocess (to PIL) | ~0.1% | 0.2 ms |
| **inference (ViT)** | **~91%** | 239 ms |
| gate | ~0% | <0.01 ms |

The ViT forward pass is essentially the entire cost (`f ~ 0.91`). Decode, sampling, and
the gate are negligible, so the only things that move throughput are the **model**
(smaller / quantized) and the **backend** (CPU vs GPU). The proportions hold across
hardware; only the absolute milliseconds change.

## Throughput & latency (single worker, one core)

![PyFrame latency percentiles](https://raw.githubusercontent.com/ehewes/pyframe/main/media/perf_latency.png)

- **~3 GIFs/s per core** (~11k GIFs/hr), single-threaded.
- per-GIF latency: p50 ~250 ms, p95 ~1.1 s. The spread tracks GIF size (more frames =
  more ViT calls), not load.

Per-core throughput is the unit that transfers between machines, not a box total.

## Memory

The reference worker used about 0.5 GB for model weights and buffers. PyFrame selects frames from timeline metadata, then fetches their pixels in a second pass.

- Direct scans can hold up to `max_frames` selected frames, or `frames_per_batch * max_escalations` frames during review.
- A [queue worker](queue.md) streams selected pixels one frame or grid batch at a time and reuses its model across files. Queued paths stay in SQLite.
- Both modes stream the local prescreen. Timeline metadata and sample scores still grow with the active clip's length. At 2 samples per second, a 10-minute video takes roughly 1,200 local inferences even if it needs zero hosted requests.

Measured on a 900 frame 640x480 clip, `max_frames=10`, backend stubbed:

| | peak RSS | growth over baseline |
|---|---|---|
| holding every decoded frame | 504 MB | 444 MB |
| two pass decode | 82 MB | 12 MB |

The clip holds 829 MB of raw frame data, so the old shape scaled with the file: a 60
second 1080p30 video is roughly 11 GB and does not complete.

### What the second pass costs

Two sequential decodes instead of one, unconditionally. Unwanted frames are skipped with
`grab()` rather than `read()`, and a third pass happens only when the cascade escalates,
so clean media stops at two.

On the same clip that is 3.4s to 6.0s of wall clock, because a stubbed backend makes the
run purely decode bound. That ratio is the worst case, not the typical one: the per-stage
table above measures inference at ~91% of a real GIF scan, so a second decode moves a
much smaller share when a model is actually running. It is the right trade either way,
since the alternative on a long video is not a faster scan but an exhausted machine.

## Decode: file path vs in-memory (`scan_bytes`)

60-frame 320px GIF, 25 runs:

| Decoder | Median |
|---------|--------|
| cv2 file path (`iter_frames`) | 39 ms |
| in-memory bytes (`scan_bytes`) | 31 ms |

In-memory is ~21% faster (skips cv2/ffmpeg per-open overhead) and never touches disk.
Against ~239 ms of inference, the difference is noise.

## Notes

- **Inference-bound (`f ~ 0.91`):** the model and the backend are the only real levers;
  decode and sampling are already negligible.
- **Concurrency scaling is hardware-dependent.** Many single-threaded workers contend on
  memory bandwidth, so per-worker throughput can drop under load. Measure on your own
  target rather than multiplying the single-core number blindly.

## Reproduce

```bash
pip install psutil matplotlib                          # bench/plot tools, not runtime deps
python scripts/bench_gifs.py --procs "1" --duration 30  # single-worker profile -> bench_results.jsonl
python scripts/bench_decode.py                          # decode comparison
python scripts/plot_results.py bench_results.jsonl      # regenerate the charts in media/
```

## Results log

Append a row when you measure on new hardware.

| Run | Backend / threads | GIFs/s per core | f (inference share) | RSS/worker |
|-----|-------------------|-----------------|---------------------|------------|
| reference | torch CPU, 1 thread | ~3.1 | ~0.91 | ~0.5 GB |
| | | | | |

---

More docs, including a short annotated live diagram of the pipeline, are at **[eden.report/docs](https://www.eden.report/docs)**.
