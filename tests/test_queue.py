import json
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from PIL import Image

from pyframe import ModerationQueue, QueuePausedError, _queue_limits, cli, media, queue as queue_module, scanner
from pyframe._queue_limits import DAY, MINUTE, NANOSECONDS, AttemptLimiter


@pytest.fixture
def still(tmp_path):
    path = tmp_path / "still.png"
    Image.new("RGB", (32, 32), "blue").save(path)
    return path


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "clip.gif"
    frames = [Image.new("RGB", (32, 32), color) for color in ("red", "green", "blue", "white")]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=100)
    return path


@pytest.fixture
def local(monkeypatch):
    classifier = Mock(return_value=[{"label": "safe", "score": 0.99}])
    pipeline = Mock(return_value=classifier)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(pipeline=pipeline))
    return pipeline, classifier


@pytest.fixture
def clock(monkeypatch):
    fake = SimpleNamespace(now=2 * DAY)

    def sleep(seconds):
        fake.now += round(seconds * NANOSECONDS)

    monkeypatch.setattr(_queue_limits, "time", SimpleNamespace(time_ns=lambda: fake.now, sleep=sleep))
    return fake


@pytest.fixture
def openai_api(monkeypatch):
    response = SimpleNamespace(to_dict=lambda: {"results": [{
        "category_scores": {"sexual": 0.01},
        "category_applied_input_types": {"sexual": ["image"]},
    }]})
    api = Mock(return_value=response)
    client = Mock(return_value=SimpleNamespace(moderations=SimpleNamespace(create=api)))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=client))
    return client, api


class StatusError(Exception):
    def __init__(self, status, code=None, headers=None):
        super().__init__("Private provider details")
        self.status_code = status
        self.code = code
        self.response = SimpleNamespace(headers=headers or {})


def test_large_backlog_is_enqueued_in_batches_without_decoding(tmp_path, still, monkeypatch):
    decode = Mock(side_effect=AssertionError("enqueue decoded a file"))
    monkeypatch.setattr(media, "_read_image", decode)
    queue = ModerationQueue.create(tmp_path / "jobs.sqlite")
    supplied = 0

    def paths():
        nonlocal supplied
        for _ in range(100_000):
            supplied += 1
            yield still

    for processed, job_id in enumerate(queue.add_many(paths()), 1):
        assert job_id == processed
        assert supplied - processed < 256

    assert processed == 100_000
    assert queue.status()["counts"]["pending"] == 100_000
    assert queue.status(100_000)["path"] == str(still)
    decode.assert_not_called()


def test_worker_reuses_model_and_handles_changed_and_bad_files(tmp_path, still, local):
    pipeline, classifier = local
    queue = ModerationQueue.create(tmp_path / "jobs.sqlite", backend="local:test-model")
    changed = tmp_path / "changed.png"
    changed.write_bytes(still.read_bytes())
    malformed = tmp_path / "malformed.png"
    malformed.write_text("not an image")
    first, stale, bad, last = queue.add_many([still, changed, malformed, still])
    changed.write_bytes(b"changed")

    assert queue.run() == 4
    pipeline.assert_called_once_with("image-classification", model="test-model")
    assert classifier.call_count == 2
    assert queue.status(first)["result"]["verdict"] == "clean"
    assert queue.status(stale)["state"] == "failed"
    assert "changed" in queue.status(stale)["error"]
    assert queue.status(bad)["state"] == "failed"
    assert queue.status(last)["state"] == "completed"


def test_partial_scan_fails_and_can_be_resubmitted(tmp_path, clip, local):
    _, classifier = local
    classifier.side_effect = [[{"label": "safe", "score": 0.99}], RuntimeError("Private model details")]
    queue = ModerationQueue.create(tmp_path / "jobs.sqlite", backend="local", max_frames=4)
    failed_id = queue.add(clip)

    assert queue.run() == 1
    failed = queue.status(failed_id)
    assert failed["state"] == "failed"
    assert failed["result"] is None
    assert "Private model details" not in failed["error"]
    assert classifier.call_count == 2

    classifier.side_effect = None
    retry_id = queue.retry(failed_id)
    assert retry_id > failed_id
    assert queue.run() == 1
    assert queue.status(retry_id)["result"]["frames_classified"] == 4
    assert queue.status(failed_id)["state"] == "failed"


def test_replaced_source_during_scan_cannot_receive_a_result(tmp_path, still, local):
    _, classifier = local
    queue = ModerationQueue.create(tmp_path / "jobs.sqlite")
    job = queue.add(still)

    def replace_source(image):
        Image.new("RGB", (80, 80), "orange").save(still)
        return [{"label": "safe", "score": 0.99}]

    classifier.side_effect = replace_source
    queue.run()
    assert queue.status(job)["state"] == "failed"
    assert queue.status(job)["result"] is None


def test_worker_lock_recovers_after_process_crash(tmp_path, still, local):
    queue = ModerationQueue.create(tmp_path / "jobs.sqlite", per_minute=60_000)
    interrupted = queue.add(still)
    ready = tmp_path / "ready"
    script = """
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from pyframe import ModerationQueue

def inference(image):
    Path(sys.argv[2]).touch()
    time.sleep(60)

sys.modules['transformers'] = SimpleNamespace(pipeline=lambda *args, **kwargs: inference)
ModerationQueue(sys.argv[1]).run()
"""
    worker = subprocess.Popen([sys.executable, "-B", "-c", script, str(queue.path), str(ready)])
    try:
        deadline = time.monotonic() + 10
        while not ready.exists() and worker.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready.exists()
        assert queue.status()["active_job"]["id"] == interrupted
        with closing(sqlite3.connect(queue.path)) as db:
            assert db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] == 1
        submitted = queue.add(still)
        with pytest.raises(QueuePausedError, match="already running"):
            queue.run()
    finally:
        if worker.poll() is None:
            worker.kill()
        worker.wait(timeout=5)

    assert queue.status(interrupted)["state"] == "running"
    assert queue.run() == 2
    assert queue.status(interrupted)["state"] == queue.status(submitted)["state"] == "completed"
    with closing(sqlite3.connect(queue.path)) as db:
        assert db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] == 3


def test_openai_defaults_obey_rolling_minute_and_day_limits(tmp_path, clock):
    queue = ModerationQueue.create(tmp_path / "jobs.sqlite", backend="openai")
    start = clock.now
    assert queue.status()["per_minute"] == 250
    assert queue.status()["per_day"] == 5000

    with closing(sqlite3.connect(queue.path)) as db:
        limiter = AttemptLimiter(db, "openai", 250, 5000)
        for attempt in range(5001):
            sent = limiter("openai", lambda: clock.now)
            if attempt < 5000:
                assert sent == start + attempt * (MINUTE // 250)
            else:
                assert sent == start + DAY


def test_low_daily_limit_and_throttle_resume_the_same_grid(tmp_path, clip, still, clock, openai_api):
    client, api = openai_api
    queue = ModerationQueue.create(
        tmp_path / "jobs.sqlite", backend="openai", per_minute=120, per_day=2,
        max_frames=4, use_merged=True, frames_per_batch=2,
    )
    animation = queue.add(clip)
    response = api.return_value
    submitted = []
    start = clock.now

    def submit(*, model, input):
        submitted.append((clock.now, input))
        if len(submitted) == 1:
            raise StatusError(429, headers={"Retry-After": "8"})
        return response

    api.side_effect = submit
    assert queue.run() == 1
    assert queue.status(animation)["result"]["frames_classified"] == 2
    assert [when for when, _ in submitted] == [start, start + 8 * NANOSECONDS, start + DAY]
    assert submitted[0][1] == submitted[1][1]
    assert submitted[1][1] != submitted[2][1]
    assert client.call_args.kwargs["max_retries"] == 0

    reopened = ModerationQueue(queue.path)
    still_job = reopened.add(still)
    assert reopened.run() == 1
    assert submitted[3][0] == start + DAY + 8 * NANOSECONDS
    assert reopened.status(still_job)["state"] == "completed"


def test_local_prescreen_does_not_use_hosted_attempt_slots(tmp_path, clip, clock, openai_api, local):
    local[1].return_value = [{"label": "nsfw", "score": 0.99}]
    queue = ModerationQueue.create(
        tmp_path / "jobs.sqlite", backend="openai", per_minute=1, per_day=1,
        prescreen=True, screen_fps=20, max_escalations=1,
    )
    job_id = queue.add(clip)
    start = clock.now

    queue.run()
    result = queue.status(job_id)["result"]
    assert result["frames_screened"] == local[1].call_count == 4
    assert result["frames_classified"] == openai_api[1].call_count == 1
    assert result["escalated"] is True
    assert clock.now == start


@pytest.mark.parametrize(("status", "code", "expected_attempts"), [
    (401, None, 1), (429, "insufficient_quota", 1), (503, None, 4),
])
def test_provider_failure_pauses_worker_with_backlog_intact(
    tmp_path, still, clock, openai_api, status, code, expected_attempts,
):
    _, api = openai_api
    queue = ModerationQueue.create(tmp_path / "jobs.sqlite", backend="openai")
    active, waiting = queue.add_many([still, still])
    response = api.return_value
    api.side_effect = StatusError(status, code, headers={"Retry-After": "2"})
    with pytest.raises(QueuePausedError):
        queue.run()

    assert api.call_count == expected_attempts
    suspended = queue.status(active)
    assert suspended["state"] == queue.status(waiting)["state"] == "pending"
    assert "Private provider details" not in suspended["error"]
    with closing(sqlite3.connect(queue.path)) as db:
        assert db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] == expected_attempts

    first_after_restart = []
    restart = clock.now

    def submit(**kwargs):
        first_after_restart.append(clock.now)
        return response

    api.side_effect = submit
    assert ModerationQueue(queue.path).run() == 2
    if status == 503:
        assert first_after_restart[0] >= restart + 2 * NANOSECONDS


def test_paused_worker_closes_active_decoder(tmp_path, clip, openai_api, monkeypatch):
    openai_api[1].side_effect = StatusError(401)
    queue = ModerationQueue.create(tmp_path / "jobs.sqlite", backend="openai")
    queue.add(clip)
    original = scanner.iter_frames_at
    closed = []

    def track_decoder(*args):
        try:
            yield from original(*args)
        finally:
            closed.append(True)

    monkeypatch.setattr(scanner, "iter_frames_at", track_decoder)
    with pytest.raises(QueuePausedError) as captured:
        queue.run()
    assert captured.value.__traceback__ is not None
    assert closed == [True]


def test_unavailable_rate_storage_keeps_pending_job(tmp_path, still, local, monkeypatch):
    queue = ModerationQueue.create(tmp_path / "jobs.sqlite", per_minute=60)
    job = queue.add(still)
    monkeypatch.setattr(_queue_limits, "next_attempt_at", Mock(side_effect=sqlite3.OperationalError("locked")))

    with pytest.raises(QueuePausedError, match="persisted rate limits"):
        queue.run()
    assert queue.status(job)["state"] == "pending"
    local[1].assert_not_called()


def test_aws_throttle_is_metered_and_sdk_retries_are_disabled(tmp_path, still, clock, monkeypatch):
    queue = ModerationQueue.create(tmp_path / "jobs.sqlite", backend="aws", per_minute=60)
    job = queue.add(still)
    response = {"ModerationLabels": [{"Name": "Explicit Nudity", "Confidence": 95.0}]}
    attempts = []

    def submit(**kwargs):
        attempts.append(clock.now)
        if len(attempts) == 1:
            error = RuntimeError("throttled")
            error.response = {
                "Error": {"Code": "ProvisionedThroughputExceededException"},
                "ResponseMetadata": {"HTTPStatusCode": 400, "HTTPHeaders": {"Retry-After": "2"}},
            }
            raise error
        return response

    boto_config = Mock()
    boto_client = Mock(return_value=SimpleNamespace(detect_moderation_labels=submit))
    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=boto_client))
    monkeypatch.setitem(sys.modules, "botocore.config", SimpleNamespace(Config=boto_config))

    assert queue.run() == 1
    boto_config.assert_called_once_with(retries={"total_max_attempts": 1}, connect_timeout=15, read_timeout=15)
    assert attempts[1] - attempts[0] == 2 * NANOSECONDS
    assert queue.status(job)["result"]["is_nsfw"] is True


def test_queue_cli_init_manifest_run_status_and_retry(tmp_path, still, local, monkeypatch, capsys):
    db = tmp_path / "jobs.sqlite"
    missing = tmp_path / "missing.png"
    paths = tmp_path / "files.txt"
    paths.write_text(f"{still}\n\n{missing}\n", encoding="utf-8")

    def command(*args):
        monkeypatch.setattr(sys, "argv", ["pyframe", "queue", "--db", str(db), *map(str, args)])
        assert cli.main() == 0
        return capsys.readouterr().out

    command("init", "--backend", "local", "--model", "test-model")
    first, failed = map(int, command("add", "--paths-from", paths).splitlines())
    assert command("run").strip() == "Processed 1 job(s)."
    assert json.loads(command("status", first))["result"]["verdict"] == "clean"
    assert json.loads(command("status", failed))["state"] == "failed"
    missing.write_bytes(still.read_bytes())
    retried = int(command("retry", failed))
    command("run")
    assert json.loads(command("status", retried))["state"] == "completed"
    assert local[0].call_args_list == [call("image-classification", model="test-model")] * 2


def test_watch_processes_submissions_to_an_initially_empty_queue(tmp_path, still, local, monkeypatch):
    queue = ModerationQueue.create(tmp_path / "jobs.sqlite")
    ids = []

    def sleep(seconds):
        if ids:
            raise KeyboardInterrupt
        local[0].assert_not_called()
        ids.append(queue.add(still))

    monkeypatch.setattr(queue_module, "time", SimpleNamespace(sleep=sleep))
    with pytest.raises(KeyboardInterrupt):
        queue.run(watch=True)
    assert queue.status(ids[0])["state"] == "completed"
