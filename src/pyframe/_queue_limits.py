from __future__ import annotations

import math
import random
import sqlite3
import time
from collections.abc import Mapping
from email.utils import parsedate_to_datetime

from .errors import QueuePausedError, _QueueJobError

NANOSECONDS = 1_000_000_000
MINUTE = 60 * NANOSECONDS
DAY = 24 * 60 * MINUTE
MAX_TIMESTAMP = (1 << 63) - 1

_THROTTLE_CODES = {
    "Throttling", "ThrottlingException", "TooManyRequestsException", "ProvisionedThroughputExceededException",
    "RequestLimitExceeded", "LimitExceededException", "SlowDown",
}
_BLOCKING_CODES = {
    "insufficient_quota", "billing_hard_limit_reached", "credit_balance_exhausted",
    "organization_spend_limit_exceeded", "project_spend_limit_exceeded", "api_key_spend_limit_exceeded",
    "organization_usage_limit_exceeded", "AccessDeniedException", "ExpiredToken", "ExpiredTokenException",
    "InvalidClientTokenId", "InvalidSignatureException", "UnrecognizedClientException",
}


def next_attempt_at(db, now: int, per_minute: int, per_day: int) -> int:
    cooldown, = db.execute("SELECT cooldown_until FROM settings").fetchone()
    ready = max(now, cooldown)
    if per_minute:
        latest = db.execute("SELECT started_at FROM attempts ORDER BY started_at DESC LIMIT 1").fetchone()
        if latest:
            spacing = (MINUTE + per_minute - 1) // per_minute
            ready = max(ready, latest[0] + spacing)

    for limit, window in ((per_minute, MINUTE), (per_day, DAY)):
        if limit:
            oldest = db.execute(
                "SELECT started_at FROM attempts WHERE started_at > ? ORDER BY started_at DESC LIMIT 1 OFFSET ?",
                (now - window, limit - 1),
            ).fetchone()
            if oldest:
                ready = max(ready, oldest[0] + window)
    return ready


def _provider_response(exc: Exception):
    response = getattr(exc, "response", None)
    if isinstance(response, Mapping):
        metadata = response.get("ResponseMetadata", {})
        return metadata.get("HTTPStatusCode"), response.get("Error", {}).get("Code"), metadata.get("HTTPHeaders", {})
    return getattr(exc, "status_code", None), getattr(exc, "code", None), getattr(response, "headers", {})


def _connection_error(backend: str, exc: Exception) -> bool:
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    if backend == "openai":
        from openai import APIConnectionError

        return isinstance(exc, APIConnectionError)

    from botocore.exceptions import ConnectionError as AWSConnectionError, HTTPClientError

    return isinstance(exc, (AWSConnectionError, HTTPClientError))


def _failure(backend: str, exc: Exception):
    status, code, headers = _provider_response(exc)
    detail = f"HTTP {status}" if isinstance(status, int) else type(exc).__name__
    if code in _BLOCKING_CODES or (status in (401, 403, 404) and code != "misalignment_policy_violation"):
        raise QueuePausedError(f"{backend} refused access ({detail}). Check credentials, permissions, or quota.") from exc
    if backend == "aws" and status is None:
        from botocore.exceptions import CredentialRetrievalError, NoCredentialsError, PartialCredentialsError

        if isinstance(exc, (CredentialRetrievalError, NoCredentialsError, PartialCredentialsError)):
            raise QueuePausedError("AWS credentials are unavailable.") from exc
    if status == 429 or code in _THROTTLE_CODES or (isinstance(status, int) and 500 <= status < 600):
        return detail, headers
    if status is None and _connection_error(backend, exc):
        return detail, headers
    raise _QueueJobError(f"{backend} could not score a frame or grid ({detail}).") from exc


def _retry_after(headers, now: int) -> int:
    headers = {key.lower(): str(value) for key, value in headers.items()}
    value = headers.get("retry-after", "")
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = parsedate_to_datetime(value).timestamp() - now / NANOSECONDS
        except (ValueError, OverflowError, OSError):
            seconds = 0.0
    try:
        milliseconds = float(headers.get("retry-after-ms", "0"))
    except ValueError:
        milliseconds = 0.0
    if math.isfinite(milliseconds):
        seconds = max(seconds if math.isfinite(seconds) else 0.0, milliseconds / 1000)
    if not math.isfinite(seconds) or seconds <= 0:
        return now
    delay = math.ceil(min(seconds, (MAX_TIMESTAMP - now) / NANOSECONDS) * NANOSECONDS)
    return min(now + delay, MAX_TIMESTAMP)


class AttemptLimiter:
    def __init__(self, db, backend: str, per_minute: int, per_day: int):
        self.db = db
        self.backend = backend
        self.per_minute = per_minute
        self.per_day = per_day

    def _reserve(self) -> None:
        while True:
            now = time.time_ns()
            ready = next_attempt_at(self.db, now, self.per_minute, self.per_day)
            if ready <= now:
                break
            time.sleep(min(60, (ready - now) / NANOSECONDS))
        if self.per_minute or self.per_day:
            window = DAY if self.per_day else MINUTE
            # Commit before sending. An interrupted attempt still uses its slot.
            with self.db:
                self.db.execute("DELETE FROM attempts WHERE started_at <= ?", (now - window,))
                self.db.execute("INSERT INTO attempts VALUES (?)", (now,))

    def __call__(self, backend, operation, /, *args, **kwargs):
        try:
            return self._call(backend, operation, *args, **kwargs)
        except sqlite3.Error as exc:
            raise QueuePausedError("Could not update the queue's persisted rate limits.") from exc

    def _call(self, backend, operation, /, *args, **kwargs):
        for attempt in range(4):
            if backend == self.backend:
                # A local prescreen only uses slots when the primary backend is also local.
                self._reserve()
            try:
                return operation(*args, **kwargs)
            except Exception as exc:
                if backend == "local":
                    if isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError":
                        raise QueuePausedError("The local model ran out of memory.") from exc
                    raise
                detail, headers = _failure(backend, exc)
                now = time.time_ns()
                backoff = math.ceil(random.uniform(0.5, 1.0) * 2**attempt * NANOSECONDS)
                ready = max(now + backoff, _retry_after(headers, now))
                with self.db:
                    self.db.execute("UPDATE settings SET cooldown_until = ?", (ready,))
                if attempt == 3:
                    raise QueuePausedError(f"{backend} is still unavailable after four attempts ({detail}).") from exc
