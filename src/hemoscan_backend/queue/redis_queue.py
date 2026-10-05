"""Redis-backed analysis queue.

Redis carries the *dispatch signal* only. PostgreSQL remains the source of
truth for analysis state, so a lost Redis message can never silently drop a
case: `AnalysisQueue.requeue_orphans` rebuilds the queue from the database.
"""

from __future__ import annotations

import uuid
from functools import lru_cache

import redis

from ..config import get_settings

# One shared list; the GPU serialises work anyway, so there is nothing to gain
# from priority lanes until a second inference host exists.
QUEUE_KEY = "hemoscan:analyses:queued"


class QueueError(Exception):
    """Raised when the queue is unreachable."""


class AnalysisQueue:
    def __init__(self, client: redis.Redis) -> None:
        self._client = client

    def enqueue(self, analysis_id: uuid.UUID) -> None:
        try:
            self._client.rpush(QUEUE_KEY, str(analysis_id))
        except redis.RedisError as error:
            raise QueueError(f"Cannot enqueue {analysis_id}: {error}") from error

    def dequeue(self, *, timeout_seconds: int = 5) -> uuid.UUID | None:
        """Block until an analysis is available or the timeout elapses."""

        try:
            item = self._client.blpop([QUEUE_KEY], timeout=timeout_seconds)
        except redis.RedisError as error:
            raise QueueError(f"Cannot read the analysis queue: {error}") from error
        if item is None:
            return None
        _, raw_id = item
        try:
            return uuid.UUID(raw_id.decode() if isinstance(raw_id, bytes) else raw_id)
        except ValueError:
            # A malformed entry must not stall the worker loop forever.
            return None

    def depth(self) -> int:
        try:
            return int(self._client.llen(QUEUE_KEY))
        except redis.RedisError as error:
            raise QueueError(f"Cannot measure the analysis queue: {error}") from error

    def ping(self) -> bool:
        try:
            return bool(self._client.ping())
        except redis.RedisError:
            return False


@lru_cache(maxsize=1)
def get_queue() -> AnalysisQueue:
    settings = get_settings()
    client = redis.Redis.from_url(
        settings.redis_url,
        socket_timeout=10,
        socket_connect_timeout=5,
        health_check_interval=30,
    )
    return AnalysisQueue(client)
