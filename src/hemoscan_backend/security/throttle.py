"""Brute-force protection for login and second-factor checks (audit item S02).

Failures are counted in a sliding window per account, per client IP and per
MFA subject. Crossing a limit locks that key for a fixed period; while locked
the endpoint answers 429 with Retry-After, *before* the password is checked,
so an attacker learns nothing from further guesses.

Unknown e-mail addresses are counted exactly like real ones. Locking only
real accounts would turn the 429 itself into an account-existence oracle.

The default backend is in-process memory, which is correct for the single
API process this deployment runs. A multi-process deployment must share the
counters (Redis); the backend interface is kept small for that reason.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class ThrottlePolicy:
    max_failures: int
    window_seconds: float
    lockout_seconds: float


class ThrottleLocked(Exception):
    """The key is locked; `retry_after` is in whole seconds."""

    def __init__(self, retry_after: int) -> None:
        super().__init__(f"Too many failed attempts. Retry after {retry_after} s.")
        self.retry_after = retry_after


class MemoryThrottle:
    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._failures: dict[str, deque[float]] = {}
        self._locked_until: dict[str, float] = {}

    def check(self, key: str) -> None:
        with self._lock:
            until = self._locked_until.get(key)
            if until is None:
                return
            remaining = until - self._clock()
            if remaining > 0:
                raise ThrottleLocked(max(1, int(remaining + 0.999)))
            del self._locked_until[key]
            self._failures.pop(key, None)

    def fail(self, key: str, policy: ThrottlePolicy) -> None:
        now = self._clock()
        with self._lock:
            window = self._failures.setdefault(key, deque())
            window.append(now)
            while window and now - window[0] > policy.window_seconds:
                window.popleft()
            if len(window) >= policy.max_failures:
                self._locked_until[key] = now + policy.lockout_seconds
                window.clear()

    def succeed(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)
            self._locked_until.pop(key, None)

    def reset(self) -> None:
        with self._lock:
            self._failures.clear()
            self._locked_until.clear()


_THROTTLE = MemoryThrottle()


def get_throttle() -> MemoryThrottle:
    return _THROTTLE


def account_key(email: str) -> str:
    return f"account:{email.strip().lower()}"


def ip_key(ip: str | None) -> str | None:
    return f"ip:{ip}" if ip else None


def mfa_key(user_id: object) -> str:
    return f"mfa:{user_id}"
