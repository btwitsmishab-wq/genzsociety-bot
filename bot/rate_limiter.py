from __future__ import annotations

import asyncio
import time
from collections import defaultdict, deque


class TokenBucketRateLimiter:
    """Async global token-bucket rate limiter for Telegram API calls.

    Keeps outgoing message throughput safely below Telegram's ~30 msg/sec global cap.
    """

    def __init__(self, rate_per_second: float = 27.0, burst: float | None = None) -> None:
        if rate_per_second <= 0:
            raise ValueError("rate_per_second must be positive")
        self.rate = float(rate_per_second)
        self.capacity = float(burst if burst is not None else max(1.0, rate_per_second))
        self._tokens = self.capacity
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self, tokens: float = 1.0) -> None:
        """Wait until `tokens` are available, then consume them."""
        while True:
            async with self._lock:
                now = time.monotonic()
                elapsed = now - self._last_refill
                self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
                self._last_refill = now

                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return

                wait_seconds = (tokens - self._tokens) / self.rate

            await asyncio.sleep(wait_seconds)


class UserRateLimiter:
    """Per-user sliding-window message limiter and command cooldown tracker."""

    def __init__(
        self,
        max_messages: int = 5,
        window_seconds: float = 5.0,
        search_cooldown_seconds: float = 2.0,
    ) -> None:
        self.max_messages = max_messages
        self.window_seconds = window_seconds
        self.search_cooldown_seconds = search_cooldown_seconds
        self._message_timestamps: dict[int, deque[float]] = defaultdict(deque)
        self._last_search: dict[int, float] = {}

    def allow_message(self, user_id: int) -> bool:
        """Return True if user is within their per-window message quota."""
        now = time.monotonic()
        window_start = now - self.window_seconds
        timestamps = self._message_timestamps[user_id]

        while timestamps and timestamps[0] < window_start:
            timestamps.popleft()

        if len(timestamps) >= self.max_messages:
            return False

        timestamps.append(now)
        return True

    def check_search_cooldown(self, user_id: int) -> float:
        """Return 0.0 if user can search now, or remaining cooldown seconds."""
        now = time.monotonic()
        last = self._last_search.get(user_id)
        if last is not None:
            remaining = self.search_cooldown_seconds - (now - last)
            if remaining > 0:
                return remaining
        self._last_search[user_id] = now
        return 0.0

    def cleanup_user(self, user_id: int) -> None:
        """Remove cached timestamps for a user."""
        self._message_timestamps.pop(user_id, None)
        self._last_search.pop(user_id, None)
