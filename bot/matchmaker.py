from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from typing import Optional, Protocol


@dataclass(frozen=True, slots=True)
class MatchResult:
    """Outcome of attempting to join the matchmaking queue."""

    matched: bool
    partner_id: Optional[int] = None
    already_paired: bool = False
    already_waiting: bool = False


@dataclass(frozen=True, slots=True)
class MatchmakerStats:
    """Live snapshot of active matchmaking state."""

    waiting_count: int
    active_pairs_count: int

    @property
    def active_users_count(self) -> int:
        return self.waiting_count + (self.active_pairs_count * 2)


class MatchmakerBackend(Protocol):
    """Protocol for matchmaking storage backends."""

    async def join_queue(self, user_id: int) -> MatchResult: ...
    async def leave(self, user_id: int) -> Optional[int]: ...
    async def get_partner(self, user_id: int) -> Optional[int]: ...
    async def is_waiting(self, user_id: int) -> bool: ...
    async def get_stats(self) -> MatchmakerStats: ...
    async def close(self) -> None: ...


class InMemoryMatchmaker:
    """Fast, asyncio-safe in-memory matchmaking engine.

    Handles 500+ concurrent live users in a single async process with O(1) lookups.
    """

    def __init__(self) -> None:
        self._queue: deque[int] = deque()
        self._waiting: set[int] = set()
        self._pairs: dict[int, int] = {}
        self._lock = asyncio.Lock()

    async def join_queue(self, user_id: int) -> MatchResult:
        async with self._lock:
            existing_partner = self._pairs.get(user_id)
            if existing_partner is not None:
                return MatchResult(matched=False, partner_id=existing_partner, already_paired=True)

            if user_id in self._waiting:
                return MatchResult(matched=False, already_waiting=True)

            while self._queue:
                candidate = self._queue.popleft()
                if candidate not in self._waiting:
                    continue
                self._waiting.remove(candidate)
                if candidate == user_id or candidate in self._pairs:
                    continue

                # Pair both users atomically
                self._pairs[user_id] = candidate
                self._pairs[candidate] = user_id
                return MatchResult(matched=True, partner_id=candidate)

            self._queue.append(user_id)
            self._waiting.add(user_id)
            return MatchResult(matched=False)

    async def leave(self, user_id: int) -> Optional[int]:
        """Remove user from waiting queue or active chat. Returns former partner_id if paired."""
        async with self._lock:
            self._waiting.discard(user_id)
            partner_id = self._pairs.pop(user_id, None)
            if partner_id is not None:
                self._pairs.pop(partner_id, None)
            return partner_id

    async def get_partner(self, user_id: int) -> Optional[int]:
        return self._pairs.get(user_id)

    async def is_waiting(self, user_id: int) -> bool:
        return user_id in self._waiting

    async def get_stats(self) -> MatchmakerStats:
        async with self._lock:
            return MatchmakerStats(
                waiting_count=len(self._waiting),
                active_pairs_count=len(self._pairs) // 2,
            )

    async def close(self) -> None:
        return None


_REDIS_JOIN_LUA = """
local pairs_key = KEYS[1]
local queue_key = KEYS[2]
local waiting_key = KEYS[3]
local user_id = ARGV[1]

local existing = redis.call('HGET', pairs_key, user_id)
if existing then
    return {2, existing}
end

if redis.call('SISMEMBER', waiting_key, user_id) == 1 then
    return {3, ''}
end

while true do
    local candidate = redis.call('LPOP', queue_key)
    if not candidate then
        break
    end
    local removed = redis.call('SREM', waiting_key, candidate)
    if removed == 1 and candidate ~= user_id and not redis.call('HEXISTS', pairs_key, candidate) then
        redis.call('HSET', pairs_key, user_id, candidate)
        redis.call('HSET', pairs_key, candidate, user_id)
        return {1, candidate}
    end
end

redis.call('RPUSH', queue_key, user_id)
redis.call('SADD', waiting_key, user_id)
return {0, ''}
"""

_REDIS_LEAVE_LUA = """
local pairs_key = KEYS[1]
local waiting_key = KEYS[2]
local user_id = ARGV[1]

redis.call('SREM', waiting_key, user_id)
local partner = redis.call('HGET', pairs_key, user_id)
if partner then
    redis.call('HDEL', pairs_key, user_id, partner)
    return partner
end
return ''
"""


class RedisMatchmaker:
    """Atomic Redis-backed matchmaking engine for multi-worker deployments."""

    def __init__(self, redis_url: str, key_prefix: str = "anonchat") -> None:
        import redis.asyncio as aioredis

        self._redis = aioredis.from_url(redis_url, decode_responses=True)
        self._pairs_key = f"{key_prefix}:pairs"
        self._queue_key = f"{key_prefix}:queue"
        self._waiting_key = f"{key_prefix}:waiting"
        self._join_script = self._redis.register_script(_REDIS_JOIN_LUA)
        self._leave_script = self._redis.register_script(_REDIS_LEAVE_LUA)

    async def join_queue(self, user_id: int) -> MatchResult:
        status, partner = await self._join_script(
            keys=[self._pairs_key, self._queue_key, self._waiting_key],
            args=[str(user_id)],
        )
        status = int(status)
        if status == 1:
            return MatchResult(matched=True, partner_id=int(partner))
        if status == 2:
            return MatchResult(matched=False, partner_id=int(partner), already_paired=True)
        if status == 3:
            return MatchResult(matched=False, already_waiting=True)
        return MatchResult(matched=False)

    async def leave(self, user_id: int) -> Optional[int]:
        partner = await self._leave_script(
            keys=[self._pairs_key, self._waiting_key],
            args=[str(user_id)],
        )
        if partner:
            return int(partner)
        return None

    async def get_partner(self, user_id: int) -> Optional[int]:
        partner = await self._redis.hget(self._pairs_key, str(user_id))
        return int(partner) if partner else None

    async def is_waiting(self, user_id: int) -> bool:
        return bool(await self._redis.sismember(self._waiting_key, str(user_id)))

    async def get_stats(self) -> MatchmakerStats:
        waiting_count = await self._redis.scard(self._waiting_key)
        pairs_entries = await self._redis.hlen(self._pairs_key)
        return MatchmakerStats(
            waiting_count=int(waiting_count),
            active_pairs_count=int(pairs_entries) // 2,
        )

    async def close(self) -> None:
        await self._redis.aclose()


def create_matchmaker(redis_url: Optional[str]) -> MatchmakerBackend:
    """Factory that selects RedisMatchmaker when REDIS_URL is set, else InMemoryMatchmaker."""
    if redis_url:
        return RedisMatchmaker(redis_url)
    return InMemoryMatchmaker()
