from __future__ import annotations

import asyncio
import time

import pytest

from bot.ai_character import (
    ExampleRetriever,
    MiaAIEngine,
    detect_language,
    detect_mood,
)
from bot.config import Settings
from bot.database import Database
from bot.handlers import (
    AppContext,
    _cancel_fallback,
    _run_no_match_fallback,
    _stop_chat,
)
from bot.matchmaker import InMemoryMatchmaker
from bot.persona import (
    FALLBACK_STATES,
    BotPersonaSession,
    build_persona_reply,
    compute_human_delay,
    create_random_persona,
)
from bot.rate_limiter import TokenBucketRateLimiter, UserRateLimiter


@pytest.mark.asyncio
async def test_basic_matchmaking_lifecycle() -> None:
    mm = InMemoryMatchmaker()

    res1 = await mm.join_queue(101)
    assert not res1.matched
    assert await mm.is_waiting(101)

    # Joining again while waiting should not self-match
    res1_again = await mm.join_queue(101)
    assert res1_again.already_waiting
    assert not res1_again.matched

    # Second user joins and pairs immediately
    res2 = await mm.join_queue(202)
    assert res2.matched
    assert res2.partner_id == 101
    assert await mm.get_partner(101) == 202
    assert await mm.get_partner(202) == 101
    assert not await mm.is_waiting(101)

    # Already paired user cannot re-enter queue
    res2_again = await mm.join_queue(202)
    assert res2_again.already_paired
    assert res2_again.partner_id == 101

    # Leaving disconnects both sides
    former_partner = await mm.leave(101)
    assert former_partner == 202
    assert await mm.get_partner(101) is None
    assert await mm.get_partner(202) is None


@pytest.mark.asyncio
async def test_500_concurrent_users_matchmaking_stress() -> None:
    mm = InMemoryMatchmaker()
    user_ids = list(range(1, 501))  # 500 simultaneous users

    results = await asyncio.gather(*(mm.join_queue(uid) for uid in user_ids))

    matched_count = sum(1 for r in results if r.matched)
    assert matched_count == 250

    stats = await mm.get_stats()
    assert stats.active_pairs_count == 250
    assert stats.waiting_count == 0
    assert stats.active_users_count == 500

    # Verify every single user has a unique, symmetric partner != self
    seen_partners: set[int] = set()
    for uid in user_ids:
        partner = await mm.get_partner(uid)
        assert partner is not None
        assert partner != uid
        assert await mm.get_partner(partner) == uid
        seen_partners.add(partner)
    assert len(seen_partners) == 500

    # Simulate 100 concurrent /next actions (leave + rejoin)
    async def next_chat(uid: int) -> None:
        await mm.leave(uid)
        await mm.join_queue(uid)

    await asyncio.gather(*(next_chat(uid) for uid in range(1, 101)))

    # Verify invariants still hold: no self-matches, all pairs symmetric
    for uid in user_ids:
        partner = await mm.get_partner(uid)
        if partner is not None:
            assert partner != uid
            assert await mm.get_partner(partner) == uid


@pytest.mark.asyncio
async def test_user_rate_limiter_and_cooldown() -> None:
    limiter = UserRateLimiter(max_messages=3, window_seconds=1.0, search_cooldown_seconds=0.5)

    assert limiter.allow_message(1)
    assert limiter.allow_message(1)
    assert limiter.allow_message(1)
    assert not limiter.allow_message(1)

    # Search cooldown
    assert limiter.check_search_cooldown(1) == 0.0
    assert limiter.check_search_cooldown(1) > 0.0


@pytest.mark.asyncio
async def test_global_token_bucket_rate_limiter() -> None:
    # 50 tokens/sec with burst=2 so 4 acquires should take at least ~0.04s
    bucket = TokenBucketRateLimiter(rate_per_second=50.0, burst=2.0)
    start = time.monotonic()
    for _ in range(4):
        await bucket.acquire()
    elapsed = time.monotonic() - start
    assert elapsed >= 0.03


@pytest.mark.asyncio
async def test_database_reports_and_auto_ban() -> None:
    db = Database(":memory:")
    await db.connect()
    try:
        await db.upsert_user(10, "alice", "Alice")
        await db.upsert_user(20, "bob", "Bob")
        assert not await db.is_banned(20)

        # Duplicate report from same reporter does not count twice
        is_new, total, auto_banned = await db.record_report(10, 20, auto_ban_threshold=2)
        assert is_new and total == 1 and not auto_banned

        is_new_dup, total_dup, auto_banned_dup = await db.record_report(10, 20, auto_ban_threshold=2)
        assert not is_new_dup and total_dup == 1 and not auto_banned_dup

        # Second unique reporter triggers auto-ban
        is_new2, total2, auto_banned2 = await db.record_report(30, 20, auto_ban_threshold=2)
        assert is_new2 and total2 == 2 and auto_banned2
        assert await db.is_banned(20)
    finally:
        await db.close()


class _DummySender:
    def __init__(self) -> None:
        self.sent: list[tuple[int, str]] = []

    async def send_text(self, chat_id: int, text: str, reply_markup=None) -> bool:
        self.sent.append((chat_id, text))
        return True

    async def send_typing(self, chat_id: int) -> None:
        return None

    async def relay_message(self, message, partner_id: int) -> bool:
        return True


@pytest.mark.asyncio
async def test_no_match_fallback_sends_message_and_skips() -> None:
    mm = InMemoryMatchmaker()
    sender = _DummySender()
    db = Database(":memory:")
    await db.connect()
    try:
        ctx = AppContext(
            settings=Settings(BOT_TOKEN="123:test"),
            db=db,
            matchmaker=mm,
            user_limiter=UserRateLimiter(),
            sender=sender,  # type: ignore[arg-type]
            last_partner={},
        )
        await mm.join_queue(777)
        await _run_no_match_fallback(
            777,
            ctx,
            wait_seconds=0.05,
            skip_seconds=0.05,
            step_delay_seconds=0.01,
            interactive=False,
        )

        assert not await mm.is_waiting(777)
        assert len(sender.sent) == 5
        assert "Stranger found" in sender.sent[0][1]
        gender, age_str, location_with_ri = sender.sent[1][1], sender.sent[2][1], sender.sent[3][1]
        assert gender in {"M", "F"}
        assert 18 <= int(age_str) <= 25
        assert location_with_ri.endswith(" ri")
        base_location = location_with_ri[:-3]
        if gender == "M":
            assert base_location == "India"
        else:
            assert base_location in FALLBACK_STATES
        assert "skipped" in sender.sent[4][1].lower()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_no_match_fallback_interactive_bot_mode() -> None:
    mm = InMemoryMatchmaker()
    sender = _DummySender()
    db = Database(":memory:")
    await db.connect()
    try:
        ctx = AppContext(
            settings=Settings(BOT_TOKEN="123:test"),
            db=db,
            matchmaker=mm,
            user_limiter=UserRateLimiter(),
            sender=sender,  # type: ignore[arg-type]
            last_partner={},
        )
        await mm.join_queue(778)
        await _run_no_match_fallback(
            778,
            ctx,
            wait_seconds=0.05,
            skip_seconds=0.05,
            step_delay_seconds=0.01,
            interactive=True,
        )
        assert 778 in ctx.bot_chat_sessions
        assert len(sender.sent) == 4
        assert sender.sent[3][1].endswith(" ri")

        session = ctx.bot_chat_sessions[778]
        reply = build_persona_reply(session, "hey wyd")
        assert isinstance(reply, str) and len(reply) > 0

        await _stop_chat(778, ctx, notify_user=True)
        assert 778 not in ctx.bot_chat_sessions
    finally:
        await db.close()


def test_build_fallback_intro_generates_both_variants() -> None:
    seen_prefixes: set[str] = set()
    for _ in range(100):
        persona = create_random_persona()
        seen_prefixes.add(persona.gender)
        assert 18 <= int(persona.age) <= 25
        if persona.gender == "M":
            assert persona.location == "India"
        else:
            assert persona.gender == "F"
            assert persona.location in FALLBACK_STATES
    assert seen_prefixes == {"M", "F"}


def test_persona_replies_and_human_delay() -> None:
    female = BotPersonaSession(gender="F", age="21", location="Kerala")
    age_reply = build_persona_reply(female, "how old are you?")
    assert "21" in age_reply

    place_reply = build_persona_reply(female, "where are you from?")
    assert "Kerala" in place_reply

    read_short, type_short = compute_human_delay("hi")
    read_long, type_long = compute_human_delay("this is a much longer message asking about your favorite movies and music")
    assert read_short >= 0.9 and type_short >= 1.0
    assert (read_long + type_long) > (read_short + type_short) - 2.0


def test_ai_language_mood_and_example_retriever() -> None:
    assert detect_language("entha machane sugham alle?") == "Manglish"
    assert detect_language("hey how is your evening going?") == "English"

    assert detect_mood("i had a rough and sad day") == "relaxed"
    assert detect_mood("ninne enikku ishtayi") in {"romantic", "shy"}
    assert detect_mood("what music do u like?") == "curious"

    retriever = ExampleRetriever("data/mia_examples.jsonl")
    manglish_examples = retriever.retrieve("entha paripadi", "Manglish", limit=2)
    assert len(manglish_examples) == 2
    assert any(ex.lang == "manglish" for ex in manglish_examples)


@pytest.mark.asyncio
async def test_mia_ai_memory_isolation_and_quota_fallback() -> None:
    db = Database(":memory:")
    await db.connect()
    try:
        settings = Settings(
            BOT_TOKEN="123:test",
            GROQ_API_KEY="",
            AI_USER_DAILY_LIMIT=2,
            AI_MEMORY_MAX_TURNS=4,
        )
        engine = MiaAIEngine(settings=settings, db=db)
        assert not engine.is_groq_enabled

        # User 1 and User 2 histories must stay isolated
        reply1, used_groq1 = await engine.generate_reply(1001, "heyy")
        reply2, used_groq2 = await engine.generate_reply(1002, "entha paripadi")
        assert not used_groq1 and not used_groq2
        assert len(reply1) > 0 and len(reply2) > 0

        hist1 = await db.get_ai_history(1001, "Mia", limit=10)
        hist2 = await db.get_ai_history(1002, "Mia", limit=10)
        assert len(hist1) == 2 and hist1[0]["content"] == "heyy"
        assert len(hist2) == 2 and hist2[0]["content"] == "entha paripadi"

        # Trimming respects max_turns=4
        await engine.generate_reply(1001, "second msg")
        await engine.generate_reply(1001, "third msg")
        hist1_trimmed = await db.get_ai_history(1001, "Mia", limit=10)
        assert len(hist1_trimmed) == 4

        # Daily quota enforcement
        from datetime import datetime, timezone

        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        await db.increment_ai_usage(1001, today)
        await db.increment_ai_usage(1001, today)
        limit_reply, _ = await engine.generate_reply(1001, "one more")
        assert "daily AI limit" in limit_reply

        await db.clear_ai_history(1001, "Mia")
        assert await db.get_ai_history(1001, "Mia", limit=10) == []
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_no_match_fallback_routes_to_mia_ai_when_enabled() -> None:
    mm = InMemoryMatchmaker()
    sender = _DummySender()
    db = Database(":memory:")
    await db.connect()
    try:
        settings = Settings(BOT_TOKEN="123:test", GROQ_API_KEY="")
        engine = MiaAIEngine(settings=settings, db=db)
        ctx = AppContext(
            settings=settings,
            db=db,
            matchmaker=mm,
            user_limiter=UserRateLimiter(),
            sender=sender,  # type: ignore[arg-type]
            last_partner={},
            ai_engine=engine,
        )
        await mm.join_queue(999)
        await _run_no_match_fallback(999, ctx, wait_seconds=0.05)

        assert not await mm.is_waiting(999)
        assert 999 in ctx.ai_chat_users
        assert len(sender.sent) == 1
        assert "Mia" in sender.sent[0][1]
        assert "AI" in sender.sent[0][1]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_no_match_fallback_cancelled_when_matched() -> None:
    mm = InMemoryMatchmaker()
    sender = _DummySender()
    db = Database(":memory:")
    await db.connect()
    try:
        ctx = AppContext(
            settings=Settings(BOT_TOKEN="123:test"),
            db=db,
            matchmaker=mm,
            user_limiter=UserRateLimiter(),
            sender=sender,  # type: ignore[arg-type]
            last_partner={},
        )
        await mm.join_queue(888)
        task = asyncio.create_task(_run_no_match_fallback(888, ctx, wait_seconds=0.2, skip_seconds=0.1))
        ctx.pending_fallback_tasks[888] = task
        await asyncio.sleep(0.02)
        _cancel_fallback(888, ctx)
        await task
        assert sender.sent == []
    finally:
        await db.close()
