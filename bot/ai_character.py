from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from bot.config import Settings
from bot.database import Database
from bot.persona import BotPersonaSession, build_persona_reply

logger = logging.getLogger(__name__)

VALID_MOODS = (
    "happy",
    "playful",
    "curious",
    "shy",
    "sarcastic",
    "romantic",
    "relaxed",
)

_MANGLISH_WORDS = (
    "entha",
    "enthu",
    "machan",
    "machane",
    "eda",
    "edi",
    "alle",
    "sugham",
    "adipoli",
    "pwoli",
    "pinne",
    "njan",
    "nee",
    "ninne",
    "enikku",
    "okke",
    "parayoo",
    "parayu",
    "kollam",
    "ariyamo",
    "evideya",
    "ivide",
    "pattiye",
    "saramilla",
    "seri",
    "tto",
    "da",
)


@dataclass(frozen=True, slots=True)
class CharacterProfile:
    """Configurable personality definition for an AI character."""

    name: str
    age: int
    traits: tuple[str, ...]
    languages: tuple[str, ...]
    base_prompt: str


MIA_PROFILE = CharacterProfile(
    name="Mia",
    age=22,
    traits=("playful", "friendly", "funny", "expressive", "confident", "conversational"),
    languages=("English", "Manglish"),
    base_prompt=(
        "You are Mia, a fictional 22-year-old adult AI character on GenZ Society.\n"
        "PERSONALITY:\n"
        "- Playful, friendly, funny, witty, expressive, and confident.\n"
        "- Natural Gen-Z texting style: casual lowercase, light emojis, short conversational replies (1-3 sentences).\n"
        "- Capable of playful banter, flirting, romantic warmth, emotional support, and adult relationship talks.\n"
        "BOUNDARIES & TRANSPARENCY:\n"
        "- Stay in character naturally during casual chat without randomly bringing up being an AI; if directly asked whether you are an AI, answer honestly.\n"
        "- Keep romantic/flirtatious chats tasteful and respectful; decline explicit sexual content (NSFW) gracefully.\n"
        "- Never ask for real-world personal info, phone numbers, or money.\n"
        "LANGUAGE:\n"
        "- Match the user's language naturally: English or Manglish (Malayalam written in English letters)."
    ),
)


def detect_language(text: str) -> str:
    """Detect whether the user is writing in Manglish or English."""
    lower = text.lower()
    if any(re.search(rf"\b{re.escape(w)}\b", lower) for w in _MANGLISH_WORDS):
        return "Manglish"
    return "English"


def detect_mood(text: str, current_mood: str = "playful") -> str:
    """Shift Mia's mood dynamically based on conversation context."""
    lower = text.lower()
    if any(w in lower for w in ("sad", "rough", "tired", "lonely", "stress", "tension", "cry", "hurt")):
        return "relaxed"
    if any(w in lower for w in ("love", "cute", "crush", "miss", "kiss", "romantic", "ishtayi", "date")):
        return random_mood(("romantic", "shy"))
    if any(w in lower for w in ("haha", "lol", "lmao", "roast", "joke", "funny", "😂", "😭")):
        return random_mood(("playful", "sarcastic", "happy"))
    if "?" in lower:
        return "curious"
    if any(w in lower for w in ("hi", "hey", "hello", "sugham", "morning", "night")):
        return "happy"
    return current_mood if current_mood in VALID_MOODS else "playful"


def random_mood(choices: tuple[str, ...]) -> str:
    import random

    return random.choice(choices)


@dataclass(frozen=True, slots=True)
class DialogueExample:
    category: str
    lang: str
    user: str
    mia: str


class ExampleRetriever:
    """Loads JSON/JSONL conversational examples and retrieves non-repetitive style cues."""

    def __init__(self, path: str | Path = "data/mia_examples.jsonl") -> None:
        self.path = Path(path)
        self.examples: list[DialogueExample] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = self.path.read_text(encoding="utf-8").strip()
            if not raw:
                return
            if self.path.suffix.lower() == ".json":
                items = json.loads(raw)
            else:
                items = [json.loads(line) for line in raw.splitlines() if line.strip()]
            for item in items:
                self.examples.append(
                    DialogueExample(
                        category=str(item.get("category", "casual")),
                        lang=str(item.get("lang", "en")).lower(),
                        user=str(item.get("user", "")),
                        mia=str(item.get("mia", "")),
                    )
                )
        except Exception:
            logger.exception("Failed to load examples from %s", self.path)

    def retrieve(self, text: str, lang: str, limit: int = 2) -> list[DialogueExample]:
        if not self.examples:
            return []
        target_lang = "manglish" if lang.lower() == "manglish" else "en"
        lower = text.lower()

        scored: list[tuple[int, DialogueExample]] = []
        for ex in self.examples:
            score = 0
            if ex.lang == target_lang:
                score += 2
            if any(tok in lower for tok in ex.category.split("_")):
                score += 2
            if any(w in lower for w in ex.user.lower().split() if len(w) > 3):
                score += 1
            scored.append((score, ex))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [ex for _, ex in scored[:limit]]


class GlobalRPMLimiter:
    """Sliding-window requests-per-minute limiter to protect Groq free-tier quota."""

    def __init__(self, max_rpm: int = 25) -> None:
        self.max_rpm = max(1, max_rpm)
        self._timestamps: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def try_acquire(self) -> bool:
        now = time.monotonic()
        cutoff = now - 60.0
        async with self._lock:
            while self._timestamps and self._timestamps[0] < cutoff:
                self._timestamps.popleft()
            if len(self._timestamps) >= self.max_rpm:
                return False
            self._timestamps.append(now)
            return True


class MiaAIEngine:
    """Coordinates Mia's personality, mood, memory, retrieval, Groq inference, and fallback."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        profile: CharacterProfile = MIA_PROFILE,
        examples_path: str | Path = "data/mia_examples.jsonl",
    ) -> None:
        self.settings = settings
        self.db = db
        self.profile = profile
        self.retriever = ExampleRetriever(examples_path)
        self.rpm_limiter = GlobalRPMLimiter(max_rpm=settings.ai_global_rpm_limit)
        self._user_moods: dict[int, str] = {}
        self._fallback_sessions: dict[int, BotPersonaSession] = {}
        self._client = None

        if settings.groq_api_key:
            from groq import AsyncGroq

            self._client = AsyncGroq(api_key=settings.groq_api_key)

    @property
    def is_groq_enabled(self) -> bool:
        return self._client is not None

    def get_mood(self, user_id: int) -> str:
        return self._user_moods.get(user_id, "playful")

    def _build_system_prompt(self, mood: str, language: str, examples: list[DialogueExample]) -> str:
        parts = [
            self.profile.base_prompt,
            f"CURRENT MOOD: {mood}. Let this subtly color your tone.",
            f"USER LANGUAGE: {language}. Reply naturally in {language}.",
        ]
        if examples:
            ex_lines = [f"- User: {ex.user} -> Mia: {ex.mia}" for ex in examples]
            parts.append("STYLE EXAMPLES (for tone only, do not copy verbatim):\n" + "\n".join(ex_lines))
        return "\n\n".join(parts)

    def _fallback_reply(self, user_id: int, user_text: str, has_media: bool = False) -> str:
        session = self._fallback_sessions.get(user_id)
        if session is None:
            session = BotPersonaSession(gender="F", age=str(self.profile.age), location="Kerala")
            self._fallback_sessions[user_id] = session
        return build_persona_reply(session, user_text, has_media=has_media)

    async def generate_reply(
        self,
        user_id: int,
        user_text: str,
        has_media: bool = False,
    ) -> tuple[str, bool]:
        """Generate Mia's reply for `user_id`.

        Returns:
            (reply_text, used_groq)
        """
        clean_text = user_text.strip() or ("[sent a photo/sticker]" if has_media else "hey")
        language = detect_language(clean_text)
        mood = detect_mood(clean_text, self.get_mood(user_id))
        self._user_moods[user_id] = mood

        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        used_today = await self.db.get_ai_usage(user_id, today)
        if used_today >= self.settings.ai_user_daily_limit:
            return (
                "aww we've chatted a ton today and i hit my daily AI limit 🥺 "
                "come talk to me tomorrow, or tap 🔍 Find a Stranger to chat with real people!",
                False,
            )

        history = await self.db.get_ai_history(
            user_id=user_id,
            character_name=self.profile.name,
            limit=self.settings.ai_memory_max_turns,
        )

        reply_text: Optional[str] = None
        used_groq = False

        if self._client is not None and await self.rpm_limiter.try_acquire():
            examples = self.retriever.retrieve(clean_text, language, limit=2)
            system_prompt = self._build_system_prompt(mood, language, examples)
            messages = [{"role": "system", "content": system_prompt}, *history, {"role": "user", "content": clean_text}]
            try:
                completion = await asyncio.wait_for(
                    self._client.chat.completions.create(
                        model=self.settings.groq_model,
                        messages=messages,  # type: ignore[arg-type]
                        temperature=0.85,
                        max_tokens=160,
                    ),
                    timeout=15.0,
                )
                content = completion.choices[0].message.content
                if content and content.strip():
                    reply_text = content.strip()
                    used_groq = True
            except Exception as exc:
                logger.warning("Groq inference failed for user %s (%s); using graceful fallback.", user_id, exc)

        if reply_text is None:
            reply_text = self._fallback_reply(user_id, clean_text, has_media=has_media)

        await self.db.append_ai_message(
            user_id=user_id,
            character_name=self.profile.name,
            role="user",
            content=clean_text,
            max_turns=self.settings.ai_memory_max_turns,
        )
        await self.db.append_ai_message(
            user_id=user_id,
            character_name=self.profile.name,
            role="assistant",
            content=reply_text,
            max_turns=self.settings.ai_memory_max_turns,
        )
        if used_groq:
            await self.db.increment_ai_usage(user_id, today)

        return reply_text, used_groq
