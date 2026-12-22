from __future__ import annotations

import asyncio
import random
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

FALLBACK_STATES = ("UP", "UK", "Kerala", "Bihar", "Karnataka")


@dataclass(slots=True)
class BotPersonaSession:
    """Tracks the simulated stranger's persona and conversation state for one user."""

    gender: str
    age: str
    location: str
    recent_replies: deque[str] = field(default_factory=lambda: deque(maxlen=6))
    pending_texts: list[str] = field(default_factory=list)
    reply_task: Optional[asyncio.Task[None]] = None


def create_random_persona() -> BotPersonaSession:
    """Generate a random M/F persona matching the fallback intro format."""
    age = str(random.randint(18, 25))
    if random.choice((True, False)):
        return BotPersonaSession(gender="M", age=age, location="India")
    return BotPersonaSession(gender="F", age=age, location=random.choice(FALLBACK_STATES))


def compute_human_delay(text: str) -> tuple[float, float]:
    """Return (read_delay, typing_delay) in seconds proportional to message length."""
    length = min(len(text.strip()), 120)
    read_delay = random.uniform(0.9, 1.8) + (length * 0.01)
    typing_delay = random.uniform(1.0, 2.2) + (length * 0.015)
    return read_delay, typing_delay


def _pick_unique(session: BotPersonaSession, options: tuple[str, ...]) -> str:
    fresh = [opt for opt in options if opt not in session.recent_replies]
    choice = random.choice(fresh or list(options))
    session.recent_replies.append(choice)
    return choice


def _has_any_word(text: str, words: tuple[str, ...]) -> bool:
    return any(re.search(rf"\b{re.escape(w)}\b", text) for w in words)


def build_persona_reply(session: BotPersonaSession, user_text: str, has_media: bool = False) -> str:
    """Generate a playful, human-like reply tailored to persona and message content."""
    lower = user_text.strip().lower()
    is_female = session.gender == "F"

    if has_media and not lower:
        return _pick_unique(
            session,
            ("ooh haha nice 👀", "wait that's actually funny 😂", "love that lol")
            if is_female
            else ("haha nice one", "lol wild 😂", "valid"),
        )

    if _has_any_word(lower, ("bot", "ai", "fake", "robot", "human", "real")):
        return _pick_unique(
            session,
            (
                "lol why would u think i'm a bot 😭",
                "bruh i'm literally lying in bed scrolling my phone rn",
                "haha nope, 100% real last i checked",
            )
            if is_female
            else (
                "bro what 😭 i'm literally a real person",
                "nah lol just bored at home",
                "haha why do u think that",
            ),
        )

    if _has_any_word(lower, ("age", "old", "m or f", "m/f", "boy", "girl", "male", "female")):
        label = "girl" if is_female else "guy"
        return _pick_unique(
            session,
            (
                f"i'm {session.age} ({label}) haha, wbu?",
                f"{session.age} lol, didn't u see my first msg? 👀",
            ),
        )

    if _has_any_word(lower, ("where", "from", "place", "state", "city", "live")):
        return _pick_unique(
            session,
            (
                f"from {session.location} lol, u?",
                f"somewhere in {session.location} 👀 where r u from?",
                f"{session.location}! have u ever been?",
            ),
        )

    if _has_any_word(lower, ("hi", "hey", "hello", "hlo", "sup", "yo", "heyy")):
        return _pick_unique(
            session,
            ("heyy 👀 what's up?", "hii! how's your night going?", "heyy, bored too?", "hi there 😊")
            if is_female
            else ("yo what's good", "hey man, what's up?", "heyy, how's it going?", "sup bro"),
        )

    if _has_any_word(lower, ("wyd", "doing", "how are u", "how r u", "hru", "bored")):
        return _pick_unique(
            session,
            (
                "just listening to music & overthinking tbh 😂 wbu?",
                "bored out of my mind lol, u saved me",
                "scrolling reels and avoiding sleep haha, u?",
                "chilling in bed, what are u up to?",
            )
            if is_female
            else (
                "just chilling with music on, wbu?",
                "bored af honestly, what's the plan tonight?",
                "scrolling phone & killing time, u?",
            ),
        )

    if _has_any_word(lower, ("college", "study", "exam", "class", "school", "work", "job")):
        return _pick_unique(
            session,
            (
                "ugh don't remind me of studies 😭 what do u do?",
                "busy week? i've been procrastinating so hard lol",
                "haha relatable, how's it going for u?",
            )
            if is_female
            else (
                "man the grind never stops lol, what do u study/do?",
                "oof yeah that sounds hectic, how's it going?",
                "haha same, taking a break rn",
            ),
        )

    if _has_any_word(lower, ("music", "song", "movie", "anime", "game", "netflix", "series")):
        return _pick_unique(
            session,
            (
                "ooh u have good taste 👀 what's your fav?",
                "wait i love that! recommend me something good",
                "no way, i was literally just watching/listening to something like that",
            )
            if is_female
            else (
                "oh solid choice, what's your top pick?",
                "nicee, put me on to something good",
                "ayy respect, i'm into that too",
            ),
        )

    if _has_any_word(lower, ("insta", "snap", "tg", "id", "number", "pic", "photo", "selfie")):
        return _pick_unique(
            session,
            (
                "haha smooth 😂 we literally just met, let's talk first",
                "nice try 👀 gotta pass the vibe check first",
                "anon chat for a reason lol, tell me about yourself first",
            )
            if is_female
            else (
                "haha chill we just matched, let's vibe first",
                "keeping it anon for now bro lol",
            ),
        )

    if _has_any_word(lower, ("single", "bf", "gf", "love", "cute", "pretty", "hot", "crush")):
        return _pick_unique(
            session,
            (
                "smooth talker huh 😌",
                "haha stopp you're making me smile",
                "oh really? 👀 bold move",
                "lol depends who's asking 😏",
            )
            if is_female
            else (
                "haha appreciate that lol",
                "ayy smooth 😂",
                "lol fair enough",
            ),
        )

    if _has_any_word(lower, ("bye", "gn", "good night", "gtg", "sleep", "see ya")):
        return _pick_unique(
            session,
            ("aww leaving already? okay goodnight ✨", "alr take care, sweet dreams!", "cya! don't be a stranger lol")
            if is_female
            else ("alr gn bro, catch u later", "take care man, see ya!", "peace out ✌️"),
        )

    if "?" in lower:
        return _pick_unique(
            session,
            (
                "hmm good question lol, what do u think?",
                "honestly depends on the mood haha, u?",
                "wait why do u ask? 👀",
                "haha i'd say yes, wbu?",
            )
            if is_female
            else (
                "hmm honestly idk, what's your take?",
                "depends tbh, why?",
                "good question lol, u tell me",
            ),
        )

    return _pick_unique(
        session,
        (
            "wait really?? tell me more 👀",
            "haha no way, are u serious?",
            "okay that's actually kind of funny 😂",
            "lowkey agree with u on that",
            "mood tbh 😭",
            "lol wait explain that",
        )
        if is_female
        else (
            "wait fr??",
            "haha no way bro",
            "lowkey valid tbh",
            "damn that's interesting, go on",
            "lol same honestly",
            "fair enough haha",
        ),
    )
