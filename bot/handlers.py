from __future__ import annotations

import asyncio
import random
import re
from dataclasses import dataclass, field
from typing import Optional

from aiogram import F, Router
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from bot.ai_character import MiaAIEngine
from bot.config import Settings
from bot.database import Database
from bot.matchmaker import MatchmakerBackend
from bot.persona import (
    BotPersonaSession,
    build_persona_reply,
    compute_human_delay,
    create_random_persona,
)
from bot.rate_limiter import UserRateLimiter
from bot.sender import SafeSender

URL_PATTERN = re.compile(r"(https?://|t\.me/|www\.)", re.IGNORECASE)


@dataclass(slots=True)
class AppContext:
    """Shared dependencies injected into handlers."""

    settings: Settings
    db: Database
    matchmaker: MatchmakerBackend
    user_limiter: UserRateLimiter
    sender: SafeSender
    last_partner: dict[int, int]
    ai_engine: Optional[MiaAIEngine] = None
    pending_fallback_tasks: dict[int, asyncio.Task[None]] = field(default_factory=dict)
    bot_chat_sessions: dict[int, BotPersonaSession] = field(default_factory=dict)
    ai_chat_users: set[int] = field(default_factory=set)


def _cancel_fallback(user_id: int, ctx: AppContext) -> None:
    task = ctx.pending_fallback_tasks.pop(user_id, None)
    if task is not None and not task.done():
        task.cancel()


def _end_bot_session(user_id: int, ctx: AppContext) -> Optional[BotPersonaSession]:
    session = ctx.bot_chat_sessions.pop(user_id, None)
    if session is not None and session.reply_task is not None and not session.reply_task.done():
        session.reply_task.cancel()
    return session


async def _send_delayed_persona_reply(
    user_id: int,
    ctx: AppContext,
    session: BotPersonaSession,
    has_media: bool = False,
) -> None:
    try:
        combined = " ".join(session.pending_texts)
        read_delay, typing_delay = compute_human_delay(combined)
        await asyncio.sleep(read_delay)
        if ctx.bot_chat_sessions.get(user_id) is not session:
            return

        await ctx.sender.send_typing(user_id)
        await asyncio.sleep(typing_delay)
        if ctx.bot_chat_sessions.get(user_id) is not session:
            return

        # Consume any extra messages the user sent while the bot was reading/typing
        final_text = " ".join(session.pending_texts)
        session.pending_texts.clear()
        reply_text = build_persona_reply(session, final_text, has_media=has_media)
        await ctx.sender.send_text(user_id, reply_text)
    except asyncio.CancelledError:
        return
    finally:
        if session.reply_task is asyncio.current_task():
            session.reply_task = None


async def _run_no_match_fallback(
    user_id: int,
    ctx: AppContext,
    wait_seconds: float = 10.0,
    skip_seconds: float = 5.0,
    step_delay_seconds: float = 0.8,
    interactive: Optional[bool] = None,
) -> None:
    try:
        await asyncio.sleep(wait_seconds)
        if not await ctx.matchmaker.is_waiting(user_id):
            return

        # Remove from queue so a real user doesn't pair during the simulated/AI chat
        await ctx.matchmaker.leave(user_id)

        if ctx.ai_engine is not None and interactive is None:
            ctx.ai_chat_users.add(user_id)
            await ctx.sender.send_text(
                user_id,
                "🤖 No real stranger is online right now — connecting you with Mia (22, AI Character)!\n\n"
                "I'm an AI character, not a real human. Say hi in English or Manglish, or tap 🔍 Find Real Stranger anytime!",
                reply_markup=_ai_chat_keyboard(),
            )
            return

        sent_found = await ctx.sender.send_text(
            user_id,
            "🎉 Stranger found! Say hi!\n\nTap ⏭ Next to skip or 🛑 Stop to end the chat.",
            reply_markup=_in_chat_keyboard(),
        )
        if not sent_found:
            return

        persona = create_random_persona()
        for part in (persona.gender, persona.age, f"{persona.location} ri"):
            await asyncio.sleep(step_delay_seconds)
            if not await ctx.sender.send_text(user_id, part):
                return

        stay_interactive = random.choice((True, False)) if interactive is None else interactive
        if stay_interactive:
            ctx.bot_chat_sessions[user_id] = persona
            return

        await asyncio.sleep(skip_seconds)

        await ctx.sender.send_text(
            user_id,
            "⏭ Your partner skipped the chat.\nTap 🔍 Find a Stranger or send /search to meet someone new!",
            reply_markup=_search_keyboard(),
        )
    except asyncio.CancelledError:
        return
    finally:
        current = ctx.pending_fallback_tasks.get(user_id)
        if current is asyncio.current_task():
            ctx.pending_fallback_tasks.pop(user_id, None)


def _search_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="🔍 Find a Stranger", callback_data="action:search")],
            [InlineKeyboardButton(text="❓ Help", callback_data="action:help")],
        ]
    )


def _ai_chat_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="🔍 Find Real Stranger", callback_data="action:switch_human"),
                InlineKeyboardButton(text="🛑 Stop AI Chat", callback_data="action:stop"),
            ],
            [InlineKeyboardButton(text="🧹 Reset Memory", callback_data="action:reset_ai")],
        ]
    )


def _waiting_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="🛑 Stop Searching", callback_data="action:stop")],
        ]
    )


def _in_chat_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="⏭ Next", callback_data="action:next"),
                InlineKeyboardButton(text="🛑 Stop", callback_data="action:stop"),
            ],
            [InlineKeyboardButton(text="⚠️ Report", callback_data="action:report")],
        ]
    )


async def _ensure_allowed(user_id: int, ctx: AppContext, sender: SafeSender) -> bool:
    if await ctx.db.is_banned(user_id):
        await sender.send_text(
            user_id,
            "🚫 You are banned from using this bot due to multiple reports or policy violations.",
        )
        return False
    return True


async def _start_ai_chat(user_id: int, ctx: AppContext) -> None:
    if not await _ensure_allowed(user_id, ctx, ctx.sender):
        return
    if ctx.ai_engine is None:
        await ctx.sender.send_text(
            user_id,
            "⚠️ AI chat is currently unavailable. Tap 🔍 Find a Stranger to chat with someone!",
            reply_markup=_search_keyboard(),
        )
        return

    # Leave any active human chat or waiting queue cleanly before entering AI chat
    if await ctx.matchmaker.get_partner(user_id) is not None or await ctx.matchmaker.is_waiting(user_id):
        await _stop_chat(user_id, ctx, notify_user=False, reason="ended")
    _end_bot_session(user_id, ctx)

    ctx.ai_chat_users.add(user_id)
    await ctx.sender.send_text(
        user_id,
        "🤖 Connected to Mia (22, AI Character)\n\n"
        "I'm an AI character on GenzSocietychatbot — not a real human.\n"
        "Say hi in English or Manglish! ✨",
        reply_markup=_ai_chat_keyboard(),
    )


async def _start_search(user_id: int, ctx: AppContext) -> None:
    if not await _ensure_allowed(user_id, ctx, ctx.sender):
        return

    if user_id in ctx.ai_chat_users:
        ctx.ai_chat_users.discard(user_id)

    if user_id in ctx.bot_chat_sessions:
        await ctx.sender.send_text(
            user_id,
            "💬 You are already in a chat!\nTap ⏭ Next to skip or 🛑 Stop to end it.",
            reply_markup=_in_chat_keyboard(),
        )
        return

    cooldown = ctx.user_limiter.check_search_cooldown(user_id)
    if cooldown > 0:
        await ctx.sender.send_text(
            user_id,
            f"⏳ Please wait {cooldown:.1f}s before searching again.",
        )
        return

    result = await ctx.matchmaker.join_queue(user_id)

    if result.already_paired:
        await ctx.sender.send_text(
            user_id,
            "💬 You are already in a chat!\nTap ⏭ Next to skip or 🛑 Stop to end it.",
            reply_markup=_in_chat_keyboard(),
        )
        return

    if result.already_waiting:
        await ctx.sender.send_text(
            user_id,
            "🔍 Still looking for a stranger...\nPlease wait or tap 🛑 Stop Searching to cancel.",
            reply_markup=_waiting_keyboard(),
        )
        return

    if result.matched and result.partner_id is not None:
        partner_id = result.partner_id
        _cancel_fallback(user_id, ctx)
        _cancel_fallback(partner_id, ctx)
        ctx.last_partner[user_id] = partner_id
        ctx.last_partner[partner_id] = user_id
        await ctx.db.increment_chats_started(user_id, partner_id)

        sent_user = await ctx.sender.send_text(
            user_id,
            "🎉 Stranger found! Say hi!\n\nTap ⏭ Next to skip or 🛑 Stop to end the chat.",
            reply_markup=_in_chat_keyboard(),
        )
        sent_partner = await ctx.sender.send_text(
            partner_id,
            "🎉 Stranger found! Say hi!\n\nTap ⏭ Next to skip or 🛑 Stop to end the chat.",
            reply_markup=_in_chat_keyboard(),
        )

        # If one side blocked the bot right as they matched, clean up cleanly
        if not sent_user or not sent_partner:
            await ctx.matchmaker.leave(user_id)
            if sent_user and not sent_partner:
                await ctx.sender.send_text(
                    user_id,
                    "⚠️ That stranger is unavailable. Searching for someone else...",
                )
                await _start_search(user_id, ctx)
            elif sent_partner and not sent_user:
                await ctx.sender.send_text(
                    partner_id,
                    "⚠️ That stranger disconnected. Send /search to find someone else.",
                    reply_markup=_search_keyboard(),
                )
        return

    await ctx.sender.send_text(
        user_id,
        "🔍 Looking for a random stranger...\nPlease wait or tap 🛑 Stop Searching to cancel.",
        reply_markup=_waiting_keyboard(),
    )
    _cancel_fallback(user_id, ctx)
    ctx.pending_fallback_tasks[user_id] = asyncio.create_task(
        _run_no_match_fallback(user_id, ctx)
    )


async def _stop_chat(
    user_id: int,
    ctx: AppContext,
    notify_user: bool = True,
    reason: str = "ended",
) -> Optional[int]:
    _cancel_fallback(user_id, ctx)
    if user_id in ctx.ai_chat_users:
        ctx.ai_chat_users.discard(user_id)
        if notify_user:
            await ctx.sender.send_text(
                user_id,
                "🤖 Left Mia's AI chat.\nTap 🔍 Find a Stranger or 🤖 Chat with Mia (AI) anytime!",
                reply_markup=_search_keyboard(),
            )
        return None

    if _end_bot_session(user_id, ctx) is not None:
        if notify_user:
            msg = (
                "⏭ You skipped the chat."
                if reason == "skipped"
                else "🛑 You ended the chat.\nTap 🔍 Find a Stranger when you're ready!"
            )
            await ctx.sender.send_text(
                user_id,
                msg,
                reply_markup=_search_keyboard() if reason != "skipped" else None,
            )
        return -1

    was_waiting = await ctx.matchmaker.is_waiting(user_id)
    partner_id = await ctx.matchmaker.leave(user_id)

    if partner_id is not None:
        ctx.last_partner[user_id] = partner_id
        ctx.last_partner[partner_id] = user_id
        if reason == "skipped":
            partner_msg = (
                "⏭ Your partner skipped the chat.\n"
                "Tap 🔍 Find a Stranger or send /search to meet someone new!"
            )
            user_msg = "⏭ You skipped the chat."
        else:
            partner_msg = (
                "👋 Your partner ended the chat.\n"
                "Tap 🔍 Find a Stranger or send /search to meet someone new!"
            )
            user_msg = (
                "🛑 You ended the chat.\n"
                "Tap 🔍 Find a Stranger when you're ready!"
            )

        await ctx.sender.send_text(
            partner_id,
            partner_msg,
            reply_markup=_search_keyboard(),
        )
        if notify_user:
            await ctx.sender.send_text(
                user_id,
                user_msg,
                reply_markup=_search_keyboard() if reason != "skipped" else None,
            )
        return partner_id

    if was_waiting and notify_user:
        await ctx.sender.send_text(
            user_id,
            "🛑 Stopped searching for a stranger.",
            reply_markup=_search_keyboard(),
        )
    elif notify_user:
        await ctx.sender.send_text(
            user_id,
            "ℹ️ You're not in a chat right now.\nTap 🔍 Find a Stranger or send /search to connect!",
            reply_markup=_search_keyboard(),
        )
    return None


async def _report_partner(user_id: int, ctx: AppContext) -> None:
    if not await _ensure_allowed(user_id, ctx, ctx.sender):
        return

    partner_id = await ctx.matchmaker.get_partner(user_id)
    target_id = partner_id or ctx.last_partner.get(user_id)

    if target_id is None:
        await ctx.sender.send_text(
            user_id,
            "ℹ️ There is no recent stranger to report.",
        )
        return

    is_new, total_reports, auto_banned = await ctx.db.record_report(
        reporter_id=user_id,
        reported_id=target_id,
        auto_ban_threshold=ctx.settings.reports_to_auto_ban,
    )

    if partner_id is not None:
        await _stop_chat(user_id, ctx, notify_user=False)

    if auto_banned:
        await ctx.matchmaker.leave(target_id)
        await ctx.sender.send_text(
            target_id,
            "🚫 You have been banned due to multiple user reports.",
        )

    if is_new:
        await ctx.sender.send_text(
            user_id,
            f"✅ Report submitted (total reports on user: {total_reports}). Chat ended.",
            reply_markup=_search_keyboard(),
        )
    else:
        await ctx.sender.send_text(
            user_id,
            "ℹ️ You have already reported this user.",
            reply_markup=_search_keyboard(),
        )


def create_router(ctx: AppContext) -> Router:
    """Create and configure the Telegram bot router."""
    router = Router()

    @router.message(CommandStart())
    async def cmd_start(message: Message) -> None:
        if not message.from_user:
            return
        user = message.from_user
        await ctx.db.upsert_user(user.id, user.username, user.first_name)
        if not await _ensure_allowed(user.id, ctx, ctx.sender):
            return

        await ctx.sender.send_text(
            user.id,
            "🎭 Welcome to GenzSocietychatbot!\n\n"
            "Tap 🔍 Find a Stranger to chat with real people, or 🤖 Chat with Mia (AI) anytime.\n\n"
            "Commands:\n"
            "• /search — Find a random stranger\n"
            "• /mia — Chat with Mia (AI character)\n"
            "• /next — Skip to a new stranger\n"
            "• /stop — End current chat\n"
            "• /report — Report inappropriate behavior",
            reply_markup=_search_keyboard(),
        )

    @router.message(Command("help"))
    async def cmd_help(message: Message) -> None:
        if not message.from_user:
            return
        await ctx.sender.send_text(
            message.from_user.id,
            "❓ How GenzSocietychatbot Works\n\n"
            "• /search — Join the queue and connect with a random stranger\n"
            "• /next — Leave your current chat and immediately find someone new\n"
            "• /stop — Disconnect from the current chat or cancel searching\n"
            "• /report — Report the current or last stranger\n\n"
            "Your Telegram profile and username are never shared with strangers.",
            reply_markup=_search_keyboard(),
        )

    @router.message(Command("search"))
    async def cmd_search(message: Message) -> None:
        if not message.from_user:
            return
        await ctx.db.upsert_user(
            message.from_user.id,
            message.from_user.username,
            message.from_user.first_name,
        )
        await _start_search(message.from_user.id, ctx)

    @router.message(Command("mia"))
    async def cmd_mia(message: Message) -> None:
        if not message.from_user:
            return
        await ctx.db.upsert_user(
            message.from_user.id,
            message.from_user.username,
            message.from_user.first_name,
        )
        await _start_ai_chat(message.from_user.id, ctx)

    @router.message(Command("forget"))
    async def cmd_forget(message: Message) -> None:
        if not message.from_user:
            return
        user_id = message.from_user.id
        if ctx.ai_engine is not None:
            await ctx.db.clear_ai_history(user_id, ctx.ai_engine.profile.name)
            await ctx.sender.send_text(user_id, "🧹 Cleared your conversation memory with Mia!")
        else:
            await ctx.sender.send_text(user_id, "ℹ️ AI chat is not enabled.")

    @router.message(Command("next"))
    async def cmd_next(message: Message) -> None:
        if not message.from_user:
            return
        user_id = message.from_user.id
        if not await _ensure_allowed(user_id, ctx, ctx.sender):
            return
        former_partner = await _stop_chat(user_id, ctx, notify_user=False, reason="skipped")
        if former_partner is not None:
            await ctx.sender.send_text(user_id, "⏭ You skipped the chat.")
        await _start_search(user_id, ctx)

    @router.message(Command("stop"))
    async def cmd_stop(message: Message) -> None:
        if not message.from_user:
            return
        await _stop_chat(message.from_user.id, ctx, notify_user=True)

    @router.message(Command("report"))
    async def cmd_report(message: Message) -> None:
        if not message.from_user:
            return
        await _report_partner(message.from_user.id, ctx)

    @router.message(Command("stats"))
    async def cmd_stats(message: Message) -> None:
        if not message.from_user:
            return
        user_id = message.from_user.id
        admin_ids = ctx.settings.admin_ids
        if admin_ids and user_id not in admin_ids:
            await ctx.sender.send_text(user_id, "⛔ This command is for admins only.")
            return

        live = await ctx.matchmaker.get_stats()
        total_users, banned_users = await ctx.db.get_summary_stats()
        await ctx.sender.send_text(
            user_id,
            f"📊 Live Bot Stats\n"
            f"• Active chats: {live.active_pairs_count} ({live.active_pairs_count * 2} chatting)\n"
            f"• Waiting in queue: {live.waiting_count}\n"
            f"• Total active now: {live.active_users_count}\n"
            f"• Total registered users: {total_users}\n"
            f"• Banned users: {banned_users}",
        )

    @router.callback_query(F.data.startswith("action:"))
    async def on_action_callback(callback: CallbackQuery) -> None:
        try:
            await callback.answer()
        except TelegramBadRequest:
            pass
        if not callback.from_user:
            return
        user_id = callback.from_user.id
        action = callback.data.split(":", 1)[1] if callback.data else ""

        if action == "search":
            await _start_search(user_id, ctx)
        elif action == "mia":
            await _start_ai_chat(user_id, ctx)
        elif action == "switch_human":
            ctx.ai_chat_users.discard(user_id)
            await _start_search(user_id, ctx)
        elif action == "reset_ai":
            if ctx.ai_engine is not None:
                await ctx.db.clear_ai_history(user_id, ctx.ai_engine.profile.name)
            await ctx.sender.send_text(
                user_id,
                "🧹 Mia's memory cleared! Fresh start — say hi!",
                reply_markup=_ai_chat_keyboard(),
            )
        elif action == "next":
            if await _ensure_allowed(user_id, ctx, ctx.sender):
                former_partner = await _stop_chat(user_id, ctx, notify_user=False, reason="skipped")
                if former_partner is not None:
                    await ctx.sender.send_text(user_id, "⏭ You skipped the chat.")
                await _start_search(user_id, ctx)
        elif action == "stop":
            await _stop_chat(user_id, ctx, notify_user=True)
        elif action == "report":
            await _report_partner(user_id, ctx)
        elif action == "help":
            await ctx.sender.send_text(
                user_id,
                "• /search — Find a stranger\n"
                "• /next — Skip to someone new\n"
                "• /stop — End chat\n"
                "• /report — Report abusive behavior",
            )

    @router.message()
    async def relay_chat_message(message: Message) -> None:
        if not message.from_user:
            return
        user_id = message.from_user.id

        if await ctx.db.is_banned(user_id):
            await ctx.sender.send_text(user_id, "🚫 You are banned from using this bot.")
            return

        if user_id in ctx.ai_chat_users and ctx.ai_engine is not None:
            if not ctx.user_limiter.allow_message(user_id):
                await ctx.sender.send_text(
                    user_id,
                    "⚠️ Slow down! You're sending messages too fast.",
                )
                return

            has_media = any(
                [
                    message.photo,
                    message.video,
                    message.voice,
                    message.audio,
                    message.document,
                    message.animation,
                    message.video_note,
                    message.sticker,
                ]
            )
            text_part = (message.text or message.caption or "").strip()
            await ctx.sender.send_typing(user_id)
            await asyncio.sleep(random.uniform(0.7, 1.4))
            if user_id not in ctx.ai_chat_users:
                return
            reply_text, _ = await ctx.ai_engine.generate_reply(
                user_id=user_id,
                user_text=text_part,
                has_media=has_media,
            )
            await ctx.sender.send_text(user_id, reply_text)
            return

        session = ctx.bot_chat_sessions.get(user_id)
        if session is not None:
            if not ctx.user_limiter.allow_message(user_id):
                await ctx.sender.send_text(
                    user_id,
                    "⚠️ Slow down! You're sending messages too fast.",
                )
                return

            has_media = any(
                [
                    message.photo,
                    message.video,
                    message.voice,
                    message.audio,
                    message.document,
                    message.animation,
                    message.video_note,
                    message.sticker,
                ]
            )
            text_part = (message.text or message.caption or "").strip()
            if text_part:
                session.pending_texts.append(text_part)

            # Cancel pending reply so if user sends multiple messages quickly, bot reads all of them
            if session.reply_task is not None and not session.reply_task.done():
                session.reply_task.cancel()
            session.reply_task = asyncio.create_task(
                _send_delayed_persona_reply(user_id, ctx, session, has_media=has_media)
            )
            return

        partner_id = await ctx.matchmaker.get_partner(user_id)
        if partner_id is None:
            if await ctx.matchmaker.is_waiting(user_id):
                await ctx.sender.send_text(
                    user_id,
                    "⏳ Still looking for a stranger...\nPlease wait or tap 🛑 Stop Searching to cancel.",
                    reply_markup=_waiting_keyboard(),
                )
            else:
                await ctx.sender.send_text(
                    user_id,
                    "ℹ️ You're not in a chat right now.\nTap 🔍 Find a Stranger or send /search to connect!",
                    reply_markup=_search_keyboard(),
                )
            return

        if not ctx.user_limiter.allow_message(user_id):
            await ctx.sender.send_text(
                user_id,
                "⚠️ Slow down! You're sending messages too fast.",
            )
            return

        has_media = any(
            [
                message.photo,
                message.video,
                message.voice,
                message.audio,
                message.document,
                message.animation,
                message.video_note,
            ]
        )
        if has_media and not ctx.settings.allow_media_relay:
            await ctx.sender.send_text(
                user_id,
                "⚠️ Media sharing is disabled in this chat. Please send text or stickers.",
            )
            return

        text_content = message.text or message.caption or ""
        if not ctx.settings.allow_links_relay and URL_PATTERN.search(text_content):
            await ctx.sender.send_text(
                user_id,
                "⚠️ Links are blocked to protect users from spam.",
            )
            return

        delivered = await ctx.sender.relay_message(message, partner_id)
        if not delivered:
            # Partner likely blocked the bot; clean up the pair
            await ctx.matchmaker.leave(user_id)
            await ctx.sender.send_text(
                user_id,
                "👋 Stranger disconnected (unreachable). Send /search to find a new partner!",
                reply_markup=_search_keyboard(),
            )

    return router
