from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Coroutine, Optional

from aiogram import Bot
from aiogram.enums import ChatAction
from aiogram.exceptions import (
    TelegramBadRequest,
    TelegramForbiddenError,
    TelegramRetryAfter,
)
from aiogram.types import Message

from bot.rate_limiter import TokenBucketRateLimiter

logger = logging.getLogger(__name__)


class SafeSender:
    """Rate-limited Telegram sender with automatic RetryAfter & blocked-user handling."""

    def __init__(self, bot: Bot, rate_limiter: TokenBucketRateLimiter) -> None:
        self.bot = bot
        self.rate_limiter = rate_limiter

    async def _execute(
        self,
        action: Callable[[], Coroutine[Any, Any, Any]],
        target_chat_id: int,
        max_retries: int = 3,
    ) -> bool:
        for attempt in range(max_retries):
            await self.rate_limiter.acquire()
            try:
                await action()
                return True
            except TelegramRetryAfter as exc:
                delay = float(exc.retry_after) + 0.15
                logger.warning(
                    "Telegram RetryAfter for chat %s: sleeping %.2fs (attempt %d/%d)",
                    target_chat_id,
                    delay,
                    attempt + 1,
                    max_retries,
                )
                await asyncio.sleep(delay)
            except TelegramForbiddenError:
                logger.info("User %s blocked the bot.", target_chat_id)
                return False
            except TelegramBadRequest as exc:
                logger.warning("TelegramBadRequest for chat %s: %s", target_chat_id, exc)
                return False
            except Exception:
                logger.exception("Unexpected error sending to chat %s", target_chat_id)
                return False
        return False

    async def send_text(
        self,
        chat_id: int,
        text: str,
        reply_markup: Optional[Any] = None,
    ) -> bool:
        return await self._execute(
            lambda: self.bot.send_message(
                chat_id=chat_id,
                text=text,
                reply_markup=reply_markup,
            ),
            target_chat_id=chat_id,
        )

    async def send_typing(self, chat_id: int) -> None:
        """Show a Telegram 'typing...' indicator without failing on transient errors."""
        try:
            await self.rate_limiter.acquire()
            await self.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
        except Exception:
            pass

    async def relay_message(self, message: Message, partner_id: int) -> bool:
        """Copy a message anonymously to partner_id without exposing sender identity."""
        return await self._execute(
            lambda: message.copy_to(chat_id=partner_id),
            target_chat_id=partner_id,
        )
