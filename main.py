from __future__ import annotations

import asyncio
import logging
import os

from aiohttp import web
from aiogram import Bot, Dispatcher
from aiogram.types import BotCommand

from bot.ai_character import MiaAIEngine
from bot.config import get_settings
from bot.database import Database
from bot.handlers import AppContext, create_router
from bot.matchmaker import create_matchmaker
from bot.rate_limiter import TokenBucketRateLimiter, UserRateLimiter
from bot.sender import SafeSender

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


async def _set_bot_commands(bot: Bot) -> None:
    commands = [
        BotCommand(command="start", description="Start the bot"),
        BotCommand(command="search", description="Find a random stranger"),
        BotCommand(command="mia", description="Chat with Mia (AI character)"),
        BotCommand(command="next", description="Skip to a new stranger"),
        BotCommand(command="stop", description="End current chat"),
        BotCommand(command="forget", description="Reset Mia AI memory"),
        BotCommand(command="report", description="Report current or last stranger"),
        BotCommand(command="help", description="How to use the bot"),
        BotCommand(command="stats", description="Live bot statistics"),
    ]
    await bot.set_my_commands(commands)


async def _start_health_server() -> web.AppRunner:
    """Start a lightweight HTTP health-check server for cloud hosts like Koyeb."""
    app = web.Application()

    async def health(_request: web.Request) -> web.Response:
        return web.Response(text="OK")

    app.router.add_get("/", health)
    app.router.add_get("/health", health)

    runner = web.AppRunner(app)
    await runner.setup()
    port = int(os.environ.get("PORT", "8000"))
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()
    logger.info("Health server listening on port %d", port)
    return runner


async def run_bot() -> None:
    settings = get_settings()

    db = Database(settings.database_path)
    await db.connect()

    matchmaker = create_matchmaker(settings.redis_url)
    global_limiter = TokenBucketRateLimiter(rate_per_second=settings.global_messages_per_second)
    user_limiter = UserRateLimiter(
        max_messages=settings.user_rate_limit_count,
        window_seconds=settings.user_rate_limit_window_seconds,
        search_cooldown_seconds=settings.search_cooldown_seconds,
    )

    bot = Bot(token=settings.bot_token)
    sender = SafeSender(bot=bot, rate_limiter=global_limiter)
    ai_engine = MiaAIEngine(settings=settings, db=db)
    ctx = AppContext(
        settings=settings,
        db=db,
        matchmaker=matchmaker,
        user_limiter=user_limiter,
        sender=sender,
        last_partner={},
        ai_engine=ai_engine,
    )

    dp = Dispatcher()
    dp.include_router(create_router(ctx))

    backend_name = "RedisMatchmaker" if settings.redis_url else "InMemoryMatchmaker"
    logger.info("Starting Telegram Random Chat Bot using %s...", backend_name)

    health_runner = await _start_health_server()
    try:
        await _set_bot_commands(bot)
        await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())
    finally:
        logger.info("Shutting down...")
        await health_runner.cleanup()
        await matchmaker.close()
        await db.close()
        await bot.session.close()


if __name__ == "__main__":
    try:
        asyncio.run(run_bot())
    except (KeyboardInterrupt, SystemExit):
        pass
