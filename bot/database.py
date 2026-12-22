from __future__ import annotations

from pathlib import Path
from typing import Optional

import aiosqlite


class Database:
    """Async SQLite persistence for users, reports, and bans."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._conn: Optional[aiosqlite.Connection] = None

    async def connect(self) -> None:
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self.db_path)
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.execute("PRAGMA synchronous=NORMAL;")
        await self._init_schema()

    async def _init_schema(self) -> None:
        assert self._conn is not None
        await self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY,
                username TEXT,
                first_name TEXT,
                chats_started INTEGER NOT NULL DEFAULT 0,
                is_banned INTEGER NOT NULL DEFAULT 0,
                ban_reason TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_seen_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                reporter_id INTEGER NOT NULL,
                reported_id INTEGER NOT NULL,
                reason TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(reporter_id, reported_id)
            );

            CREATE TABLE IF NOT EXISTS ai_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                character_name TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE INDEX IF NOT EXISTS idx_ai_messages_user_char
            ON ai_messages (user_id, character_name, id);

            CREATE TABLE IF NOT EXISTS ai_usage (
                user_id INTEGER NOT NULL,
                usage_date TEXT NOT NULL,
                count INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (user_id, usage_date)
            );
            """
        )
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def upsert_user(
        self,
        user_id: int,
        username: Optional[str] = None,
        first_name: Optional[str] = None,
    ) -> None:
        assert self._conn is not None
        await self._conn.execute(
            """
            INSERT INTO users (user_id, username, first_name)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                username = excluded.username,
                first_name = excluded.first_name,
                last_seen_at = CURRENT_TIMESTAMP
            """,
            (user_id, username, first_name),
        )
        await self._conn.commit()

    async def increment_chats_started(self, *user_ids: int) -> None:
        if not user_ids:
            return
        assert self._conn is not None
        placeholders = ",".join("?" for _ in user_ids)
        await self._conn.execute(
            f"UPDATE users SET chats_started = chats_started + 1 WHERE user_id IN ({placeholders})",
            tuple(user_ids),
        )
        await self._conn.commit()

    async def is_banned(self, user_id: int) -> bool:
        assert self._conn is not None
        async with self._conn.execute(
            "SELECT is_banned FROM users WHERE user_id = ?",
            (user_id,),
        ) as cursor:
            row = await cursor.fetchone()
            return bool(row and row[0])

    async def ban_user(self, user_id: int, reason: str = "Banned by admin") -> None:
        assert self._conn is not None
        await self._conn.execute(
            """
            INSERT INTO users (user_id, is_banned, ban_reason)
            VALUES (?, 1, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                is_banned = 1,
                ban_reason = excluded.ban_reason
            """,
            (user_id, reason),
        )
        await self._conn.commit()

    async def unban_user(self, user_id: int) -> None:
        assert self._conn is not None
        await self._conn.execute(
            "UPDATE users SET is_banned = 0, ban_reason = NULL WHERE user_id = ?",
            (user_id,),
        )
        await self._conn.commit()

    async def record_report(
        self,
        reporter_id: int,
        reported_id: int,
        reason: str = "Inappropriate behavior",
        auto_ban_threshold: int = 5,
    ) -> tuple[bool, int, bool]:
        """Record a unique report.

        Returns:
            (is_new_report, total_unique_reports, was_auto_banned)
        """
        assert self._conn is not None
        cursor = await self._conn.execute(
            """
            INSERT OR IGNORE INTO reports (reporter_id, reported_id, reason)
            VALUES (?, ?, ?)
            """,
            (reporter_id, reported_id, reason),
        )
        is_new = cursor.rowcount > 0

        async with self._conn.execute(
            "SELECT COUNT(*) FROM reports WHERE reported_id = ?",
            (reported_id,),
        ) as count_cursor:
            row = await count_cursor.fetchone()
            total_reports = int(row[0]) if row else 0

        auto_banned = False
        if is_new and total_reports >= auto_ban_threshold:
            await self._conn.execute(
                """
                INSERT INTO users (user_id, is_banned, ban_reason)
                VALUES (?, 1, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    is_banned = 1,
                    ban_reason = excluded.ban_reason
                """,
                (reported_id, f"Auto-banned after {total_reports} reports"),
            )
            auto_banned = True

        await self._conn.commit()
        return is_new, total_reports, auto_banned

    async def get_summary_stats(self) -> tuple[int, int]:
        """Return (total_users, banned_users)."""
        assert self._conn is not None
        async with self._conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(is_banned), 0) FROM users"
        ) as cursor:
            row = await cursor.fetchone()
            if not row:
                return 0, 0
            return int(row[0]), int(row[1])

    async def append_ai_message(
        self,
        user_id: int,
        character_name: str,
        role: str,
        content: str,
        max_turns: int = 14,
    ) -> None:
        """Persist an AI conversation turn and trim old turns beyond `max_turns`."""
        assert self._conn is not None
        await self._conn.execute(
            """
            INSERT INTO ai_messages (user_id, character_name, role, content)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, character_name, role, content),
        )
        await self._conn.execute(
            """
            DELETE FROM ai_messages
            WHERE user_id = ? AND character_name = ?
              AND id NOT IN (
                  SELECT id FROM ai_messages
                  WHERE user_id = ? AND character_name = ?
                  ORDER BY id DESC
                  LIMIT ?
              )
            """,
            (user_id, character_name, user_id, character_name, max_turns),
        )
        await self._conn.commit()

    async def get_ai_history(
        self,
        user_id: int,
        character_name: str,
        limit: int = 14,
    ) -> list[dict[str, str]]:
        """Return chronological list of {'role': ..., 'content': ...} for one user."""
        assert self._conn is not None
        async with self._conn.execute(
            """
            SELECT role, content FROM (
                SELECT id, role, content
                FROM ai_messages
                WHERE user_id = ? AND character_name = ?
                ORDER BY id DESC
                LIMIT ?
            ) sub
            ORDER BY id ASC
            """,
            (user_id, character_name, limit),
        ) as cursor:
            rows = await cursor.fetchall()
            return [{"role": str(row[0]), "content": str(row[1])} for row in rows]

    async def clear_ai_history(self, user_id: int, character_name: str) -> None:
        """Delete stored AI conversation history for one user and character."""
        assert self._conn is not None
        await self._conn.execute(
            "DELETE FROM ai_messages WHERE user_id = ? AND character_name = ?",
            (user_id, character_name),
        )
        await self._conn.commit()

    async def increment_ai_usage(self, user_id: int, usage_date: str) -> int:
        """Increment and return today's AI request count for a user."""
        assert self._conn is not None
        await self._conn.execute(
            """
            INSERT INTO ai_usage (user_id, usage_date, count)
            VALUES (?, ?, 1)
            ON CONFLICT(user_id, usage_date) DO UPDATE SET
                count = count + 1
            """,
            (user_id, usage_date),
        )
        await self._conn.commit()
        async with self._conn.execute(
            "SELECT count FROM ai_usage WHERE user_id = ? AND usage_date = ?",
            (user_id, usage_date),
        ) as cursor:
            row = await cursor.fetchone()
            return int(row[0]) if row else 1

    async def get_ai_usage(self, user_id: int, usage_date: str) -> int:
        """Return today's AI request count for a user."""
        assert self._conn is not None
        async with self._conn.execute(
            "SELECT count FROM ai_usage WHERE user_id = ? AND usage_date = ?",
            (user_id, usage_date),
        ) as cursor:
            row = await cursor.fetchone()
            return int(row[0]) if row else 0
