import aiosqlite
from datetime import date, datetime, timedelta
from config import FREE_DAILY_LIMIT, PASS_DURATION_DAYS

DB_PATH = "beat_lab_de.db"

async def init_db():
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS users (
                tg_id INTEGER PRIMARY KEY,
                username TEXT,
                is_subscribed INTEGER DEFAULT 0,
                subscription_until TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS tracks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                style TEXT,
                bpm INTEGER,
                file_path TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS daily_counts (
                user_id INTEGER,
                date TEXT,
                count INTEGER DEFAULT 0,
                PRIMARY KEY (user_id, date)
            )
        """)
        await db.commit()

async def get_or_create_user(tg_id: int, username: str = None):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT OR IGNORE INTO users (tg_id, username) VALUES (?, ?)",
            (tg_id, username)
        )
        await db.commit()

async def check_daily_limit(tg_id: int):
    today = date.today().isoformat()
    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute(
            "SELECT count FROM daily_counts WHERE user_id=? AND date=?",
            (tg_id, today)
        ) as cur:
            row = await cur.fetchone()
        count = row[0] if row else 0

        async with db.execute(
            "SELECT is_subscribed, subscription_until FROM users WHERE tg_id=?",
            (tg_id,)
        ) as cur:
            user = await cur.fetchone()

    is_sub = False
    if user and user[0] and user[1]:
        try:
            is_sub = datetime.fromisoformat(user[1]) > datetime.now()
        except ValueError:
            is_sub = False

    if is_sub:
        return True, -1

    remaining = FREE_DAILY_LIMIT - count
    return remaining > 0, max(0, remaining)

async def increment_daily_count(tg_id: int):
    today = date.today().isoformat()
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT INTO daily_counts (user_id, date, count) VALUES (?, ?, 1) "
            "ON CONFLICT(user_id, date) DO UPDATE SET count = count + 1",
            (tg_id, today)
        )
        await db.commit()

async def save_track(tg_id: int, style: str, bpm: int, file_path: str):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT INTO tracks (user_id, style, bpm, file_path) VALUES (?, ?, ?, ?)",
            (tg_id, style, bpm, file_path)
        )
        await db.commit()

async def activate_subscription(tg_id: int):
    until = (datetime.now() + timedelta(days=PASS_DURATION_DAYS)).isoformat()
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT INTO users (tg_id, is_subscribed, subscription_until) VALUES (?, 1, ?) "
            "ON CONFLICT(tg_id) DO UPDATE SET is_subscribed=1, subscription_until=?",
            (tg_id, until, until)
        )
        await db.commit()

async def get_user_tracks(tg_id: int, limit: int = 10):
    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute(
            "SELECT style, bpm, file_path, created_at FROM tracks "
            "WHERE user_id=? ORDER BY id DESC LIMIT ?",
            (tg_id, limit)
        ) as cur:
            return await cur.fetchall()
