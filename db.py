import json
import os
import aiosqlite
from datetime import date, datetime, timedelta
from config import FREE_DAILY_LIMIT, PASS_DURATION_DAYS, ADMIN_IDS

DB_PATH = "beat_lab_de.db"

# Колонки, добавленные позже. Старые базы дополняются через ALTER TABLE.
USER_EXTRA_COLUMNS = {
    "mixer_free_used": "INTEGER DEFAULT 0",  # одноразовая бесплатная попытка пульта (микс/дорожка/голос)
}

TRACK_EXTRA_COLUMNS = {
    "title": "TEXT",
    "seed": "INTEGER",
    "duration": "INTEGER",
    "kind": "TEXT",       # beat / loop / mix / layer
    "parent_id": "INTEGER",
    "meta": "TEXT",       # JSON-рецепт (для микса/дорожек/лупа)
}

async def _migrate_table(db, table: str, columns: dict):
    """Безопасная миграция: добавляет недостающие колонки, существующие данные не трогает."""
    async with db.execute(f"PRAGMA table_info({table})") as cur:
        existing = {row[1] for row in await cur.fetchall()}
    for name, col_type in columns.items():
        if name not in existing:
            await db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {col_type}")


async def _migrate_tracks(db):
    await _migrate_table(db, "tracks", TRACK_EXTRA_COLUMNS)


async def _migrate_users(db):
    await _migrate_table(db, "users", USER_EXTRA_COLUMNS)

async def init_db():
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS users (
                tg_id INTEGER PRIMARY KEY,
                username TEXT,
                is_subscribed INTEGER DEFAULT 0,
                subscription_until TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                mixer_free_used INTEGER DEFAULT 0
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS tracks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                style TEXT,
                bpm INTEGER,
                file_path TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                title TEXT,
                seed INTEGER,
                duration INTEGER,
                kind TEXT,
                parent_id INTEGER,
                meta TEXT
            )
        """)
        await _migrate_users(db)
        await _migrate_tracks(db)
        await db.execute("CREATE INDEX IF NOT EXISTS idx_tracks_user ON tracks (user_id, id)")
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

async def has_active_pass(tg_id: int) -> bool:
    """True, если у пользователя действует Beat Lab De Pass (подписка не истекла)."""
    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute(
            "SELECT is_subscribed, subscription_until FROM users WHERE tg_id=?",
            (tg_id,),
        ) as cur:
            user = await cur.fetchone()
    if not user or not user[0] or not user[1]:
        return False
    try:
        return datetime.fromisoformat(user[1]) > datetime.now()
    except ValueError:
        return False


async def mixer_access(tg_id: int) -> str:
    """Доступ к платным действиям пульта (микс, дорожка, голос): 'admin' | 'pass' | 'trial' | 'locked'."""
    if tg_id in ADMIN_IDS:
        return "admin"
    if await has_active_pass(tg_id):
        return "pass"
    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute(
            "SELECT mixer_free_used FROM users WHERE tg_id=?", (tg_id,)
        ) as cur:
            row = await cur.fetchone()
    used = bool(row and row[0])
    return "locked" if used else "trial"


async def reserve_mixer_trial(tg_id: int) -> bool:
    """Атомарно занимает бесплатную попытку пульта у свободного пользователя.

    Админ и Pass всегда True, колонку не трогаем. False, если попытка уже использована.
    Вызывать в начале платного действия; при ошибке - release_mixer_trial.
    """
    if tg_id in ADMIN_IDS or await has_active_pass(tg_id):
        return True
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            "UPDATE users SET mixer_free_used=1 WHERE tg_id=? AND COALESCE(mixer_free_used, 0)=0",
            (tg_id,),
        )
        await db.commit()
        return cur.rowcount > 0


async def release_mixer_trial(tg_id: int):
    """Отменяет занятие попытки, если действие не удалось. Админ и Pass - пустая операция."""
    if tg_id in ADMIN_IDS or await has_active_pass(tg_id):
        return
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("UPDATE users SET mixer_free_used=0 WHERE tg_id=?", (tg_id,))
        await db.commit()


async def check_daily_limit(tg_id: int):
    if tg_id in ADMIN_IDS:
        return True, -1
    if await has_active_pass(tg_id):
        return True, -1
    today = date.today().isoformat()
    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute(
            "SELECT count FROM daily_counts WHERE user_id=? AND date=?",
            (tg_id, today)
        ) as cur:
            row = await cur.fetchone()
        count = row[0] if row else 0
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

async def save_track(tg_id: int, style: str, bpm: int, file_path: str, title: str = None,
                     seed: int = None, duration: int = None, kind: str = "beat",
                     parent_id: int = None, meta=None):
    """Сохраняет трек в историю и возвращает его id."""
    if meta is not None and not isinstance(meta, str):
        meta = json.dumps(meta, ensure_ascii=False)
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            "INSERT INTO tracks (user_id, style, bpm, file_path, title, seed, duration, kind, parent_id, meta) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (tg_id, style, bpm, file_path, title, seed, duration, kind, parent_id, meta)
        )
        await db.commit()
        return cur.lastrowid

def _track_dict(row) -> dict:
    d = dict(row)
    d["kind"] = d.get("kind") or "beat"
    d["title"] = d.get("title") or f"Трек #{d['id']}"
    meta = d.get("meta")
    if isinstance(meta, str) and meta:
        try:
            d["meta"] = json.loads(meta)
        except ValueError:
            d["meta"] = {}
    else:
        d["meta"] = {}
    return d

_TRACK_COLS = ("id, user_id, style, bpm, file_path, created_at, title, seed, duration, kind, parent_id, meta")

async def get_track(track_id: int, tg_id: int):
    """Трек по id — только если он принадлежит этому пользователю."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            f"SELECT {_TRACK_COLS} FROM tracks WHERE id=? AND user_id=?", (track_id, tg_id)
        ) as cur:
            row = await cur.fetchone()
    return _track_dict(row) if row else None

async def count_tracks(tg_id: int) -> int:
    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute("SELECT COUNT(*) FROM tracks WHERE user_id=?", (tg_id,)) as cur:
            return (await cur.fetchone())[0]

async def list_tracks(tg_id: int, limit: int = 5, offset: int = 0):
    """История пользователя, новые сверху."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            f"SELECT {_TRACK_COLS} FROM tracks WHERE user_id=? ORDER BY id DESC LIMIT ? OFFSET ?",
            (tg_id, limit, offset)
        ) as cur:
            rows = await cur.fetchall()
    return [_track_dict(r) for r in rows]

_MIXABLE = "user_id=? AND id<>? AND seed IS NOT NULL AND (kind IS NULL OR kind='beat') AND duration IS NOT NULL"

async def count_mixable(tg_id: int, exclude_id: int) -> int:
    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute(f"SELECT COUNT(*) FROM tracks WHERE {_MIXABLE}", (tg_id, exclude_id)) as cur:
            return (await cur.fetchone())[0]

async def list_mixable(tg_id: int, exclude_id: int, limit: int = 5, offset: int = 0):
    """Биты (с seed), которые можно подмешать к выбранному."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            f"SELECT {_TRACK_COLS} FROM tracks WHERE {_MIXABLE} ORDER BY id DESC LIMIT ? OFFSET ?",
            (tg_id, exclude_id, limit, offset)
        ) as cur:
            rows = await cur.fetchall()
    return [_track_dict(r) for r in rows]

async def find_track_by_seed(tg_id: int, kind: str, seed: int):
    """Последняя запись пользователя заданного вида с этим seed (например, уже сохранённый луп)."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            f"SELECT {_TRACK_COLS} FROM tracks WHERE user_id=? AND kind=? AND seed=? ORDER BY id DESC LIMIT 1",
            (tg_id, kind, seed)
        ) as cur:
            row = await cur.fetchone()
    return _track_dict(row) if row else None


async def find_loop_track(tg_id: int, seed: int, repeats: int):
    """Луп пользователя с этим seed и числом повторов (чтобы не дублировать одну и ту же склейку)."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            f"SELECT {_TRACK_COLS} FROM tracks WHERE user_id=? AND kind='loop' AND seed=? ORDER BY id DESC",
            (tg_id, seed),
        ) as cur:
            rows = await cur.fetchall()
    want = int(repeats)
    for row in rows:
        t = _track_dict(row)
        if int((t["meta"] or {}).get("repeats") or 0) == want:
            return t
    return None


async def delete_track(track_id: int, tg_id: int, remove_file: bool = True) -> bool:
    """Удаляет запись истории (только свою). Файл удаляется, если на него больше никто не ссылается."""
    track = await get_track(track_id, tg_id)
    if not track:
        return False
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("DELETE FROM tracks WHERE id=? AND user_id=?", (track_id, tg_id))
        await db.commit()
        still_used = False
        if track.get("file_path"):
            async with db.execute(
                "SELECT COUNT(*) FROM tracks WHERE file_path=?", (track["file_path"],)
            ) as cur:
                still_used = (await cur.fetchone())[0] > 0
    if remove_file and track.get("file_path") and not still_used:
        try:
            os.remove(track["file_path"])
        except OSError:
            pass
    return True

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
