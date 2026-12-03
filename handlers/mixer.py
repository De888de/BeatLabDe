"""🎚 Пульт: история битов, луп, микс двух битов, новая дорожка, удаление.

Лимиты: микс, новая дорожка и голос — платные действия пульта (одна бесплатная попытка навсегда,
затем нужен Pass; админ — без ограничений). Каждое такое действие также считается генерацией
(дневной лимит; админы и Pass — безлимит). Открытие трека из истории и луп (выбор 2x-5x) бесплатны всегда.
Кнопка «Пульт» под только что созданным битом открывает пульт этого бита (выбор дорожки),
из главного меню — историю. Все запросы фильтруются по владельцу трека.
callback_data использует id записей истории и укладывается в 64 байта.
"""
import asyncio
import math
import os
import random
import tempfile
import time

from aiogram import F, Router
from aiogram.types import (
    CallbackQuery, FSInputFile, InlineKeyboardButton, InlineKeyboardMarkup, Message,
)

from audio.convert import ARTIST, SITE_URL, wav_to_ogg
from audio.layers import LAYER_BUTTONS, LAYER_KINDS, LAYER_NAMES
from audio.share import clean_title, cover_thumbnail, export_share_mp3, share_caption
from audio.mixer import (
    MIX_MODES, add_layers, layer_title, mix_beats, mix_title, new_layer, render_recipe,
)
from audio.synth import (
    VALID_LENGTHS, generate_loop_repeats, loop_bars_for_bpm,
    loop_repeat_choices, loop_unit_seconds,
)
from audio.titles import generate_title, sanitize_filename
from config import BOT_URL, BPM_MAX, BPM_MIN, COVER_PATH, VALID_STYLES
from audio.voice import MAX_VOICE_SEC, VoiceError, load_voice, mix_voice, validate_voice
from audio.voice_fx import FX_CODES, VOICE_FX, voice_title
from db import (
    check_daily_limit, count_mixable, count_tracks, delete_track, find_loop_track,
    find_track_by_seed, get_or_create_user, get_track, increment_daily_count,
    list_mixable, list_tracks, mixer_access, release_mixer_trial, reserve_mixer_trial,
    save_track,
)
from handlers.common import (
    MIXER_LOCKED_TEXT, MIXER_STATUS, beat_caption, buy_pass_menu, format_seconds,
    main_menu, notify_limit_reached, notify_mixer_locked, show_screen, track_file_path,
)

router = Router()

PAGE_SIZE = 5
KIND_ICON = {"beat": "🥁", "loop": "🔁", "mix": "🎛", "layer": "➕", "voice": "🎤"}

# Ожидание голосовой записи: user_id -> (id трека, время истечения). В памяти: при перезапуске бота сбрасывается.
VOICE_TTL = 600
VOICE_PENDING = {}          # uid -> (track_id, expires) ожидание записи
VOICE_SESSION = {}          # uid -> {track_id, path, expires, charged, remaining}
VOICE_PENDING_DIR = "tracks/pending"
VOICE_MAX_FILE = 20 * 1024 * 1024
AUDIO_EXTS = {".ogg", ".oga", ".opus", ".mp3", ".wav", ".m4a", ".aac", ".flac", ".webm"}


# --- Разметка ---

def track_label(t: dict, max_len: int = 58) -> str:
    """'<иконка> <название> · стиль · BPM · сек' (кнопка списка)."""
    tail = f" · {t['style']} · {t['bpm']} BPM"
    if t.get("duration"):
        tail += f" · {t['duration']} с"
    head = f"{KIND_ICON.get(t['kind'], '🥁')} "
    room = max(8, max_len - len(head) - len(tail))
    title = t["title"] if len(t["title"]) <= room else t["title"][:room - 1].rstrip() + "…"
    return head + title + tail


def _nav_row(prefix: str, page: int, pages: int):
    row = []
    if page > 0:
        row.append(InlineKeyboardButton(text="⬅️", callback_data=f"{prefix}{page - 1}"))
    row.append(InlineKeyboardButton(text=f"{page + 1}/{pages}", callback_data=f"{prefix}{page}"))
    if page < pages - 1:
        row.append(InlineKeyboardButton(text="➡️", callback_data=f"{prefix}{page + 1}"))
    return row


def can_loop(t: dict) -> bool:
    return (
        t["kind"] == "beat" and t.get("seed") is not None
        and t.get("duration") in VALID_LENGTHS
    )


def can_mix(t: dict) -> bool:
    return t["kind"] == "beat" and t.get("seed") is not None and bool(t.get("duration"))


def can_layer(t: dict) -> bool:
    if t["kind"] == "beat":
        return t.get("seed") is not None and bool(t.get("duration"))
    if t["kind"] == "loop":
        return t.get("seed") is not None
    if t["kind"] == "layer":
        return bool(t["meta"].get("base")) and bool(t["meta"].get("layers"))
    return False


def is_loop_based(t: dict) -> bool:
    """Луп ×N или цепочка дорожек поверх лупа: длина всегда N кругов лупа."""
    if t["kind"] == "loop":
        return True
    return t["kind"] == "layer" and (t["meta"].get("base") or {}).get("kind") == "loop"


def loop_recipe(t: dict) -> dict:
    """Рецепт основы-лупа {kind=loop, style, bpm, seed, bars, repeats, duration, title} для лупа и слоёв на нём."""
    if t["kind"] == "layer":
        return dict(t["meta"]["base"])
    meta = t.get("meta") or {}
    return {
        "kind": "loop", "style": t["style"], "bpm": t["bpm"], "seed": t["seed"],
        "duration": t["duration"], "title": t["title"],
        "bars": meta.get("bars") or loop_bars_for_bpm(int(t["bpm"])),
        "repeats": int(meta.get("repeats") or 1),
    }


def can_voice(t: dict) -> bool:
    """Голос накладывается на бит, слои, луп или микс (их можно пересобрать нужной длины по рецепту)."""
    kind = t["kind"]
    if kind == "loop":
        return t.get("seed") is not None
    if kind == "mix":
        meta = t.get("meta") or {}
        return all(k in meta for k in ("a", "b", "mode"))
    return can_layer(t)


def voice_base(t: dict) -> dict:
    """Рецепт основы для голоса: kind + параметры, достаточные чтобы пересобрать исходник."""
    kind = t["kind"]
    if kind == "layer":
        base = dict(t["meta"]["base"])
        base["layers"] = list(t["meta"]["layers"])
        base["style"], base["bpm"] = t["style"], t["bpm"]
        base["kind"] = "loop" if base.get("kind") == "loop" else "layer"
        return base
    if kind == "loop":
        meta = t.get("meta") or {}
        return {
            "kind": "loop",
            "style": t["style"], "bpm": t["bpm"], "seed": t["seed"],
            "duration": t["duration"],
            "bars": meta.get("bars") or loop_bars_for_bpm(int(t["bpm"])),
            "repeats": int(meta.get("repeats") or 1),
        }
    if kind == "mix":
        meta = t.get("meta") or {}
        return {
            "kind": "mix",
            "style": t["style"], "bpm": t["bpm"],
            "duration": t["duration"],
            "mode": meta["mode"], "a": meta["a"], "b": meta["b"],
        }
    return {"kind": "beat", "style": t["style"], "bpm": t["bpm"], "duration": t["duration"], "seed": t["seed"]}


def can_regenerate(t: dict) -> bool:
    kind = t["kind"]
    meta = t["meta"]
    if kind == "beat":
        return t.get("seed") is not None and bool(t.get("duration"))
    if kind == "loop":
        return t.get("seed") is not None
    if kind == "mix":
        return all(k in meta for k in ("a", "b", "mode"))
    if kind == "layer":
        return bool(meta.get("base")) and bool(meta.get("layers"))
    return False


def share_row(track_id: int):
    """Кнопка «📤 Отправить» (бесплатно): чистое имя + обложка, без кнопок пульта."""
    return [InlineKeyboardButton(text="📤 Отправить", callback_data=f"mx_s_{track_id}")]


def result_menu(style: str, bpm: int, duration: int, seed: int, track_id: int = None, voice_id: int = None):
    """Клавиатура под только что созданным битом. «Пульт» открывает дорожки этого бита.

    voice_id — трек, на который наложится голос (луп ×N, а не исходный 8/16/30 с бит).
    """
    # callback_data до 64 байт: loop_hip-hop_200_30_2147483647_5 = 32 байта
    rows = [
        [
            InlineKeyboardButton(text="🔁 Луп", callback_data=f"loop_{style}_{bpm}_{duration}_{seed}"),
            InlineKeyboardButton(text="🎲 Ещё вариант", callback_data=f"more_{style}_{bpm}_{duration}"),
        ],
    ]
    vid = voice_id or track_id
    if vid:
        rows.append([
            InlineKeyboardButton(text="🎤 Голос", callback_data=f"mx_v_{vid}"),
            *share_row(vid),
        ])
    # «Пульт» под лупом открывает пульт самого лупа (голос на луп); дорожки бита доступны оттуда
    desk_id = voice_id or track_id
    if desk_id:
        pult = f"mx_lay_{desk_id}"
    else:
        pult = "mx_l_0"
    rows.append([
        InlineKeyboardButton(text="🎚 Пульт", callback_data=pult),
        InlineKeyboardButton(text="🎛 Меню", callback_data="main_menu"),
    ])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def track_menu(t: dict) -> InlineKeyboardMarkup:
    rows = []
    first = []
    if can_loop(t):
        first.append(InlineKeyboardButton(
            text="🔁 Луп",
            callback_data=f"loop_{t['style']}_{t['bpm']}_{t['duration']}_{t['seed']}",
        ))
    if can_mix(t):
        first.append(InlineKeyboardButton(text="🎛 Миксовать", callback_data=f"mx_b_{t['id']}_0"))
    if first:
        rows.append(first)
    second = []
    if can_layer(t):
        second.append(InlineKeyboardButton(text="➕ Новая дорожка", callback_data=f"mx_lay_{t['id']}"))
    second.append(InlineKeyboardButton(text="🗑 Удалить", callback_data=f"mx_del_{t['id']}"))
    rows.append(second)
    third = []
    if can_voice(t):
        third.append(InlineKeyboardButton(text="🎤 Голос", callback_data=f"mx_v_{t['id']}"))
    third += share_row(t["id"])
    rows.append(third)
    rows.append([
        InlineKeyboardButton(text="⬅️ К списку", callback_data="mx_l_0"),
        InlineKeyboardButton(text="🎛 Меню", callback_data="main_menu"),
    ])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def beat_desk_menu(t: dict) -> InlineKeyboardMarkup:
    """Пульт конкретного бита: выбор дорожки + микс / голос / история."""
    rows = [[InlineKeyboardButton(text=LAYER_BUTTONS[k], callback_data=f"mx_y_{t['id']}_{k}")]
            for k in LAYER_KINDS]
    extra = []
    if can_mix(t):
        extra.append(InlineKeyboardButton(text="🎛 Миксовать", callback_data=f"mx_b_{t['id']}_0"))
    if can_voice(t):
        extra.append(InlineKeyboardButton(text="🎤 Голос", callback_data=f"mx_v_{t['id']}"))
    if extra:
        rows.append(extra)
    rows.append([
        InlineKeyboardButton(text="📋 История", callback_data="mx_l_0"),
        InlineKeyboardButton(text="🎛 Меню", callback_data="main_menu"),
    ])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def loop_desk_menu(t: dict) -> InlineKeyboardMarkup:
    """Пульт лупа (и цепочки дорожек на лупе): дорожки и голос ложатся на весь луп ×N."""
    rows = [[InlineKeyboardButton(text=LAYER_BUTTONS[k], callback_data=f"mx_y_{t['id']}_{k}")]
            for k in LAYER_KINDS]
    rows.append([InlineKeyboardButton(text="🎤 Голос", callback_data=f"mx_v_{t['id']}")])
    rows.append([
        InlineKeyboardButton(text="📋 История", callback_data="mx_l_0"),
        InlineKeyboardButton(text="🎛 Меню", callback_data="main_menu"),
    ])
    return InlineKeyboardMarkup(inline_keyboard=rows)


async def show_loop_desk(callback: CallbackQuery, track: dict):
    status = MIXER_STATUS[await mixer_access(callback.from_user.id)]
    base = loop_recipe(track)
    n = int(base.get("repeats") or 1)
    text = (
        f"🎚 **Пульт** · {track['title']}\n{status}\n\n"
        f"➕ **Новая дорожка на луп ×{n}**\nДорожка ляжет на весь луп "
        f"({track['style']} · {track['bpm']} BPM · {track['duration']} с), длина не изменится. "
        "Считается как обычная генерация.\n🎤 **Голос** тоже ляжет на весь луп."
    )
    await show_screen(callback, text, loop_desk_menu(track))


async def show_beat_desk(callback: CallbackQuery, track: dict, header: str = None):
    status = MIXER_STATUS[await mixer_access(callback.from_user.id)]
    dur = f"{track['duration']} с" if track.get("duration") else ""
    text = (
        f"🎚 **Пульт** · {track['title']}\n{status}\n\n"
        f"➕ **Новая дорожка**\nВыбери, что добавить поверх бита "
        f"(в той же тональности и BPM). Считается как обычная генерация.\n"
        f"{track['style']} · {track['bpm']} BPM" + (f" · {dur}" if dur else "")
    )
    if header:
        text = f"{header}\n\n{text}"
    await show_screen(callback, text, beat_desk_menu(track))


def result_menu_for(track_id: int, can_add_layer: bool, re_effect: bool = False,
                    loop_based: bool = False) -> InlineKeyboardMarkup:
    rows = []
    if re_effect:
        rows.append([InlineKeyboardButton(text="🔄 Другой эффект", callback_data="mx_ee")])
    if can_add_layer:
        rows.append([
            InlineKeyboardButton(text="➕ Ещё дорожка", callback_data=f"mx_lay_{track_id}"),
            InlineKeyboardButton(text="🎤 Голос", callback_data=f"mx_v_{track_id}"),
        ])
    rows.append(share_row(track_id))
    rows.append([
        InlineKeyboardButton(text="🎚 Пульт", callback_data=f"mx_lay_{track_id}" if loop_based else "mx_l_0"),
        InlineKeyboardButton(text="🎛 Меню", callback_data="main_menu"),
    ])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def _voice_note(meta: dict) -> str:
    code = meta.get("effect") or "n"
    fx = VOICE_FX.get(code, {})
    if fx.get("title"):
        note = f"🎤 Голос ({fx['title']})"
    else:
        note = "🎤 Голос поверх бита"
    if meta.get("extended"):
        note += " · бит продлён под голос"
    if meta.get("trimmed"):
        note += " · запись обрезана"
    return note


def _caption_for(t: dict) -> str:
    kind = t["kind"]
    meta = t["meta"]
    if kind == "loop":
        bars = meta.get("bars") or loop_bars_for_bpm(int(t["bpm"]))
        repeats = meta.get("repeats")
        return beat_caption(
            t["title"], t["style"], t["bpm"],
            bars=bars, repeats=repeats, duration=t.get("duration"),
        )
    if kind == "mix":
        mode = meta.get("mode")
        note = f"🎛 Микс: {MIX_MODES[mode][0]}" if mode in MIX_MODES else "🎛 Микс"
        return beat_caption(t["title"], t["style"], t["bpm"], duration=t.get("duration"), note=note)
    if kind == "voice":
        return beat_caption(t["title"], t["style"], t["bpm"], duration=t.get("duration"), note=_voice_note(meta))
    if kind == "layer":
        names = ", ".join(LAYER_NAMES.get(l["kind"], l["kind"]) for l in meta.get("layers", []))
        note = f"➕ Дорожки: {names}" if names else None
        return beat_caption(t["title"], t["style"], t["bpm"], duration=t.get("duration"), note=note)
    return beat_caption(t["title"], t["style"], t["bpm"], duration=t.get("duration"))


# --- Файлы ---

async def ensure_track_file(t: dict):
    """Путь к OGG из истории; если файла нет — пересобирает по seed/рецепту. None, если нельзя."""
    path = t.get("file_path")
    if path and os.path.isfile(path):
        return path
    if not can_regenerate(t):
        return None
    path = path or track_file_path(t["user_id"], sanitize_filename(t["title"]), f"restored_{t['id']}")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        wav = os.path.join(tmp, "restore.wav")
        result = await asyncio.to_thread(render_recipe, t, wav)
        if not result:
            return None
        await asyncio.to_thread(wav_to_ogg, wav, path, t["title"], seed=t.get("seed"))
    return path


async def _render_to_ogg(render_fn, title: str, dest_path: str, seed=None):
    """Рендерит WAV в потоке, конвертирует в OGG с тегами авторства в dest_path."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        wav = os.path.join(tmp, "out.wav")
        await asyncio.to_thread(render_fn, wav)
        await asyncio.to_thread(wav_to_ogg, wav, dest_path, title, seed=seed)


async def _gate_paid(callback: CallbackQuery):
    """Доступ к платным действиям пульта (микс/дорожка/голос) и дневной лимит.

    Возвращает remaining дневного лимита или None, если нельзя. Попытку не занимает.
    """
    tg_id = callback.from_user.id
    await get_or_create_user(tg_id, callback.from_user.username)
    if await mixer_access(tg_id) == "locked":
        await notify_mixer_locked(callback)
        return None
    can_gen, remaining = await check_daily_limit(tg_id)
    if not can_gen:
        await notify_limit_reached(callback)
        return None
    return remaining


async def _gate_paid_message(message: Message):
    """То же, что _gate_paid, для входящего голосового/аудио."""
    tg_id = message.from_user.id
    await get_or_create_user(tg_id, message.from_user.username)
    if await mixer_access(tg_id) == "locked":
        await message.answer(MIXER_LOCKED_TEXT, reply_markup=buy_pass_menu(), parse_mode="Markdown")
        return None
    can_gen, remaining = await check_daily_limit(tg_id)
    if not can_gen:
        await message.answer(
            "⛔ Дневной лимит исчерпан (3 трека).\nКупите **Beat Lab De Pass** за 250 ⭐:",
            reply_markup=buy_pass_menu(), parse_mode="Markdown",
        )
        return None
    return remaining


async def _claim_trial(uid: int, on_locked):
    """Занимает бесплатную попытку (админ/Pass без изменений). False, если уже использована."""
    if await reserve_mixer_trial(uid):
        return True
    await on_locked()
    return False


async def _last_track_notice(callback: CallbackQuery, remaining: int):
    if remaining != -1 and remaining <= 1:
        await callback.message.answer(
            "Это был последний трек на сегодня.\nКупите Pass для безлимита:",
            reply_markup=buy_pass_menu(),
        )


def _parse_ids(data: str, prefix: str, count: int):
    try:
        parts = data[len(prefix):].split("_")
        if len(parts) != count:
            return None
        return [int(x) for x in parts]
    except ValueError:
        return None


# --- Список (история) ---

async def show_history(callback: CallbackQuery, page: int = 0, header: str = None):
    uid = callback.from_user.id
    total = await count_tracks(uid)
    pages = max(1, math.ceil(total / PAGE_SIZE))
    page = max(0, min(page, pages - 1))
    status = MIXER_STATUS[await mixer_access(uid)]
    if total == 0:
        text = f"🎚 **Пульт**\n{status}\nИстория пуста. Создай первый бит — он появится здесь."
        markup = InlineKeyboardMarkup(inline_keyboard=[
            [InlineKeyboardButton(text="🎛 Создать бит", callback_data="choose_style")],
            [InlineKeyboardButton(text="⬅️ Меню", callback_data="main_menu")],
        ])
    else:
        tracks = await list_tracks(uid, PAGE_SIZE, page * PAGE_SIZE)
        text = (
            f"🎚 **Пульт**\n{status}\n"
            f"История битов: {total}. Выбери трек — луп бесплатно; микс, дорожка и голос — попытка или Pass.\n"
            f"Страница {page + 1} из {pages}"
        )
        rows = [[InlineKeyboardButton(text=track_label(t), callback_data=f"mx_o_{t['id']}")] for t in tracks]
        if pages > 1:
            rows.append(_nav_row("mx_l_", page, pages))
        rows.append([InlineKeyboardButton(text="⬅️ Меню", callback_data="main_menu")])
        markup = InlineKeyboardMarkup(inline_keyboard=rows)
    if header:
        text = f"{header}\n\n{text}"
    await show_screen(callback, text, markup)


@router.callback_query(F.data.startswith("mx_l_"))
async def mixer_list(callback: CallbackQuery):
    ids = _parse_ids(callback.data, "mx_l_", 1)
    if not ids:
        await callback.answer("Некорректные параметры", show_alert=True)
        return
    await show_history(callback, ids[0])
    await callback.answer()


# --- Открыть трек ---

@router.callback_query(F.data.startswith("mx_o_"))
async def mixer_open(callback: CallbackQuery):
    ids = _parse_ids(callback.data, "mx_o_", 1)
    track = await get_track(ids[0], callback.from_user.id) if ids else None
    if not track:
        await callback.answer("Трек не найден", show_alert=True)
        return
    await callback.answer("Открываю...")
    try:
        path = await ensure_track_file(track)
        if not path:
            await callback.message.answer(
                "⚠️ Файл этого трека удалён, а пересобрать его нельзя (трек создан в старой версии бота).\n"
                "Его можно убрать из истории.",
                reply_markup=track_menu(track),
            )
            return
        await callback.message.answer_audio(
            audio=FSInputFile(path),
            title=track["title"],
            duration=track.get("duration"),
            performer=ARTIST,
            caption=_caption_for(track),
            parse_mode="Markdown",
            reply_markup=track_menu(track),
        )
    except Exception as e:
        await callback.message.answer(f"❌ Не удалось открыть трек: {str(e)}", reply_markup=main_menu())


# --- 🔁 Луп (бесплатно): выбор числа повторов ---

def _parse_loop_callback(data: str):
    """loop_<style>_<bpm>_<duration>_<seed> или ..._<n> (n = 2..5). style: techno|hip-hop|house."""
    parts = data.split("_")
    if len(parts) not in (5, 6) or parts[0] != "loop":
        return None
    style, bpm_s, dur_s, seed_s = parts[1], parts[2], parts[3], parts[4]
    if style not in VALID_STYLES:
        return None
    try:
        bpm, duration, seed = int(bpm_s), int(dur_s), int(seed_s)
    except ValueError:
        return None
    if not (BPM_MIN <= bpm <= BPM_MAX) or duration not in VALID_LENGTHS:
        return None
    if len(parts) == 5:
        return "pick", style, bpm, duration, seed, None
    if not parts[5].isdigit():
        return None
    n = int(parts[5])
    return "run", style, bpm, duration, seed, n


def loop_pick_menu(style: str, bpm: int, duration: int, seed: int) -> tuple:
    """Текст и клавиатура выбора 2x..5x. Кнопки, которые не влезают в 2 минуты, скрываются."""
    bars, choices = loop_repeat_choices(bpm)
    unit = loop_unit_seconds(bpm, bars)
    rows = []
    row = []
    for n in choices:
        label = f"{n}× ({format_seconds(unit * n)})"
        row.append(InlineKeyboardButton(
            text=label, callback_data=f"loop_{style}_{bpm}_{duration}_{seed}_{n}",
        ))
    rows.append(row)
    rows.append([InlineKeyboardButton(text="⬅️ Назад", callback_data="loopx")])
    text = (
        f"🔁 **Луп**\nСколько раз повторить бесшовный луп?\n"
        f"{_bars_ru_local(bars)} · {format_seconds(unit)} каждый. Фейд только в самом конце."
    )
    return text, InlineKeyboardMarkup(inline_keyboard=rows), bars, choices


def _bars_ru_local(n: int) -> str:
    from handlers.common import _bars_ru
    return _bars_ru(n)


@router.callback_query(F.data == "loopx")
async def loop_cancel(callback: CallbackQuery):
    if callback.message.text:
        await callback.message.edit_text("🔁 Луп отменён.")
    else:
        await callback.message.answer("🔁 Луп отменён.")
    await callback.answer()


@router.callback_query(F.data.startswith("loop_"))
async def loop_entry(callback: CallbackQuery):
    parsed = _parse_loop_callback(callback.data)
    if not parsed:
        await callback.answer("Некорректные параметры", show_alert=True)
        return
    action, style, bpm, duration, seed, n = parsed
    if action == "pick":
        text, markup, _bars, choices = loop_pick_menu(style, bpm, duration, seed)
        if not choices:
            await callback.answer("Для этого BPM луп слишком длинный", show_alert=True)
            return
        await show_screen(callback, text, markup)
        await callback.answer()
        return
    await _send_loop_repeats(callback, style, bpm, duration, seed, n)


async def _send_loop_repeats(callback: CallbackQuery, style, bpm, duration, seed, repeats: int):
    """Собирает луп × N, шлёт аудио. Бесплатно, не расходует попытку пульта и дневной лимит."""
    bars, choices = loop_repeat_choices(bpm)
    if repeats not in choices:
        await callback.answer("Столько повторов для этого BPM нельзя (лимит 2 мин)", show_alert=True)
        return
    uid = callback.from_user.id
    await get_or_create_user(uid, callback.from_user.username)
    title = generate_title(style, random.Random(seed))
    loop_title = f"{title} (Loop ×{repeats})"
    total_sec = bars * repeats * 240 / bpm
    dur_int = int(round(total_sec))
    await show_screen(callback, f"🔁 Собираю луп **×{repeats}** ({format_seconds(total_sec)})...")
    await callback.answer()
    try:
        tag = f"loop_{style}_{bpm}_{bars}bars_x{repeats}_{seed}"
        final_path = track_file_path(uid, sanitize_filename(title, max_len=60), tag)
        await _render_to_ogg(
            lambda wav: generate_loop_repeats(style, bpm, wav, seed, repeats, bars)[0],
            loop_title, final_path, seed=seed,
        )
        if not await find_loop_track(uid, seed, repeats):
            await save_track(
                uid, style, bpm, final_path,
                title=loop_title, seed=seed, duration=dur_int, kind="loop",
                meta={"bars": bars, "repeats": repeats},
            )
        loop_row = await find_loop_track(uid, seed, repeats)
        loop_id = loop_row["id"] if loop_row else None
        beat = await find_track_by_seed(uid, "beat", seed)
        track_id = beat["id"] if beat else None
        await callback.message.answer_audio(
            audio=FSInputFile(final_path),
            title=loop_title,
            duration=dur_int,
            performer=ARTIST,
            caption=beat_caption(loop_title, style, bpm, bars=bars, repeats=repeats),
            parse_mode="Markdown",
            reply_markup=result_menu(style, bpm, duration, seed, track_id, voice_id=loop_id),
        )
    except Exception as e:
        await callback.message.answer(f"❌ Ошибка лупа: {str(e)}", reply_markup=main_menu())




# --- Микс ---

@router.callback_query(F.data.startswith("mx_b_"))
async def mixer_pick_second(callback: CallbackQuery):
    ids = _parse_ids(callback.data, "mx_b_", 2)
    if not ids:
        await callback.answer("Некорректные параметры", show_alert=True)
        return
    a_id, page = ids
    uid = callback.from_user.id
    a = await get_track(a_id, uid)
    if not a or not can_mix(a):
        await callback.answer("Этот трек нельзя миксовать", show_alert=True)
        return
    if await _gate_paid(callback) is None:
        return
    total = await count_mixable(uid, a_id)
    back = [InlineKeyboardButton(text="⬅️ К списку", callback_data="mx_l_0")]
    if total == 0:
        await show_screen(
            callback,
            f"🎛 **Микс**: {a['title']}\nДля микса нужен ещё хотя бы один бит в истории.",
            InlineKeyboardMarkup(inline_keyboard=[back]),
        )
        await callback.answer()
        return
    pages = max(1, math.ceil(total / PAGE_SIZE))
    page = max(0, min(page, pages - 1))
    items = await list_mixable(uid, a_id, PAGE_SIZE, page * PAGE_SIZE)
    rows = [[InlineKeyboardButton(text=track_label(t), callback_data=f"mx_m_{a_id}_{t['id']}")] for t in items]
    if pages > 1:
        rows.append(_nav_row(f"mx_b_{a_id}_", page, pages))
    rows.append(back)
    await show_screen(
        callback,
        f"🎛 **Микс**\nA: **{a['title']}**\nВыбери второй бит (B):",
        InlineKeyboardMarkup(inline_keyboard=rows),
    )
    await callback.answer()


@router.callback_query(F.data.startswith("mx_m_"))
async def mixer_pick_mode(callback: CallbackQuery):
    ids = _parse_ids(callback.data, "mx_m_", 2)
    if not ids:
        await callback.answer("Некорректные параметры", show_alert=True)
        return
    a_id, b_id = ids
    uid = callback.from_user.id
    a = await get_track(a_id, uid)
    b = await get_track(b_id, uid)
    if not a or not b or not can_mix(a) or not can_mix(b) or a_id == b_id:
        await callback.answer("Эти треки нельзя смешать", show_alert=True)
        return
    if await _gate_paid(callback) is None:
        return
    lines = "\n".join(f"• {MIX_MODES[m][0]} — {MIX_MODES[m][1]}" for m in ("d", "x", "o"))
    rows = [[InlineKeyboardButton(text=MIX_MODES[m][0], callback_data=f"mx_r_{a_id}_{b_id}_{m}")]
            for m in ("d", "x", "o")]
    rows.append([InlineKeyboardButton(text="⬅️ Назад", callback_data=f"mx_b_{a_id}_0")])
    await show_screen(
        callback,
        f"🎛 **Микс**\nA: **{a['title']}**\nB: **{b['title']}**\n\n{lines}\n\n"
        "B пересобирается в BPM и длине A. Микс считается как обычная генерация.",
        InlineKeyboardMarkup(inline_keyboard=rows),
    )
    await callback.answer()


@router.callback_query(F.data.startswith("mx_r_"))
async def mixer_run_mix(callback: CallbackQuery):
    raw = callback.data[len("mx_r_"):].split("_")
    if len(raw) != 3 or raw[2] not in MIX_MODES or not raw[0].isdigit() or not raw[1].isdigit():
        await callback.answer("Некорректные параметры", show_alert=True)
        return
    a_id, b_id, mode = int(raw[0]), int(raw[1]), raw[2]
    uid = callback.from_user.id
    a = await get_track(a_id, uid)
    b = await get_track(b_id, uid)
    if not a or not b or not can_mix(a) or not can_mix(b) or a_id == b_id:
        await callback.answer("Эти треки нельзя смешать", show_alert=True)
        return

    remaining = await _gate_paid(callback)
    if remaining is None:
        return
    if not await _claim_trial(uid, lambda: notify_mixer_locked(callback)):
        return

    title = mix_title(a["title"], b["title"])
    await show_screen(
        callback,
        f"🎛 Микширую **{title}**\n{MIX_MODES[mode][0]} @ **{a['bpm']} BPM** ({a['duration']} сек)...",
    )
    await callback.answer()

    pa = {"style": a["style"], "bpm": a["bpm"], "duration": a["duration"], "seed": a["seed"], "title": a["title"]}
    pb = {"style": b["style"], "bpm": b["bpm"], "duration": b["duration"], "seed": b["seed"], "title": b["title"]}
    try:
        tag = f"mix_{a['style']}_{a['bpm']}_{a['duration']}s_{random.randrange(16**6):06x}"
        final_path = track_file_path(uid, sanitize_filename(title, max_len=60), tag)
        await _render_to_ogg(lambda wav: mix_beats(pa, pb, mode, wav), title, final_path)
        track_id = await save_track(
            uid, a["style"], a["bpm"], final_path,
            title=title, seed=None, duration=a["duration"], kind="mix", parent_id=a_id,
            meta={"mode": mode, "a": pa, "b": pb},
        )
        await increment_daily_count(uid)
        await callback.message.answer_audio(
            audio=FSInputFile(final_path),
            title=title,
            duration=a["duration"],
            performer=ARTIST,
            caption=beat_caption(
                title, a["style"], a["bpm"], duration=a["duration"], note=f"🎛 Микс: {MIX_MODES[mode][0]}"
            ),
            parse_mode="Markdown",
            reply_markup=result_menu_for(track_id, can_add_layer=False),
        )
        await _last_track_notice(callback, remaining)
    except Exception as e:
        await release_mixer_trial(uid)
        await callback.message.answer(f"❌ Ошибка микса: {str(e)}", reply_markup=main_menu())


# --- 📤 Отправить: чистый трек для пересылки (бесплатно) ---

def share_menu() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="🎛 Сделать свой трек", url=BOT_URL)],
        [InlineKeyboardButton(text="🌐 Delta Lab", url=SITE_URL)],
    ])


@router.callback_query(F.data.startswith("mx_s_"))
async def mixer_share(callback: CallbackQuery):
    """Отправляет трек «как для пересылки»: имя без суффиксов, обложка, подпись и ссылка на бота."""
    ids = _parse_ids(callback.data, "mx_s_", 1)
    track = await get_track(ids[0], callback.from_user.id) if ids else None
    if not track:
        await callback.answer("Трек не найден", show_alert=True)
        return
    await callback.answer("Готовлю для отправки…")
    try:
        path = await ensure_track_file(track)
        if not path:
            await callback.message.answer(
                "⚠️ Файл этого трека удалён, а пересобрать его нельзя. Отправить нечего.",
                reply_markup=track_menu(track),
            )
            return
        name = clean_title(track["title"])
        filename = sanitize_filename(name, max_len=60) + ".mp3"
        thumb = await asyncio.to_thread(cover_thumbnail, COVER_PATH)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            mp3_path = os.path.join(tmp, filename)
            await asyncio.to_thread(export_share_mp3, path, mp3_path, name, COVER_PATH)
            await callback.message.answer_audio(
                audio=FSInputFile(mp3_path, filename=filename),
                title=name,
                duration=track.get("duration"),
                performer=ARTIST,
                thumbnail=FSInputFile(thumb) if thumb else None,
                caption=share_caption(name),
                parse_mode="HTML",
                reply_markup=share_menu(),
            )
    except Exception as e:
        await callback.message.answer(f"❌ Не удалось подготовить трек: {str(e)}", reply_markup=main_menu())


# --- Новая дорожка ---

@router.callback_query(F.data.startswith("mx_lay_"))
async def mixer_pick_layer(callback: CallbackQuery):
    """Пульт бита: выбор дорожки (просмотр бесплатный; добавление проверяется при запуске)."""
    ids = _parse_ids(callback.data, "mx_lay_", 1)
    track = await get_track(ids[0], callback.from_user.id) if ids else None
    if track and is_loop_based(track) and can_layer(track):
        await show_loop_desk(callback, track)
        await callback.answer()
        return
    if not track or not can_layer(track):
        await callback.answer("К этому треку нельзя добавить дорожку", show_alert=True)
        return
    await show_beat_desk(callback, track)
    await callback.answer()


@router.callback_query(F.data.startswith("mx_y_"))
async def mixer_run_layer(callback: CallbackQuery):
    raw = callback.data[len("mx_y_"):].split("_")
    if len(raw) != 2 or not raw[0].isdigit() or raw[1] not in LAYER_KINDS:
        await callback.answer("Некорректные параметры", show_alert=True)
        return
    track_id, kind = int(raw[0]), raw[1]
    uid = callback.from_user.id
    track = await get_track(track_id, uid)
    if not track or not can_layer(track):
        await callback.answer("К этому треку нельзя добавить дорожку", show_alert=True)
        return

    remaining = await _gate_paid(callback)
    if remaining is None:
        return
    if not await _claim_trial(uid, lambda: notify_mixer_locked(callback)):
        return

    if track["kind"] == "layer":
        base = dict(track["meta"]["base"])
        layers = list(track["meta"]["layers"])
    elif track["kind"] == "loop":
        base = loop_recipe(track)
        layers = []
    else:
        base = {
            "style": track["style"], "bpm": track["bpm"], "duration": track["duration"],
            "seed": track["seed"], "title": track["title"],
        }
        layers = []
    layers.append(new_layer(kind))
    title = layer_title(base["title"], [l["kind"] for l in layers])

    await show_screen(
        callback,
        f"➕ Добавляю дорожку **{LAYER_NAMES[kind]}**\n{title}\n{base['style']} @ **{base['bpm']} BPM**...",
    )
    await callback.answer()

    try:
        tag = f"layer_{base['style']}_{base['bpm']}_{base['duration']}s_{random.randrange(16**6):06x}"
        final_path = track_file_path(uid, sanitize_filename(title, max_len=60), tag)
        await _render_to_ogg(lambda wav: add_layers(base, layers, wav), title, final_path, seed=base["seed"])
        new_id = await save_track(
            uid, base["style"], base["bpm"], final_path,
            title=title, seed=base["seed"], duration=base["duration"], kind="layer", parent_id=track_id,
            meta={"base": base, "layers": layers},
        )
        await increment_daily_count(uid)
        names = ", ".join(LAYER_NAMES[l["kind"]] for l in layers)
        await callback.message.answer_audio(
            audio=FSInputFile(final_path),
            title=title,
            duration=base["duration"],
            performer=ARTIST,
            caption=beat_caption(
                title, base["style"], base["bpm"], duration=base["duration"], note=f"➕ Дорожки: {names}"
            ),
            parse_mode="Markdown",
            reply_markup=result_menu_for(new_id, can_add_layer=True, loop_based=base.get("kind") == "loop"),
        )
        await _last_track_notice(callback, remaining)
    except Exception as e:
        await release_mixer_trial(uid)
        await callback.message.answer(f"❌ Ошибка дорожки: {str(e)}", reply_markup=main_menu())



def _drop_session(uid: int):
    """Удаляет сессию эффекта и её временный файл (файл закрыт заранее)."""
    sess = VOICE_SESSION.pop(uid, None)
    if sess and sess.get("path"):
        try:
            os.remove(sess["path"])
        except OSError:
            pass


def _purge_sessions():
    now = time.time()
    for uid in list(VOICE_SESSION):
        sess = VOICE_SESSION[uid]
        if sess.get("expires", 0) < now or not os.path.isfile(sess.get("path") or ""):
            _drop_session(uid)


def _session_live(uid: int):
    _purge_sessions()
    sess = VOICE_SESSION.get(uid)
    if not sess:
        return None
    if sess.get("expires", 0) < time.time() or not os.path.isfile(sess.get("path") or ""):
        _drop_session(uid)
        return None
    return sess


def voice_fx_menu() -> InlineKeyboardMarkup:
    rows = [
        [
            InlineKeyboardButton(text=VOICE_FX["r"]["button"], callback_data="mx_ef_r"),
            InlineKeyboardButton(text=VOICE_FX["b"]["button"], callback_data="mx_ef_b"),
        ],
        [
            InlineKeyboardButton(text=VOICE_FX["d"]["button"], callback_data="mx_ef_d"),
            InlineKeyboardButton(text=VOICE_FX["a"]["button"], callback_data="mx_ef_a"),
        ],
        [InlineKeyboardButton(text=VOICE_FX["n"]["button"], callback_data="mx_ef_n")],
        [InlineKeyboardButton(text="❌ Отмена", callback_data="mx_vc")],
    ]
    return InlineKeyboardMarkup(inline_keyboard=rows)


# --- 🎤 Голос ---

def _pending_user(message: Message) -> bool:
    """Фильтр: пользователь нажал «🎤 Голос» и ждёт приёма записи (не просрочено)."""
    if not message.from_user:
        return False
    item = VOICE_PENDING.get(message.from_user.id)
    if not item:
        return False
    if item[1] < time.time():
        VOICE_PENDING.pop(message.from_user.id, None)
        return False
    return bool(message.voice or message.audio or message.document)


def _voice_cancel_menu() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text="❌ Отмена", callback_data="mx_vc")]])


@router.callback_query(F.data.startswith("mx_v_"))
async def mixer_voice_start(callback: CallbackQuery):
    ids = _parse_ids(callback.data, "mx_v_", 1)
    uid = callback.from_user.id
    track = await get_track(ids[0], uid) if ids else None
    if not track or not can_voice(track):
        await callback.answer("На этот трек нельзя записать голос", show_alert=True)
        return
    # доступ и дневной лимит проверяем заранее, чтобы пользователь не записывал зря;
    # бесплатная попытка списывается только после успешного сведения
    if await _gate_paid(callback) is None:
        return
    VOICE_PENDING[uid] = (track["id"], time.time() + VOICE_TTL)
    if track["kind"] == "loop":
        n = int((track.get("meta") or {}).get("repeats") or 1)
        length_note = (
            f"Луп ×{n} ({track['duration']} с) сохранит свою длину; "
            "если запись длиннее, добавятся целые круги лупа."
        )
    else:
        length_note = "Если запись длиннее бита, бит продлится на длину записи + 1 такт."
    await callback.message.answer(
        f"🎤 **Голос поверх бита**\n{track['title']} · {track['style']} · {track['bpm']} BPM\n\n"
        f"Запиши в этом чате голосовое сообщение (или пришли аудиофайл) до {MAX_VOICE_SEC} сек.\n"
        "Голос начнётся с первого такта, бит чуть притихнет под ним. "
        f"{length_note}\n"
        "Считается как обычная генерация. Ждать буду 10 минут.",
        reply_markup=_voice_cancel_menu(),
        parse_mode="Markdown",
    )
    await callback.answer()


@router.callback_query(F.data == "mx_vc")
async def mixer_voice_cancel(callback: CallbackQuery):
    uid = callback.from_user.id
    VOICE_PENDING.pop(uid, None)
    _drop_session(uid)
    await show_history(callback, 0, header="❌ Запись голоса отменена.")
    await callback.answer()


@router.message(_pending_user)
async def mixer_voice_receive(message: Message):
    uid = message.from_user.id
    track_id = VOICE_PENDING[uid][0]
    track = await get_track(track_id, uid)
    if not track or not can_voice(track):
        VOICE_PENDING.pop(uid, None)
        await message.answer("Трек не найден — возможно, он удалён.", reply_markup=main_menu())
        return

    item = message.voice or message.audio or message.document
    name = getattr(item, "file_name", None) or ""
    ext = os.path.splitext(name)[1].lower()
    mime = getattr(item, "mime_type", None) or ""
    if message.document and not (mime.startswith("audio/") or ext in AUDIO_EXTS):
        await message.answer("Нужна аудиозапись: голосовое сообщение или файл mp3/wav/ogg/m4a.",
                             reply_markup=_voice_cancel_menu())
        return
    if (getattr(item, "file_size", None) or 0) > VOICE_MAX_FILE:
        await message.answer("Файл слишком большой (максимум 20 МБ). Пришли покороче.",
                             reply_markup=_voice_cancel_menu())
        return
    if (getattr(item, "duration", None) or 0) > MAX_VOICE_SEC:
        await message.answer(f"Запись длиннее {MAX_VOICE_SEC} сек. Пришли покороче.",
                             reply_markup=_voice_cancel_menu())
        return

    # доступ и лимит ещё раз (попытка могла уйти, пока шла запись). Попытку не занимаем:
    # списывается только после первого успешного сведения с выбранным эффектом.
    remaining = await _gate_paid_message(message)
    if remaining is None:
        VOICE_PENDING.pop(uid, None)
        return

    _drop_session(uid)
    os.makedirs(VOICE_PENDING_DIR, exist_ok=True)
    src = os.path.join(
        VOICE_PENDING_DIR,
        f"{uid}_voice_{int(time.time())}" + (ext if ext in AUDIO_EXTS else ".ogg"),
    )
    try:
        # Windows: качаем в память и пишем файл сами, чтобы он был закрыт до чтения ffmpeg
        buf = await message.bot.download(item)
        with open(src, "wb") as f:
            f.write(buf.getvalue())
        validate_voice(load_voice(src))
    except VoiceError as e:
        try:
            os.remove(src)
        except OSError:
            pass
        await message.answer(f"⚠️ {e}", reply_markup=_voice_cancel_menu())
        return
    except Exception as e:
        try:
            os.remove(src)
        except OSError:
            pass
        await message.answer(f"❌ Не удалось сохранить запись: {str(e)}", reply_markup=_voice_cancel_menu())
        return

    VOICE_PENDING.pop(uid, None)
    VOICE_SESSION[uid] = {
        "track_id": track["id"],
        "path": src,
        "expires": time.time() + VOICE_TTL,
        "charged": False,
        "remaining": remaining,
    }
    await message.answer(
        "🎤 **Выбери эффект для голоса**\n"
        "Потом можно нажать «🔄 Другой эффект» и пересвести ту же запись бесплатно (пока файл жив, 10 минут).",
        reply_markup=voice_fx_menu(),
        parse_mode="Markdown",
    )


@router.callback_query(F.data == "mx_ee")
async def mixer_voice_reeffect(callback: CallbackQuery):
    """Показать выбор эффекта ещё раз для той же записи (бесплатно)."""
    if not _session_live(callback.from_user.id):
        await callback.answer("Запись не найдена или истекла. Запиши голос заново.", show_alert=True)
        return
    await show_screen(
        callback,
        "🎤 **Выбери эффект для голоса**\nПересведение той же записи бесплатно.",
        voice_fx_menu(),
    )
    await callback.answer()


@router.callback_query(F.data.startswith("mx_ef_"))
async def mixer_voice_effect(callback: CallbackQuery):
    """Сводит выбранный эффект с битом. Первое сведение записи считает генерацию, повтор — нет."""
    code = callback.data[len("mx_ef_"):]
    if code not in VOICE_FX:
        await callback.answer("Неизвестный эффект", show_alert=True)
        return
    uid = callback.from_user.id
    sess = _session_live(uid)
    if not sess:
        await callback.answer("Запись не найдена или истекла. Запиши голос заново.", show_alert=True)
        return
    track = await get_track(sess["track_id"], uid)
    if not track or not can_voice(track):
        _drop_session(uid)
        await callback.answer("Трек не найден", show_alert=True)
        return

    remaining = sess.get("remaining", -1)
    first = not sess["charged"]
    if first:
        rem = await _gate_paid(callback)
        if rem is None:
            return
        if not await reserve_mixer_trial(uid):
            await notify_mixer_locked(callback)
            return
        remaining = rem

    title = voice_title(track["title"], code)
    await show_screen(callback, f"🎚 Свожу голос с битом…\n{VOICE_FX[code]['button']}")
    await callback.answer()
    try:
        base = voice_base(track)
        info = {}

        def render(wav):
            info.update(mix_voice(base, sess["path"], wav, effect=code))

        tag = f"voice_{code}_{track['style']}_{track['bpm']}_{random.randrange(16**6):06x}"
        final_path = track_file_path(uid, sanitize_filename(title, max_len=60), tag)
        await _render_to_ogg(render, title, final_path)
        meta = {
            "base_id": track["id"], "voice_ms": info["voice_ms"],
            "extended": info["extended"], "trimmed": info["trimmed"],
            "effect": code,
        }
        new_id = await save_track(
            uid, track["style"], track["bpm"], final_path,
            title=title, seed=None, duration=info["total_sec"], kind="voice",
            parent_id=track["id"], meta=meta,
        )
        if first:
            await increment_daily_count(uid)
            sess["charged"] = True
        sess["expires"] = time.time() + VOICE_TTL
        sess["remaining"] = remaining
        await callback.message.answer_audio(
            audio=FSInputFile(final_path),
            title=title,
            duration=info["total_sec"],
            performer=ARTIST,
            caption=beat_caption(
                title, track["style"], track["bpm"], duration=info["total_sec"], note=_voice_note(meta)
            ),
            parse_mode="Markdown",
            reply_markup=result_menu_for(new_id, can_add_layer=False, re_effect=True),
        )
        if first and remaining != -1 and remaining <= 1:
            await callback.message.answer(
                "Это был последний трек на сегодня.\nКупите Pass для безлимита:",
                reply_markup=buy_pass_menu(),
            )
    except VoiceError as e:
        if first:
            await release_mixer_trial(uid)
            sess["charged"] = False
        await callback.message.answer(f"⚠️ {e}", reply_markup=voice_fx_menu())
    except Exception as e:
        if first:
            await release_mixer_trial(uid)
            sess["charged"] = False
        await callback.message.answer(f"❌ Ошибка сведения голоса: {str(e)}", reply_markup=voice_fx_menu())


# --- Удаление ---

@router.callback_query(F.data.startswith("mx_del_"))
async def mixer_confirm_delete(callback: CallbackQuery):
    ids = _parse_ids(callback.data, "mx_del_", 1)
    track = await get_track(ids[0], callback.from_user.id) if ids else None
    if not track:
        await callback.answer("Трек не найден", show_alert=True)
        return
    await show_screen(
        callback,
        f"🗑 Удалить **{track['title']}** из истории?\nФайл трека тоже удалится.",
        InlineKeyboardMarkup(inline_keyboard=[[
            InlineKeyboardButton(text="✅ Да, удалить", callback_data=f"mx_dy_{track['id']}"),
            InlineKeyboardButton(text="↩️ Отмена", callback_data="mx_l_0"),
        ]]),
    )
    await callback.answer()


@router.callback_query(F.data.startswith("mx_dy_"))
async def mixer_delete(callback: CallbackQuery):
    ids = _parse_ids(callback.data, "mx_dy_", 1)
    if not ids or not await delete_track(ids[0], callback.from_user.id):
        await callback.answer("Трек не найден", show_alert=True)
        return
    await show_history(callback, 0, header="🗑 Удалено.")
    await callback.answer()
