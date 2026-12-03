import asyncio
import os
import tempfile
import shutil
import random
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import (
    Message, FSInputFile, CallbackQuery,
    InlineKeyboardMarkup, InlineKeyboardButton
)

from config import BOT_TOKEN, VALID_STYLES, BPM_MIN, BPM_MAX
from db import (
    init_db, get_or_create_user, check_daily_limit,
    increment_daily_count, save_track, find_track_by_seed
)
from audio.synth import generate_beat, generate_loop, VALID_LENGTHS
from audio.convert import wav_to_ogg, ARTIST
from audio.titles import generate_title, sanitize_filename
from handlers.payment import setup_payments
from handlers.common import (
    main_menu, beat_caption, notify_limit_reached,
)
from handlers.mixer import router as mixer_router

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()
neonpay = setup_payments(bot, dp)
dp.include_router(mixer_router)

# --- Клавиатуры ---

def style_menu():
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="Techno", callback_data="style_techno")],
        [InlineKeyboardButton(text="Hip-Hop", callback_data="style_hip-hop")],
        [InlineKeyboardButton(text="House", callback_data="style_house")],
        [InlineKeyboardButton(text="⬅️ Назад", callback_data="main_menu")]
    ])

def bpm_menu(style: str):
    # Разные BPM для разных стилей
    bpm_options = {
        "techno": [120, 128, 135, 140],
        "hip-hop": [80, 90, 95, 100],
        "house": [118, 122, 124, 128]
    }
    bpm_list = bpm_options.get(style, [120, 128])
    buttons = []
    for bpm in bpm_list:
        buttons.append([InlineKeyboardButton(
            text=f"{bpm} BPM",
            callback_data=f"bpm_{style}_{bpm}"
        )])
    buttons.append([InlineKeyboardButton(text="⬅️ Назад", callback_data="choose_style")])
    return InlineKeyboardMarkup(inline_keyboard=buttons)

def length_menu(style: str, bpm: int):
    buttons = [
        [InlineKeyboardButton(
            text=f"{sec} сек",
            callback_data=f"len_{style}_{bpm}_{sec}"
        )]
        for sec in VALID_LENGTHS
    ]
    buttons.append([InlineKeyboardButton(text="⬅️ Назад", callback_data=f"style_{style}")])
    return InlineKeyboardMarkup(inline_keyboard=buttons)

def result_menu(style: str, bpm: int, duration: int, seed: int, track_id: int = None):
    # callback_data до 64 байт: loop_hip-hop_200_30_2147483647 = 30 байт
    rows = [
        [
            InlineKeyboardButton(text="🔁 Луп", callback_data=f"loop_{style}_{bpm}_{duration}_{seed}"),
            InlineKeyboardButton(text="🎲 Ещё вариант", callback_data=f"more_{style}_{bpm}_{duration}"),
        ],
    ]
    if track_id:
        rows.append([InlineKeyboardButton(text="🎤 Голос", callback_data=f"mx_v_{track_id}")])
    rows.append([
        InlineKeyboardButton(text="🎚 Пульт", callback_data="mx_l_0"),
        InlineKeyboardButton(text="🎛 Меню", callback_data="main_menu"),
    ])
    return InlineKeyboardMarkup(inline_keyboard=rows)

# --- Команды ---

@dp.message(Command("start"))
async def cmd_start(message: Message):
    await get_or_create_user(message.from_user.id, message.from_user.username)
    await message.answer(
        "🎛 **Beat Lab De**\n\n"
        "Генератор битов. Доступные стили:\n"
        "• Techno / Hip-Hop / House\n\n"
        "📊 Free: 3 трека в сутки. Пульт (микс, дорожка, голос) — одна бесплатная попытка.\n"
        "⭐ **Beat Lab De Pass** — 250 звёзд / 30 дней\n"
        "   Безлимит + Пульт (микс, дорожка, голос) + эксклюзивные инструменты",
        reply_markup=main_menu(),
        parse_mode="Markdown"
    )

@dp.message(Command("buypass"))
async def cmd_buypass(message: Message):
    await neonpay.send_payment(message.chat.id, "beat_lab_pass")

# --- Обработчики кнопок ---

@dp.callback_query(F.data == "main_menu")
async def back_to_main(callback: CallbackQuery):
    text = "🎛 **Beat Lab De**\nВыбери действие:"
    # С аудиосообщения edit_text недоступен
    if callback.message.audio or callback.message.voice or not callback.message.text:
        await callback.message.answer(text, reply_markup=main_menu(), parse_mode="Markdown")
    else:
        await callback.message.edit_text(text, reply_markup=main_menu(), parse_mode="Markdown")
    await callback.answer()

@dp.callback_query(F.data == "choose_style")
async def choose_style(callback: CallbackQuery):
    await callback.message.edit_text(
        "🎵 Выбери стиль:",
        reply_markup=style_menu()
    )
    await callback.answer()

@dp.callback_query(F.data == "buy_pass")
async def buy_pass_callback(callback: CallbackQuery):
    await neonpay.send_payment(callback.message.chat.id, "beat_lab_pass")
    await callback.answer()

@dp.callback_query(F.data.startswith("style_"))
async def choose_bpm(callback: CallbackQuery):
    style = callback.data.replace("style_", "")
    await callback.message.edit_text(
        f"🎵 Стиль: **{style.upper()}**\nВыбери BPM:",
        reply_markup=bpm_menu(style),
        parse_mode="Markdown"
    )
    await callback.answer()

@dp.callback_query(F.data.startswith("bpm_"))
async def choose_length(callback: CallbackQuery):
    parts = callback.data.split("_")
    style = parts[1]
    bpm = int(parts[2])
    await callback.message.edit_text(
        f"🎵 Стиль: **{style.upper()}** | **{bpm} BPM**\nВыбери длину трека:",
        reply_markup=length_menu(style, bpm),
        parse_mode="Markdown"
    )
    await callback.answer()

async def deliver_beat(callback: CallbackQuery, style: str, bpm: int, duration: int):
    """Новая генерация: списывает дневной лимит (админы и Pass — безлимит)."""
    tg_id = callback.from_user.id
    await get_or_create_user(tg_id, callback.from_user.username)

    can_gen, remaining = await check_daily_limit(tg_id)
    if not can_gen:
        await notify_limit_reached(callback)
        return

    seed = random.randrange(2**31)
    title = generate_title(style, random.Random(seed))
    safe_title = sanitize_filename(title)
    if callback.message.text:
        await callback.message.edit_text(
            f"🎛 Генерирую **{title}**\n{style} @ **{bpm} BPM** ({duration} сек)...",
            parse_mode="Markdown"
        )
        await callback.answer()
    else:
        await callback.answer("🎲 Генерирую новый вариант...")

    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            wav_path = os.path.join(tmpdir, "track.wav")
            ogg_path = os.path.join(tmpdir, "track.ogg")

            await asyncio.to_thread(generate_beat, style, bpm, wav_path, duration, seed)
            await asyncio.to_thread(wav_to_ogg, wav_path, ogg_path, title, seed=seed)

            os.makedirs("tracks", exist_ok=True)
            final_path = f"tracks/{tg_id}_{safe_title}_{style}_{bpm}_{duration}s_{seed}.ogg"
            shutil.copy(ogg_path, final_path)

            track_id = await save_track(
                tg_id, style, bpm, final_path,
                title=title, seed=seed, duration=duration, kind="beat",
            )
            await increment_daily_count(tg_id)

            audio = FSInputFile(final_path)
            await callback.message.answer_audio(
                audio=audio,
                title=title,
                duration=duration,
                performer=ARTIST,
                caption=beat_caption(title, style, bpm, duration=duration),
                parse_mode="Markdown",
                reply_markup=result_menu(style, bpm, duration, seed, track_id),
            )

            if remaining != -1 and remaining <= 1:
                await callback.message.answer(
                    "Это был последний трек на сегодня.\nКупите Pass для безлимита:",
                    reply_markup=InlineKeyboardMarkup(inline_keyboard=[
                        [InlineKeyboardButton(text="⭐ Купить Pass (250 ⭐)", callback_data="buy_pass")]
                    ])
                )

    except Exception as e:
        await callback.message.answer(f"❌ Ошибка генерации: {str(e)}", reply_markup=main_menu())


@dp.callback_query(F.data.startswith("len_"))
async def generate_from_button(callback: CallbackQuery):
    parts = callback.data.split("_")
    style = parts[1]
    bpm = int(parts[2])
    duration = int(parts[3])

    if style not in VALID_STYLES or not (BPM_MIN <= bpm <= BPM_MAX) or duration not in VALID_LENGTHS:
        await callback.answer("Некорректные параметры", show_alert=True)
        return

    await deliver_beat(callback, style, bpm, duration)


@dp.callback_query(F.data.startswith("more_"))
async def more_variant(callback: CallbackQuery):
    parts = callback.data.split("_")
    style = parts[1]
    bpm = int(parts[2])
    duration = int(parts[3])

    if style not in VALID_STYLES or not (BPM_MIN <= bpm <= BPM_MAX) or duration not in VALID_LENGTHS:
        await callback.answer("Некорректные параметры", show_alert=True)
        return

    # Новый вариант с тем же стилем/BPM/длиной — считается обычной генерацией
    await deliver_beat(callback, style, bpm, duration)


@dp.callback_query(F.data.startswith("loop_"))
async def send_loop(callback: CallbackQuery):
    """Луп уже готового бита (тот же seed). Дневной лимит не расходуется."""
    parts = callback.data.split("_")
    style = parts[1]
    bpm = int(parts[2])
    duration = int(parts[3])
    seed = int(parts[4])

    if style not in VALID_STYLES or not (BPM_MIN <= bpm <= BPM_MAX) or duration not in VALID_LENGTHS:
        await callback.answer("Некорректные параметры", show_alert=True)
        return

    tg_id = callback.from_user.id
    title = generate_title(style, random.Random(seed))
    loop_title = f"{title} (Loop)"
    safe_title = sanitize_filename(title)
    await callback.answer("🔁 Собираю луп...")

    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            wav_path = os.path.join(tmpdir, "loop.wav")
            ogg_path = os.path.join(tmpdir, "loop.ogg")

            _path, bars = await asyncio.to_thread(generate_loop, style, bpm, wav_path, seed)
            await asyncio.to_thread(wav_to_ogg, wav_path, ogg_path, loop_title, seed=seed)

            os.makedirs("tracks", exist_ok=True)
            final_path = f"tracks/{tg_id}_{safe_title}_loop_{style}_{bpm}_{bars}bars_{seed}.ogg"
            shutil.copy(ogg_path, final_path)
            # Луп бесплатный: increment_daily_count не вызываем. В историю пульта кладём один раз на seed.
            loop_sec = int(round(bars * 240 / bpm))
            if not await find_track_by_seed(tg_id, "loop", seed):
                await save_track(
                    tg_id, style, bpm, final_path,
                    title=loop_title, seed=seed, duration=loop_sec, kind="loop", meta={"bars": bars},
                )

            audio = FSInputFile(final_path)
            await callback.message.answer_audio(
                audio=audio,
                title=loop_title,
                duration=loop_sec,
                performer=ARTIST,
                caption=beat_caption(loop_title, style, bpm, bars=bars),
                parse_mode="Markdown",
                reply_markup=result_menu(style, bpm, duration, seed),
            )
    except Exception as e:
        await callback.message.answer(f"❌ Ошибка лупа: {str(e)}", reply_markup=main_menu())

async def main():
    await init_db()
    print("Beat Lab De запущен")
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())
