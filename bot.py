import asyncio
import os
import tempfile
import shutil
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import (
    Message, FSInputFile, CallbackQuery,
    InlineKeyboardMarkup, InlineKeyboardButton
)

from config import BOT_TOKEN, VALID_STYLES, BPM_MIN, BPM_MAX
from db import (
    init_db, get_or_create_user, check_daily_limit,
    increment_daily_count, save_track
)
from audio.synth import generate_beat
from audio.convert import wav_to_ogg
from handlers.payment import setup_payments

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()
neonpay = setup_payments(bot, dp)

# --- Клавиатуры ---

def main_menu():
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="🎛 Создать бит", callback_data="choose_style")],
        [InlineKeyboardButton(text="⭐ Купить Pass (250 ⭐)", callback_data="buy_pass")]
    ])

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

# --- Команды ---

@dp.message(Command("start"))
async def cmd_start(message: Message):
    await get_or_create_user(message.from_user.id, message.from_user.username)
    await message.answer(
        "🎛 **Beat Lab De**\n\n"
        "Генератор битов. Доступные стили:\n"
        "• Techno / Hip-Hop / House\n\n"
        "📊 Free: 3 трека в сутки\n"
        "⭐ **Beat Lab De Pass** — 250 звёзд / 30 дней\n"
        "   Безлимит + эксклюзивные инструменты",
        reply_markup=main_menu(),
        parse_mode="Markdown"
    )

@dp.message(Command("buypass"))
async def cmd_buypass(message: Message):
    await neonpay.send_payment(message.chat.id, "beat_lab_pass")

# --- Обработчики кнопок ---

@dp.callback_query(F.data == "main_menu")
async def back_to_main(callback: CallbackQuery):
    await callback.message.edit_text(
        "🎛 **Beat Lab De**\nВыбери действие:",
        reply_markup=main_menu(),
        parse_mode="Markdown"
    )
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
async def generate_from_button(callback: CallbackQuery):
    parts = callback.data.split("_")
    style = parts[1]
    bpm = int(parts[2])
    
    tg_id = callback.from_user.id
    await get_or_create_user(tg_id, callback.from_user.username)

    can_gen, remaining = await check_daily_limit(tg_id)
    if not can_gen:
        await callback.message.edit_text(
            "⛔ Дневной лимит исчерпан (3 трека).\n"
            "Купите **Beat Lab De Pass** за 250 ⭐:",
            reply_markup=InlineKeyboardMarkup(inline_keyboard=[
                [InlineKeyboardButton(text="⭐ Купить Pass (250 ⭐)", callback_data="buy_pass")]
            ]),
            parse_mode="Markdown"
        )
        await callback.answer()
        return

    await callback.message.edit_text(f"🎛 Генерирую **{style}** @ **{bpm} BPM**...", parse_mode="Markdown")
    await callback.answer()

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = os.path.join(tmpdir, "track.wav")
            ogg_path = os.path.join(tmpdir, "track.ogg")

            generate_beat(style, bpm, wav_path)
            wav_to_ogg(wav_path, ogg_path)

            os.makedirs("tracks", exist_ok=True)
            final_path = f"tracks/{tg_id}_{style}_{bpm}.ogg"
            shutil.copy(ogg_path, final_path)

            await save_track(tg_id, style, bpm, final_path)
            await increment_daily_count(tg_id)

            audio = FSInputFile(final_path)
            await callback.message.answer_audio(
                audio=audio,
                title=f"{style.upper()} {bpm} BPM",
                performer="Beat Lab De",
                caption=f"🎵 {style} | {bpm} BPM"
            )

            if remaining == -1:
                await callback.message.answer("⭐ Pass активен: безлимит", reply_markup=main_menu())
            elif remaining > 1:
                await callback.message.answer(f"Осталось генераций сегодня: {remaining - 1}", reply_markup=main_menu())
            else:
                await callback.message.answer(
                    "Это был последний трек на сегодня.\nКупите Pass для безлимита:",
                    reply_markup=InlineKeyboardMarkup(inline_keyboard=[
                        [InlineKeyboardButton(text="⭐ Купить Pass (250 ⭐)", callback_data="buy_pass")]
                    ])
                )

    except Exception as e:
        await callback.message.answer(f"❌ Ошибка генерации: {str(e)}", reply_markup=main_menu())

async def main():
    await init_db()
    print("Beat Lab De запущен")
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())
