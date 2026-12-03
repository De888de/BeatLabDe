"""Общие куски интерфейса: главное меню, подпись с авторством, экран «показать/изменить», лимит."""
import os

from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup

from audio.convert import SITE_URL


def main_menu():
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="🎛 Создать бит", callback_data="choose_style")],
        [InlineKeyboardButton(text="🎚 Пульт", callback_data="mx_l_0")],
        [InlineKeyboardButton(text="⭐ Купить Pass (250 ⭐)", callback_data="buy_pass")]
    ])


def buy_pass_menu():
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="⭐ Купить Pass (250 ⭐)", callback_data="buy_pass")]
    ])


MIXER_LOCKED_TEXT = (
    "🔒 Пульт доступен по подписке Beat Lab De Pass\n\n"
    "Микс, новая дорожка и голос — в Pass. История и луп остаются бесплатными."
)

MIXER_STATUS = {
    "admin": "♾ Админ",
    "pass": "⭐ Pass активен",
    "trial": "🎁 Бесплатная попытка: 1",
    "locked": "🔒 Нужен Pass",
}


def _bars_ru(n: int) -> str:
    if 11 <= n % 100 <= 14:
        word = "тактов"
    else:
        last = n % 10
        word = "такт" if last == 1 else ("такта" if 2 <= last <= 4 else "тактов")
    return f"{n} {word}"


def authorship_lines() -> str:
    return (
        f"🧪 [Лаборатория Δ Delta Lab]({SITE_URL})\n"
        "🤖 Создано в @BeatLabDe\\_bot"
    )


def format_seconds(sec: float) -> str:
    if abs(sec - round(sec)) < 0.05:
        return f"{int(round(sec))} сек"
    return f"{sec:.1f} сек".replace(".", ",")


def beat_caption(title: str, style: str, bpm: int, duration: int = None, bars: int = None,
                 note: str = None, repeats: int = None) -> str:
    if bars is not None and repeats:
        total = bars * repeats * 240 / bpm
        info = f"{style} | {bpm} BPM | {_bars_ru(bars)} × {repeats} | {format_seconds(total)}"
    elif bars is not None:
        info = f"{style} | {bpm} BPM | {_bars_ru(bars)}"
    elif duration is not None:
        info = f"{style} | {bpm} BPM | {format_seconds(duration)}"
    else:
        info = f"{style} | {bpm} BPM"
    text = f"🎵 **{title}**\n{info}\n"
    if note:
        text += f"{note}\n"
    return text + authorship_lines()


async def show_screen(callback: CallbackQuery, text: str, markup=None, parse_mode: str = "Markdown"):
    """Редактирует текстовое сообщение с кнопкой; если кнопка была под аудио — присылает новое."""
    if callback.message.text:
        await callback.message.edit_text(text, reply_markup=markup, parse_mode=parse_mode)
    else:
        await callback.message.answer(text, reply_markup=markup, parse_mode=parse_mode)


async def notify_limit_reached(callback: CallbackQuery):
    await show_screen(
        callback,
        "⛔ Дневной лимит исчерпан (3 трека).\n"
        "Купите **Beat Lab De Pass** за 250 ⭐:",
        buy_pass_menu(),
    )
    await callback.answer()


async def notify_mixer_locked(callback: CallbackQuery):
    await show_screen(callback, MIXER_LOCKED_TEXT, buy_pass_menu())
    await callback.answer()


def track_file_path(tg_id: int, safe_title: str, tag: str) -> str:
    os.makedirs("tracks", exist_ok=True)
    return f"tracks/{tg_id}_{safe_title}_{tag}.ogg"
