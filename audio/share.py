"""📤 Отправить: чистое имя, MP3 с ID3-обложкой и подписью для пересылки в Telegram.

Telegram Desktop не показывает title/performer/thumbnail у OGG, поэтому шарится MP3
(ID3v2.3: title, artist, встроенная обложка APIC) + sendAudio(title, performer, thumbnail).
Без новых зависимостей: ffmpeg уже нужен проекту. Файлы закрываются сразу после записи (Windows).
"""
import html
import os
import re
import shutil
import subprocess
import tempfile

from audio.convert import ALBUM, ARTIST, SITE_URL

THUMB_MAX_PX = 320
THUMB_MAX_BYTES = 200 * 1024
SHARE_CAPTION = "Сделано в @BeatLabDe_bot — приходи, попробуй сделать свой трек!"

_LOOP_RE = re.compile(r"\s*\(Loop\s*×\s*\d+\)", re.IGNORECASE)


def clean_title(title: str) -> str:
    """Поэтическое имя без суффиксов итераций: (Loop ×4), + Бас, + Голос (Автотюн), «A × B» → A."""
    t = (title or "").strip()
    t = t.split(" × ")[0]
    t = _LOOP_RE.sub("", t)
    t = t.split(" + ")[0]
    t = _LOOP_RE.sub("", t).strip()
    return t or (title or "Beat Lab De").strip()


def _md_escape(s: str) -> str:
    """Экранирует спецсимволы Telegram Markdown (legacy), чтобы имя не ломало разметку."""
    return (
        s.replace("\\", "\\\\")
         .replace("*", "\\*")
         .replace("_", "\\_")
         .replace("`", "\\`")
         .replace("[", "\\[")
    )


def share_caption(title: str) -> str:
    """Подпись шаринга (parse_mode=HTML): 🎵 имя, авторство-ссылка, приглашение."""
    name = clean_title(title)
    return (
        f"🎵 <b>{html.escape(name)}</b>\n"
        f"\n"
        f'<a href="{html.escape(SITE_URL, quote=True)}">{html.escape(ARTIST)}</a>\n'
        f"{html.escape(SHARE_CAPTION)}"
    )


def _ffmpeg() -> str:
    return shutil.which("ffmpeg") or "ffmpeg"


def cover_thumbnail(cover_path: str):
    """Путь к JPEG-миниатюре ≤320 px и <200 КБ (кеш во временной папке) или None, если обложки нет."""
    if not cover_path or not os.path.isfile(cover_path):
        return None
    st = os.stat(cover_path)
    out = os.path.join(tempfile.gettempdir(), f"beatlabde_thumb_{st.st_size}_{int(st.st_mtime)}.jpg")
    if os.path.isfile(out) and os.path.getsize(out) < THUMB_MAX_BYTES:
        return out
    vf = (f"scale='min({THUMB_MAX_PX},iw)':'min({THUMB_MAX_PX},ih)':"
          "force_original_aspect_ratio=decrease:flags=lanczos")
    for q in (3, 5, 8, 12, 18):
        try:
            subprocess.run(
                [_ffmpeg(), "-y", "-loglevel", "error", "-i", cover_path, "-vf", vf,
                 "-frames:v", "1", "-q:v", str(q), out],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
        except (subprocess.CalledProcessError, OSError):
            break
        if os.path.isfile(out) and os.path.getsize(out) < THUMB_MAX_BYTES:
            return out
    if st.st_size < THUMB_MAX_BYTES and cover_path.lower().endswith((".jpg", ".jpeg")):
        return cover_path
    return None


def export_share_mp3(src: str, dst: str, title: str, cover_path: str = None, artist: str = ARTIST) -> str:
    """Пишет MP3: ID3v2.3 title/artist и встроенная обложка APIC. ffmpeg закрывает файлы сам."""
    thumb = cover_thumbnail(cover_path) if cover_path else None
    cmd = [_ffmpeg(), "-y", "-loglevel", "error", "-i", src]
    maps = ["-map", "0:a"]
    if thumb:
        cmd += ["-i", thumb]
        maps += ["-map", "1:v"]
    cmd += maps + [
        "-c:a", "libmp3lame", "-b:a", "192k",
        "-id3v2_version", "3",
        "-metadata", f"title={title}",
        "-metadata", f"artist={artist}",
        "-metadata", f"album={ALBUM}",
    ]
    if thumb:
        cmd += [
            "-c:v", "mjpeg",
            "-metadata:s:v", "title=Album cover",
            "-metadata:s:v", "comment=Cover (front)",
            "-disposition:v:0", "attached_pic",
        ]
    cmd.append(dst)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return dst
