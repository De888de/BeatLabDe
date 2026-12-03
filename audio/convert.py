import os
from pydub import AudioSegment

# ffmpeg ищется в audio/__init__.py (FFMPEG_DIR из .env или D:\\ffmpeg\\*\\bin) и добавляется в PATH.
from audio import FFMPEG_BIN
if FFMPEG_BIN:
    _ext = ".exe" if os.name == "nt" else ""
    AudioSegment.converter = os.path.join(FFMPEG_BIN, "ffmpeg" + _ext)
    AudioSegment.ffprobe = os.path.join(FFMPEG_BIN, "ffprobe" + _ext)

ARTIST = "Лаборатория Δ Delta Lab"
ALBUM = "Beat Lab De"
SITE_URL = "https://delta-lab-black.vercel.app/"
BOT_CREDIT = "© Лаборатория Δ Delta Lab | https://delta-lab-black.vercel.app/ | Beat Lab De bot (t.me/BeatLabDe_bot)"


def track_tags(title: str = None, artist: str = ARTIST, seed: int = None) -> dict:
    comment = BOT_CREDIT
    if seed is not None:
        comment = f"{BOT_CREDIT} | seed={seed}"
    tags = {
        "artist": artist or ARTIST,
        "album": ALBUM,
        "comment": comment,
        "description": comment,
        "copyright": BOT_CREDIT,
        "encoded_by": ARTIST,
    }
    if title:
        tags["title"] = title
    return tags


def wav_to_ogg(wav_path: str, ogg_path: str, title: str = None, artist: str = ARTIST, seed: int = None):
    audio = AudioSegment.from_wav(wav_path)
    audio.export(
        ogg_path,
        format="ogg",
        codec="libvorbis",
        bitrate="128k",
        tags=track_tags(title=title, artist=artist, seed=seed),
    ).close()  # закрыть файл (Windows)
    return ogg_path
