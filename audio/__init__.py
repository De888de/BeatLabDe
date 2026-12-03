"""Настройка ffmpeg до импорта pydub.

pydub ищет ffmpeg/ffprobe в PATH (для чтения голосовых нужен именно ffprobe),
поэтому добавляем папку bin с ffmpeg в PATH. Порядок поиска:
переменная FFMPEG_DIR из .env, затем D:\\ffmpeg\\*\\bin и D:\\ffmpeg\\bin.
"""
import glob
import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


def _find_ffmpeg_bin():
    exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    candidates = []
    if os.getenv("FFMPEG_DIR"):
        d = os.getenv("FFMPEG_DIR")
        candidates += [d, os.path.join(d, "bin")]
    if os.name == "nt":
        candidates += sorted(glob.glob(r"D:\ffmpeg\*\bin"), reverse=True)
        candidates += [r"D:\ffmpeg\bin", r"C:\ffmpeg\bin"]
    for d in candidates:
        if os.path.isfile(os.path.join(d, exe)):
            return d
    return None


FFMPEG_BIN = _find_ffmpeg_bin()
if FFMPEG_BIN and FFMPEG_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = FFMPEG_BIN + os.pathsep + os.environ.get("PATH", "")
