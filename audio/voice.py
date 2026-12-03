"""🎤 Голос поверх бита: обработка голосовой записи и сведение с битом.

Цепочка голоса: моно 44.1 кГц → обрезка тишины в начале → ФВЧ ~80 Гц → мягкая компрессия →
лёгкая реверберация → нормализация. Бит под голосом приглушается на несколько дБ (сайдчейн
по огибающей голоса). Голос стартует с первого такта. Если голос длиннее бита, бит
продлевается (тот же seed и тональность) до длины голоса + 1 такт, максимум MAX_TOTAL_SEC.
Сумма пиков голоса и бита ≤ 0.92 FS (клиппинга нет), затем нормализация с запасом 1 дБ.
"""
import audioop
import math

from pydub import AudioSegment, effects
from pydub.silence import detect_leading_silence

from audio.layers import render_layer
from audio.synth import FADE_OUT_MS, SAMPLE_RATE, _fit_len, mix_stems, render_stems

MAX_VOICE_SEC = 55          # максимум длины записи
MAX_TOTAL_SEC = 60          # максимум длины результата
MIN_VOICE_MS = 500
SILENCE_DB = -50            # тише — считаем записью без звука
DUCK_DB = -5                # на сколько дБ бит проседает под голосом
VOICE_PEAK = 0.50           # доли FS для пиков (сумма 0.92 — без клиппинга)
BEAT_PEAK = 0.42
HOP_MS = 10


class VoiceError(Exception):
    """Запись нельзя использовать (текст ошибки показывается пользователю)."""


def load_voice(path: str) -> AudioSegment:
    """Декодирует любой аудиофайл (OGG/Opus голосовое, mp3, wav, m4a) через ffmpeg → моно 44.1 кГц."""
    try:
        seg = AudioSegment.from_file(path)
    except Exception as e:  # ffmpeg не смог разобрать
        print(f"[voice] не удалось прочитать {path}: {e!r}")
        raise VoiceError("Не удалось прочитать аудио. Пришли голосовое сообщение или mp3/wav/ogg.") from e
    return seg.set_channels(1).set_frame_rate(SAMPLE_RATE).set_sample_width(2)


def _reverb(voice: AudioSegment) -> AudioSegment:
    """Маленькая комната: несколько затухающих отражений (тихо, без «бассейна»)."""
    tail = 320
    out = voice + AudioSegment.silent(duration=tail, frame_rate=voice.frame_rate)
    wet = voice.low_pass_filter(4500)
    for delay, gain in ((37, -19), (61, -22), (97, -25), (149, -28), (233, -31)):
        out = out.overlay(wet + gain, position=delay)
    return out


def process_voice(voice: AudioSegment, reverb: bool = True) -> AudioSegment:
    """Подготовка голоса к сведению. Возвращает моно-сегмент с пиком ≈ VOICE_PEAK·FS."""
    if len(voice) < MIN_VOICE_MS:
        raise VoiceError("Запись слишком короткая (меньше полсекунды).")
    if voice.max_dBFS < SILENCE_DB:
        raise VoiceError("В записи не слышно звука. Запиши ещё раз поближе к микрофону.")
    if len(voice) > MAX_VOICE_SEC * 1000:
        raise VoiceError(f"Запись длиннее {MAX_VOICE_SEC} сек. Пришли покороче.")
    lead = detect_leading_silence(voice, silence_threshold=-45.0, chunk_size=10)
    if lead > 120:
        voice = voice[lead - 120:]
    voice = voice.high_pass_filter(80)
    voice = effects.normalize(voice, headroom=3.0)
    voice = effects.compress_dynamic_range(voice, threshold=-22.0, ratio=3.0, attack=5.0, release=80.0)
    if reverb:
        voice = _reverb(voice)
    return _scale_to_peak(voice, VOICE_PEAK)


def _scale_to_peak(seg: AudioSegment, frac: float) -> AudioSegment:
    peak = seg.max
    if peak <= 0:
        return seg
    return seg.apply_gain(20 * math.log10(frac * 32768 / peak))


def duck_envelope(beat: AudioSegment, voice: AudioSegment, duck_db: float = DUCK_DB) -> AudioSegment:
    """Приглушает бит там, где звучит голос (атака ~30 мс, релиз ~300 мс, шаг 10 мс)."""
    width = beat.sample_width
    beat_raw = beat.raw_data
    voice_raw = voice.raw_data
    hop_bytes = int(SAMPLE_RATE * HOP_MS / 1000) * width
    floor = voice.max * 0.04            # порог «голос есть»
    low = 10 ** (duck_db / 20)
    attack = 1 - math.exp(-HOP_MS / 30.0)
    release = 1 - math.exp(-HOP_MS / 300.0)
    gain = 1.0
    out = bytearray()
    n_chunks = int(math.ceil(len(beat_raw) / hop_bytes))
    for i in range(n_chunks):
        s = i * hop_bytes
        chunk = beat_raw[s:s + hop_bytes]
        vchunk = voice_raw[s:s + hop_bytes]
        active = len(vchunk) >= width and audioop.rms(vchunk, width) > floor * 0.35
        target = low if active else 1.0
        gain += (target - gain) * (attack if target < gain else release)
        out += audioop.mul(chunk, width, gain)
    return beat._spawn(bytes(out))


def plan_total_sec(voice_ms: int, base_sec: int, bpm: int) -> int:
    """Длина результата: длина бита или голос + 1 такт (если голос длиннее), не больше MAX_TOTAL_SEC."""
    bar_ms = 4 * 60000 / bpm
    need = int(math.ceil((voice_ms + bar_ms) / 1000))
    return int(min(MAX_TOTAL_SEC, max(int(base_sec), need)))


def _base_stems(base: dict, total_sec: int):
    """Дорожки бита нужной длины. base: {style,bpm,duration,seed[,layers]}; слои дорожек добавляются как в истории."""
    stems = render_stems(base["style"], int(base["bpm"]), int(total_sec), int(base["seed"]))
    extra = [render_layer(l["kind"], stems["meta"], int(l["seed"])) for l in base.get("layers", [])]
    return stems, extra


def mix_voice(base: dict, voice_path: str, output_path: str, reverb: bool = True):
    """Сводит бит base (dict: style,bpm,duration,seed,layers?) с записью voice_path.

    Возвращает dict {total_sec, voice_ms, extended, trimmed}.
    """
    voice = process_voice(load_voice(voice_path), reverb=reverb)
    bpm = int(base["bpm"])
    bar_ms = 4 * 60000 / bpm
    total_sec = plan_total_sec(len(voice), int(base["duration"]), bpm)
    total_ms = total_sec * 1000
    trimmed = False
    room = int(total_ms - bar_ms)
    if len(voice) > room:           # голос + такт не влезает в 60 с
        voice = voice[:room].fade_out(80)
        trimmed = True
    stems, extra = _base_stems(base, total_sec)
    beat = mix_stems(stems, extra_parts=extra, fade=False, normalize=False)
    beat = _scale_to_peak(beat, BEAT_PEAK)
    voice_full = _fit_len(voice, total_ms)
    beat = duck_envelope(beat, voice_full)
    track = beat.overlay(voice_full)
    track = track.fade_in(10).fade_out(min(FADE_OUT_MS, total_ms // 4))
    track = effects.normalize(track, headroom=1.0).set_frame_rate(SAMPLE_RATE)
    track.export(output_path, format="wav").close()  # закрыть файл (Windows)
    return {
        "total_sec": total_sec,
        "voice_ms": len(voice),
        "extended": total_sec > int(base["duration"]),
        "trimmed": trimmed,
    }
