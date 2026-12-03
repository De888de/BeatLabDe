"""🎤 Голос поверх бита: обработка голосовой записи и сведение с битом.

Цепочка голоса: моно 44.1 кГц → обрезка тишины в начале → ФВЧ ~80 Гц → эффект → мягкая компрессия →
лёгкая реверберация → нормализация. Бит под голосом приглушается на несколько дБ (сайдчейн
по огибающей голоса). Голос стартует с первого такта. Если голос длиннее исходника, исходник
продлевается (тот же seed / рецепт лупа или микса) до длины голоса + 1 такт, максимум MAX_TOTAL_SEC.
Для лупа ×N длина результата — целое число кругов (точно N × длина лупа в сэмплах), пока это
не выходит за потолок. Сумма пиков голоса и бита ≤ 0.92 FS (клиппинга нет), затем нормализация с запасом 1 дБ.
"""
import audioop
import math
import os
import tempfile

from pydub import AudioSegment, effects
from pydub.silence import detect_leading_silence

from audio.layers import render_layer
from audio.mixer import mix_beats
from audio.synth import (
    FADE_OUT_MS, SAMPLE_RATE, _fit_len, _trim_to_samples,
    generate_loop, loop_bars_for_bpm, loop_length_samples, mix_stems,
    plan_key, render_stems, repeat_loop,
)
from audio.voice_fx import apply_voice_effect

MAX_VOICE_SEC = 55          # максимум длины записи
MAX_TOTAL_SEC = 120         # максимум длины результата (как у лупа)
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


def validate_voice(voice: AudioSegment) -> AudioSegment:
    """Проверяет длину и тишину, обрезает тишину в начале. Без эффекта и без нормализации."""
    if len(voice) < MIN_VOICE_MS:
        raise VoiceError("Запись слишком короткая (меньше полсекунды).")
    if voice.max_dBFS < SILENCE_DB:
        raise VoiceError("В записи не слышно звука. Запиши ещё раз поближе к микрофону.")
    if len(voice) > MAX_VOICE_SEC * 1000:
        raise VoiceError(f"Запись длиннее {MAX_VOICE_SEC} сек. Пришли покороче.")
    lead = detect_leading_silence(voice, silence_threshold=-45.0, chunk_size=10)
    if lead > 120:
        voice = voice[lead - 120:]
    return voice


def process_voice(voice: AudioSegment, reverb: bool = True, effect: str = "n", key=None) -> AudioSegment:
    """Подготовка голоса к сведению. effect: n/r/b/d/a. Пик ≈ VOICE_PEAK·FS."""
    voice = validate_voice(voice)
    voice = voice.high_pass_filter(80)
    if effect and effect != "n":
        voice = apply_voice_effect(voice, effect, key=key)
        # после сдвига/растяжения длина могла вырасти — режем по потолку записи+запас
        if len(voice) > (MAX_VOICE_SEC + 15) * 1000:
            voice = voice[: (MAX_VOICE_SEC + 15) * 1000].fade_out(80)
    voice = effects.normalize(voice, headroom=3.0)
    voice = effects.compress_dynamic_range(voice, threshold=-22.0, ratio=3.0, attack=5.0, release=80.0)
    if effect == "d":
        pass  # у Тёмного властелина уже своя тёмная реверберация
    elif reverb:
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


def source_length_ms(recipe: dict) -> float:
    """Точная длина исходного трека в миллисекундах (для лупа — по сэмплам)."""
    kind = recipe.get("kind") or "beat"
    bpm = int(recipe["bpm"])
    if kind == "loop":
        bars = int(recipe.get("bars") or loop_bars_for_bpm(bpm))
        repeats = int(recipe.get("repeats") or 1)
        return loop_length_samples(bpm, bars) * repeats * 1000.0 / SAMPLE_RATE
    return float(recipe["duration"]) * 1000.0


def plan_total_ms(voice_ms: int, source_ms: float, bpm: int,
                  cap_ms: int = None, unit_ms: float = None):
    """Целевая длина микса: исходник, или голос + 1 такт, не больше cap.

    Для лупа unit_ms — длина одного круга: цель округляется вверх до целых повторов,
    если это не выходит за cap. Возвращает (target_ms, loop_repeats или None).
    """
    if cap_ms is None:
        cap_ms = MAX_TOTAL_SEC * 1000
    bar_ms = 4 * 60000.0 / bpm
    if voice_ms > source_ms + 1:
        target = float(voice_ms) + bar_ms
    else:
        target = float(source_ms)
    target = min(target, cap_ms)
    if unit_ms and unit_ms > 0:
        n = max(1, int(math.ceil(target / unit_ms - 1e-9)))
        exact = n * unit_ms
        if exact <= cap_ms + 1e-6:
            return exact, n
        n = max(1, int(math.floor(cap_ms / unit_ms + 1e-9)))
        return min(n * unit_ms, float(cap_ms)), n
    return target, None


def plan_total_sec(voice_ms: int, base_sec: int, bpm: int) -> int:
    """Длина готового трека в целых секундах (совместимость)."""
    ms, _ = plan_total_ms(voice_ms, int(base_sec) * 1000, bpm)
    return int(round(ms / 1000.0))


def _key_from_recipe(recipe: dict):
    """Тональность бита (или бита A в миксе) для автотюна; иначе None."""
    kind = recipe.get("kind") or "beat"
    if kind == "mix":
        a = recipe.get("a") or {}
        style, seed = a.get("style") or recipe.get("style"), a.get("seed")
    else:
        style, seed = recipe.get("style"), recipe.get("seed")
    if not style or seed is None:
        return None
    try:
        root, scale, _name = plan_key(style, int(seed))
        return (root, scale)
    except (ValueError, KeyError, TypeError):
        return None


def render_backing(recipe: dict, total_ms: float) -> AudioSegment:
    """Собрать исходный трек нужной длины из рецепта (бит / слой / луп / микс)."""
    kind = recipe.get("kind") or "beat"
    bpm = int(recipe["bpm"])
    total_ms_i = int(round(total_ms))
    if kind == "loop":
        bars = int(recipe.get("bars") or loop_bars_for_bpm(bpm))
        unit = loop_length_samples(bpm, bars)
        n = max(1, int(math.ceil(total_ms * SAMPLE_RATE / 1000.0 / unit - 1e-12)))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = os.path.join(tmp, "unit.wav")
            generate_loop(recipe["style"], bpm, path, int(recipe["seed"]), bars, layers=recipe.get("layers") or None)
            unit_seg = AudioSegment.from_wav(path)
        out = repeat_loop(unit_seg, n, fade_out_ms=0)
        if abs(len(out) - total_ms) <= 1:
            return out
        return _fit_len(out, total_ms_i)
    if kind == "mix":
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = os.path.join(tmp, "mix.wav")
            mix_beats(recipe["a"], recipe["b"], recipe["mode"], path, duration_ms=total_ms_i)
            return _fit_len(AudioSegment.from_wav(path), total_ms_i)
    stems = render_stems(
        recipe["style"], bpm, max(1, int(math.ceil(total_ms / 1000))),
        int(recipe["seed"]), duration_ms=total_ms_i,
    )
    extra = [render_layer(l["kind"], stems["meta"], int(l["seed"])) for l in recipe.get("layers") or []]
    return mix_stems(stems, extra_parts=extra, fade=False, normalize=False)


def mix_voice(base: dict, voice_path: str, output_path: str, reverb: bool = True, effect: str = "n"):
    """Сводит бит/слой/луп/микс base с записью voice_path.

    effect: n (без), r (робот), b (бейбивойс), d (Тёмный властелин), a (Автотюн).
    Возвращает dict {total_sec, total_ms, voice_ms, extended, trimmed, effect}.
    """
    key = _key_from_recipe(base)
    voice = process_voice(load_voice(voice_path), reverb=reverb, effect=effect, key=key)
    bpm = int(base["bpm"])
    bar_ms = 4 * 60000 / bpm
    source_ms = source_length_ms(base)
    unit_ms = None
    is_loop = (base.get("kind") or "beat") == "loop"
    if is_loop:
        bars = int(base.get("bars") or loop_bars_for_bpm(bpm))
        unit_ms = loop_length_samples(bpm, bars) * 1000.0 / SAMPLE_RATE
    total_ms, _repeats = plan_total_ms(len(voice), source_ms, bpm, unit_ms=unit_ms)
    trimmed = False
    room = int(total_ms - bar_ms)
    if len(voice) > room and room > MIN_VOICE_MS:
        voice = voice[:room].fade_out(80)
        trimmed = True
    beat = render_backing(base, total_ms)
    if is_loop:
        expect_frames = int(round(total_ms * SAMPLE_RATE / 1000.0))
        beat = _trim_to_samples(beat, expect_frames)
    total_ms_i = len(beat)
    beat = _scale_to_peak(beat, BEAT_PEAK)
    voice_full = _fit_len(voice, total_ms_i)
    beat = duck_envelope(beat, voice_full)
    track = beat.overlay(voice_full)
    track = track.fade_in(10).fade_out(min(FADE_OUT_MS, max(20, total_ms_i // 4)))
    if is_loop:
        track = _trim_to_samples(track, expect_frames)
    track = effects.normalize(track, headroom=1.0).set_frame_rate(SAMPLE_RATE)
    if is_loop:
        track = _trim_to_samples(track, expect_frames)
    track.export(output_path, format="wav").close()  # закрыть файл (Windows)
    result_ms = len(track)
    return {
        "total_sec": max(1, int(round(result_ms / 1000.0))),
        "total_ms": result_ms,
        "voice_ms": len(voice),
        "extended": result_ms > source_ms + 20,
        "trimmed": trimmed,
        "effect": effect or "n",
    }
