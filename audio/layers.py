"""Дополнительные дорожки («Новая дорожка»): бас, пэд/аккорды, арп, перкуссия, атмосфера.

Слой строится в той же тональности, BPM и структуре, что и исходный бит (параметры берутся из
render_stems(...)["meta"]), а его случайные детали задаются отдельным layer_seed — поэтому слой
воспроизводится без хранения WAV.
"""
import array
import math
import random
from functools import lru_cache

from pydub import AudioSegment

from audio.ambient import render_ambient
from audio.synth import (
    BASS_F0, BASS_RHYTHMS, SAMPLE_RATE, SWING_RANGE, TAIL_MS,
    _bass_degrees, _fit_len, _kit_sample, _load_sample, _pitch_shift,
)

LAYER_KINDS = ("bass", "pad", "arp", "perc", "amb")
LAYER_NAMES = {
    "bass": "Бас", "pad": "Пэд", "arp": "Арп", "perc": "Перкуссия", "amb": "Атмосфера",
}
LAYER_BUTTONS = {
    "bass": "🎸 Бас", "pad": "🎹 Пэд / аккорды", "arp": "✨ Арпеджио",
    "perc": "🥁 Перкуссия", "amb": "🌫 Атмосфера",
}
# Целевой пик слоя (дБFS) — слой сидит под ударными, итог всё равно нормализуется
LAYER_PEAK_DB = {"bass": -14, "pad": -16, "arp": -18, "perc": -19, "amb": -21}
# В каких секциях структуры слой молчит
MUTED_SECTIONS = {
    "bass": {"intro", "break"},
    "perc": {"intro"},
    "arp": {"intro"},
    "pad": set(),
    "amb": set(),
}
# Прогрессии по ступеням лада (индексы)
PROGRESSIONS = ([0, 3, 4, 3], [0, 5, 3, 4], [0, 2, 3, 4], [0, 4, 5, 3], [0, 3, 0, 4])


@lru_cache(maxsize=256)
def _tone_second(freq_hz: int, wave: str) -> AudioSegment:
    """Ровно 1 секунда тона целой частоты (в ней целое число периодов — зацикливается без щелчка)."""
    n = SAMPLE_RATE
    amp = 12000
    two_pi = 2 * math.pi
    if wave == "tri":
        data = [int(amp * (abs(((freq_hz * i / n) % 1.0) * 4 - 2) - 1)) for i in range(n)]
    else:
        data = [int(amp * math.sin(two_pi * freq_hz * i / n)) for i in range(n)]
    return AudioSegment(
        data=array.array("h", data).tobytes(), sample_width=2, frame_rate=SAMPLE_RATE, channels=1
    )


def _tone(freq: float, ms: int, wave: str = "sine", gain_db: float = 0.0) -> AudioSegment:
    f = max(20, int(round(freq)))
    sec = _tone_second(f, wave)
    reps = int(math.ceil(ms / 1000.0))
    seg = (sec * reps)[:ms]
    return seg + gain_db if gain_db else seg


def _chord_semitones(scale, degree: int, notes: int = 3):
    L = len(scale)
    out = []
    for k in range(notes):
        idx = degree + 2 * k
        out.append(scale[idx % L] + 12 * (idx // L))
    return out


def _chord_plan(meta: dict, rng: random.Random):
    """[(старт_мс, длина_мс, [семитоны]), ...] — смена аккорда каждые 2 такта (1 такт в коротких треках)."""
    bar_ms = meta["bar_ms"]
    bars = meta["bars"]
    block_bars = 2 if bars >= 4 else 1
    scale = meta["scale"]
    prog = rng.choice(PROGRESSIONS)
    chords = []
    n_blocks = int(math.ceil(bars / block_bars))
    for i in range(n_blocks):
        degree = prog[i % len(prog)]
        start = int(round(i * block_bars * bar_ms))
        length = int(round(block_bars * bar_ms))
        notes = 4 if rng.random() < 0.35 else 3
        chords.append((start, length, _chord_semitones(scale, degree, notes)))
    return chords


def _mask_sections(layer: AudioSegment, meta: dict, muted) -> AudioSegment:
    if not muted:
        return layer
    structure = meta["structure"]
    bar_ms = meta["bar_ms"]
    total = len(layer)
    ranges = []
    cur = None
    for i, section in enumerate(structure):
        on = section not in muted
        start = int(round(i * bar_ms))
        end = int(round((i + 1) * bar_ms)) if i < len(structure) - 1 else total
        if on and cur is None:
            cur = [start, end]
        elif on:
            cur[1] = end
        elif cur is not None:
            ranges.append(cur)
            cur = None
    if cur is not None:
        ranges.append(cur)
    out = AudioSegment.silent(duration=total, frame_rate=SAMPLE_RATE).set_channels(1)
    for a, b in ranges:
        # хвост ноты после конца секции мягко гасим, начало — короткий фейд
        piece = layer[a:min(total, b + 120)]
        if a > 0:
            piece = piece.fade_in(8)
        if b < total:
            piece = piece.fade_out(min(120, max(10, len(piece) // 2)))
        out = out.overlay(piece, position=a)
    return out


def _scale_to_peak(layer: AudioSegment, target_db: float) -> AudioSegment:
    peak_db = layer.max_dBFS
    if peak_db == float("-inf"):
        return layer
    return layer.apply_gain(target_db - peak_db)


def _pad_layer(meta, rng):
    total = meta["duration_ms"] + TAIL_MS
    base_hz = meta["root_hz"] * 4
    layer = AudioSegment.silent(duration=total, frame_rate=SAMPLE_RATE).set_channels(1)
    lp = rng.choice([1800, 2400, 3200])
    for start, length, semis in _chord_plan(meta, rng):
        seg_len = length + 700
        chord = AudioSegment.silent(duration=seg_len, frame_rate=SAMPLE_RATE).set_channels(1)
        for semi in semis:
            f = base_hz * (2 ** (semi / 12.0))
            chord = chord.overlay(_tone(f, seg_len, "sine", -6))
            chord = chord.overlay(_tone(f * 1.004, seg_len, "tri", -12))  # лёгкий «хорус»
        chord = chord.low_pass_filter(lp).fade_in(min(500, length // 3)).fade_out(650)
        layer = layer.overlay(chord, position=start)
    return layer


def _arp_layer(meta, rng):
    bar_ms = meta["bar_ms"]
    step_ms = meta["step_ms"]
    base_hz = meta["root_hz"] * 8
    rate = rng.choice([1, 2, 2])  # 16-е или 8-е
    pattern = rng.choice(["up", "updown", "skip"])
    wave = rng.choice(["sine", "tri"])
    echo_steps = rng.choice([2, 3, 4])
    total = meta["duration_ms"] + TAIL_MS
    layer = AudioSegment.silent(duration=total, frame_rate=SAMPLE_RATE).set_channels(1)
    chords = _chord_plan(meta, rng)
    note_ms = int(step_ms * rate * 1.8 + 90)
    steps_per_bar = 16 // rate
    for start, length, semis in chords:
        tones = list(semis) + [semis[0] + 12]
        if pattern == "up":
            seq = tones
        elif pattern == "updown":
            seq = tones + tones[-2:0:-1]
        else:
            seq = [tones[i] for i in (0, 2, 1, 3, 2, 1) if i < len(tones)]
        n_notes = int(round(length / (step_ms * rate)))
        for n in range(n_notes):
            semi = seq[n % len(seq)]
            if rng.random() < 0.12:
                continue  # пропуск ноты — живее
            f = base_hz * (2 ** (semi / 12.0))
            note = _tone(f, note_ms, wave, -4).fade_in(3).fade_out(note_ms - 3).low_pass_filter(5200)
            pos = start + int(round(n * step_ms * rate))
            if pos >= total:
                break
            gain = rng.uniform(-3, 0) + (2 if (n % steps_per_bar == 0) else 0)
            layer = layer.overlay(note + gain, position=pos)
            echo_pos = pos + int(round(step_ms * echo_steps))
            if echo_pos < total:
                layer = layer.overlay(note + gain - 9, position=echo_pos)
    return layer


def _perc_layer(meta, rng):
    style = meta["style"]
    bar_ms = meta["bar_ms"]
    step_ms = meta["step_ms"]
    bars = meta["bars"]
    total = meta["duration_ms"] + TAIL_MS
    lo, hi = SWING_RANGE.get(style, (0.0, 0.05))
    swing_ms = rng.uniform(lo, hi) * step_ms
    jitter = {"techno": 2.0, "house": 4.0, "hip-hop": 7.0}.get(style, 3.0)

    voices = []
    shaker = _kit_sample(style, "hat", 3, 25, 0, 5000)
    rim = _kit_sample(style, "snare", 6, 70, 0, 900)
    conga = _kit_sample(style, "kick", rng.choice([9, 10, 12]), 140, 1400, 0)
    pools = {
        "shaker": [(i, rng.uniform(-14, -9)) for i in range(16) if rng.random() < 0.9],
        "rim": [(s, -8) for s in rng.choice([[3, 7, 11, 15], [2, 6, 10, 14], [3, 10, 13], [5, 11, 14]])],
        "conga": [(s, rng.uniform(-9, -6)) for s in rng.choice(
            [[2, 5, 7, 10, 13], [3, 6, 9, 12, 15], [1, 4, 7, 10, 13, 15]])],
    }
    samples = {"shaker": shaker, "rim": rim, "conga": conga}
    names = rng.sample(["shaker", "rim", "conga"], 2)
    for name in names:
        if samples[name] is not None:
            voices.append((name, samples[name]))

    layer = AudioSegment.silent(duration=total, frame_rate=SAMPLE_RATE).set_channels(1)
    for bar_idx in range(bars):
        bar_start = int(round(bar_idx * bar_ms))
        bar_seg = AudioSegment.silent(duration=int(bar_ms) + 600, frame_rate=SAMPLE_RATE).set_channels(1)
        for name, sample in voices:
            for step, gain in pools[name]:
                # лёгкая вариативность от такта к такту
                if name == "shaker" and rng.random() < 0.06:
                    continue
                pos = step * step_ms + (swing_ms if step % 2 else 0) + rng.uniform(-jitter, jitter)
                bar_seg = bar_seg.overlay(sample + gain + rng.uniform(-1.5, 1.5), position=max(0, int(round(pos))))
        layer = layer.overlay(bar_seg, position=bar_start)
    return layer


def _bass_layer(meta, rng):
    style = meta["style"]
    step_ms = meta["step_ms"]
    bar_ms = meta["bar_ms"]
    bars = meta["bars"]
    total = meta["duration_ms"] + TAIL_MS
    src = _load_sample(style, "bass")
    layer = AudioSegment.silent(duration=total, frame_rate=SAMPLE_RATE).set_channels(1)
    if src is None:
        return layer
    f0 = BASS_F0.get(style, 55.0)
    rhythm = rng.choice(BASS_RHYTHMS[style])
    notes = _bass_degrees(rhythm, meta["scale"], rng)
    for bar_idx in range(bars):
        bar_start = int(round(bar_idx * bar_ms))
        for step, dur, deg in notes:
            target = meta["root_hz"] * (2 ** (deg / 12.0)) * 2  # октавой выше основного баса
            shift = 12 * math.log2(max(30.0, target) / f0)
            note = _pitch_shift(src, shift)
            note_len = int(dur * step_ms + 50)
            if len(note) > note_len:
                note = note[:note_len].fade_out(min(60, note_len // 3))
            pos = bar_start + int(round(step * step_ms))
            if pos < total:
                layer = layer.overlay(note + rng.uniform(-2, 0), position=pos)
    return layer


def _amb_layer(meta, rng, seed):
    total = meta["duration_ms"]
    amb = None
    # Пытаемся взять тип эмбиента, отличный от того, что уже в бите
    for attempt in range(8):
        r = random.Random(seed + attempt * 7919)
        cand, kind = render_ambient(
            total, r, meta["root_hz"], meta["scale"], meta["style"], meta["structure"],
            meta["bar_ms"], meta["step_ms"],
        )
        amb = cand
        if kind != meta.get("amb_kind"):
            break
    return amb


def render_layer(kind: str, meta: dict, layer_seed: int):
    """Возвращает (AudioSegment длиной meta['duration_ms'], duck_bool). duck_bool — прижимать к кику."""
    if kind not in LAYER_KINDS:
        raise ValueError(f"Неизвестная дорожка: {kind}")
    rng = random.Random(int(layer_seed))
    if kind == "pad":
        layer = _pad_layer(meta, rng)
    elif kind == "arp":
        layer = _arp_layer(meta, rng)
    elif kind == "perc":
        layer = _perc_layer(meta, rng)
    elif kind == "bass":
        layer = _bass_layer(meta, rng)
    else:
        layer = _amb_layer(meta, rng, int(layer_seed))
    layer = _fit_len(layer, meta["duration_ms"])
    layer = _mask_sections(layer, meta, MUTED_SECTIONS.get(kind, set()))
    layer = _scale_to_peak(layer, LAYER_PEAK_DB[kind])
    return layer, kind == "bass"
