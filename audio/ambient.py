"""Тихий эмбиент-слой под ударными: пэд, винил, ветер/дождь или колокольчики."""
import math
import random

from pydub import AudioSegment
from pydub.generators import Sine

SAMPLE_RATE = 44100

KINDS = ("pad", "vinyl", "wind", "rain", "bells")

# Относительная громкость эмбиента по секции формы трека (дБ)
SECTION_GAIN = {
    "intro": 0,
    "main": -2,
    "variation": -1,
    "break": 2,
}


def _mono(seg: AudioSegment) -> AudioSegment:
    return seg.set_frame_rate(SAMPLE_RATE).set_channels(1).set_sample_width(2)


def _silent(ms: int) -> AudioSegment:
    return AudioSegment.silent(duration=max(1, int(ms)), frame_rate=SAMPLE_RATE).set_channels(1)


def _chord_intervals(scale):
    third = 3 if 3 in scale else 4
    fifth = 7 if 7 in scale else 5
    seventh = 10 if 10 in scale else (11 if 11 in scale else None)
    iv = [0, third, fifth, 12]
    if seventh is not None:
        iv.append(seventh)
    return iv


def _pad(duration_ms: int, root_hz: float, scale, rng: random.Random) -> AudioSegment:
    """Медленно дышащий аккордовый дрон в тональности трека."""
    base = root_hz * 4  # две октавы над басовым корнем
    intervals = _chord_intervals(scale)
    if rng.random() < 0.4 and len(intervals) > 3:
        intervals = list(intervals)
        intervals.pop(rng.randrange(len(intervals)))
    chord = _silent(duration_ms)
    for iv in intervals:
        freq = base * (2 ** (iv / 12)) * (1 + rng.uniform(-0.002, 0.002))
        tone = Sine(freq).to_audio_segment(duration=duration_ms, volume=-22)
        chord = chord.overlay(_mono(tone))
    # чуть более высокое «дыхание»: второй слой короче, с кроссфейдами
    breath_ms = min(4000, duration_ms // 3)
    if breath_ms > 800 and duration_ms > breath_ms + 500:
        pos = rng.randint(duration_ms // 5, max(duration_ms // 5 + 1, duration_ms - breath_ms - 200))
        air = Sine(base * 2 * (1 + rng.uniform(-0.003, 0.003))).to_audio_segment(
            duration=breath_ms, volume=-28
        )
        chord = chord.overlay(_mono(air).fade_in(400).fade_out(400), position=pos)
    lp = rng.randint(1600, 3600)
    chord = _mono(chord).low_pass_filter(lp).high_pass_filter(90)
    fade = min(1800, duration_ms // 4)
    return chord.fade_in(fade).fade_out(fade)


def _noise_bed(duration_ms: int, volume: float, hp: int, lp: int, rng: random.Random) -> AudioSegment:
    """Белый шум из seed-генератора (воспроизводимо; общий random не трогаем)."""
    n = max(1, int(duration_ms * SAMPLE_RATE / 1000))
    raw = rng.randbytes(2 * n)
    noise = AudioSegment(data=raw, sample_width=2, frame_rate=SAMPLE_RATE, channels=1)
    noise = noise + volume
    if hp:
        noise = noise.high_pass_filter(hp)
    if lp:
        noise = noise.low_pass_filter(lp)
    return noise


def _vinyl(duration_ms: int, rng: random.Random) -> AudioSegment:
    """Тихий шум ленты/винила с редким треском."""
    bed = _noise_bed(duration_ms, -32, hp=200, lp=rng.randint(6000, 10000), rng=rng)
    hiss = _noise_bed(duration_ms, -36, hp=4000, lp=12000, rng=rng)
    bed = bed.overlay(hiss)
    # редкие щелчки
    t = rng.randint(80, 400)
    while t < duration_ms - 20:
        click_ms = rng.randint(4, 14)
        click = _noise_bed(click_ms, rng.uniform(-22, -14), hp=1000, lp=9000, rng=rng)
        bed = bed.overlay(click.fade_out(max(2, click_ms - 1)), position=t)
        t += rng.randint(180, 900)
    return bed.fade_in(200).fade_out(min(800, duration_ms // 5))


def _wind(duration_ms: int, rng: random.Random) -> AudioSegment:
    lp = rng.randint(350, 900)
    bed = _noise_bed(duration_ms, -26, hp=60, lp=lp, rng=rng)
    # второй слой чуть выше — «порывы»
    gust_len = min(3500, max(800, duration_ms // 5))
    pos = 0
    while pos < duration_ms:
        glen = rng.randint(int(gust_len * 0.6), gust_len)
        if pos + 200 >= duration_ms:
            break
        gust = _noise_bed(min(glen, duration_ms - pos), -24, hp=80, lp=rng.randint(500, 1400), rng=rng)
        gust = gust.fade_in(min(400, len(gust) // 3)).fade_out(min(500, len(gust) // 2))
        bed = bed.overlay(gust - rng.uniform(0, 4), position=pos)
        pos += rng.randint(gust_len, gust_len * 2)
    return bed.fade_in(min(1500, duration_ms // 4)).fade_out(min(1500, duration_ms // 4))


def _rain(duration_ms: int, rng: random.Random) -> AudioSegment:
    bed = _noise_bed(duration_ms, -30, hp=1800, lp=9000, rng=rng)
    # более плотный «шум капель» — короткое модулированное шипение кусками
    t = 0
    while t < duration_ms:
        burst = rng.randint(80, 220)
        drop = _noise_bed(burst, rng.uniform(-24, -16), hp=2500, lp=10000, rng=rng)
        drop = drop.fade_in(min(15, burst // 3)).fade_out(min(40, burst // 2))
        bed = bed.overlay(drop, position=t)
        t += rng.randint(40, 180)
    return bed.fade_in(400).fade_out(min(800, duration_ms // 5))


def _bells(duration_ms: int, root_hz: float, scale, rng: random.Random, step_ms: float) -> AudioSegment:
    """Редкие «колокольчики»/арпеджио с длинным затуханием, как с ревером."""
    bed = _silent(duration_ms)
    base = root_hz * 8
    interval = step_ms * rng.choice([2, 4, 4, 8])
    t = rng.uniform(0, interval)
    while t < duration_ms - 50:
        if rng.random() < 0.5:
            deg = scale[rng.choice([0, 0, 1, 2, min(2, len(scale) - 1), len(scale) - 1])]
            octv = rng.choice([1, 1, 2])
            freq = base * octv * (2 ** (deg / 12)) * (1 + rng.uniform(-0.002, 0.002))
            body = rng.randint(50, 110)
            tail = rng.randint(700, 1500)
            note = Sine(freq).to_audio_segment(duration=body + tail, volume=-20)
            note = _mono(note).fade_in(6).fade_out(tail)
            pos = int(t)
            if pos < duration_ms:
                bed = bed.overlay(note, position=pos)
                # короткий «ревер» — задержанная тише копия
                delay = rng.randint(90, 220)
                if pos + delay < duration_ms:
                    bed = bed.overlay(note - 8, position=pos + delay)
        t += interval
    return bed.low_pass_filter(rng.randint(4000, 7000)).high_pass_filter(200)


def _shape_by_sections(amb: AudioSegment, sections, bar_ms: float, duration_ms: int) -> AudioSegment:
    parts = []
    for i, sec in enumerate(sections):
        start = int(round(i * bar_ms))
        end = int(round(min(duration_ms, (i + 1) * bar_ms)))
        if start >= duration_ms or end <= start:
            continue
        parts.append(amb[start:end] + SECTION_GAIN.get(sec, 0))
    if not parts:
        return amb[:duration_ms]
    out = parts[0]
    for p in parts[1:]:
        out += p
    return out[:duration_ms]


def render_ambient(
    duration_ms: int,
    rng: random.Random,
    root_hz: float,
    scale,
    style: str,
    sections,
    bar_ms: float,
    step_ms: float,
):
    """Тихая подложка длиной duration_ms, уже с запасом по уровню (ещё не нормализована)."""
    # Предпочтения слегка зависят от стиля, но все типы доступны
    weights = {
        "techno": ("pad", "wind", "bells", "vinyl", "pad"),
        "hip-hop": ("vinyl", "vinyl", "pad", "rain", "wind"),
        "house": ("pad", "bells", "pad", "vinyl", "wind"),
    }
    kind = rng.choice(weights.get(style, KINDS))
    if kind == "pad":
        amb = _pad(duration_ms, root_hz, scale, rng)
    elif kind == "vinyl":
        amb = _vinyl(duration_ms, rng)
    elif kind == "wind":
        amb = _wind(duration_ms, rng)
    elif kind == "rain":
        amb = _rain(duration_ms, rng)
    else:
        amb = _bells(duration_ms, root_hz, scale, rng, step_ms)

    # Иногда совсем тихо накладываем винил под пэд/колокола
    if kind in ("pad", "bells") and rng.random() < 0.3:
        amb = amb.overlay(_vinyl(duration_ms, rng) - 6)

    # Общий запас: эмбиент должен сидеть под ударными
    amb = _mono(amb) + rng.uniform(-6, -2)
    amb = _shape_by_sections(amb, sections, bar_ms, duration_ms)
    if len(amb) < duration_ms:
        amb = amb + _silent(duration_ms - len(amb))
    return amb[:duration_ms], kind
