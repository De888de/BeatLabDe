import array
import math
import os
import random
from functools import lru_cache

try:
    import audioop
except ImportError:  # pragma: no cover
    audioop = None

from pydub import AudioSegment, effects
from pydub.generators import Sine, Triangle

from audio.ambient import render_ambient

SAMPLE_RATE = 44100
SAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")

VALID_LENGTHS = [8, 16, 30]
DEFAULT_LENGTH = 16

SAMPLE_GAIN_DB = -14
KICK_GAIN_DB = 2.5

DUCK = {
    "techno":  {"db": -5.5, "attack": 5,  "hold": 40, "release": 80},
    "hip-hop": {"db": -6.5, "attack": 8,  "hold": 70, "release": 160},
    "house":   {"db": -6.0, "attack": 6,  "hold": 55, "release": 120},
}

TAIL_MS = 1000
FADE_OUT_MS = 600

# Исходная высота басового сэмпла (Гц) — для транспозиции в выбранную тональность
BASS_F0 = {"techno": 55.0, "hip-hop": 48.0, "house": 55.0}
# Корни в районе E1–B1
ROOTS_HZ = (41.20, 43.65, 46.25, 49.00, 51.91, 55.00, 58.27, 61.74)

SCALES = {
    "minor_penta": (0, 3, 5, 7, 10),
    "natural_minor": (0, 2, 3, 5, 7, 8, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "major": (0, 2, 4, 5, 7, 9, 11),
    "major_penta": (0, 2, 4, 7, 9),
}
STYLE_SCALES = {
    "techno": ("minor_penta", "natural_minor", "harmonic_minor"),
    "hip-hop": ("minor_penta", "natural_minor", "dorian"),
    "house": ("dorian", "major", "minor_penta", "major_penta"),
}

# Свинг — доля шага 1/16, на которую сдвигаются нечётные доли
SWING_RANGE = {
    "techno": (0.00, 0.05),
    "hip-hop": (0.08, 0.18),
    "house": (0.02, 0.09),
}

# Пулы базовых паттернов: список хитов (шаг, громкость дБ). Шаг может быть дробным (1/32).
KICK_POOLS = {
    "techno": [
        [(0, 0), (4, 0), (8, 0), (12, 0)],
        [(0, 0), (4, 0), (8, 0), (10, -5), (12, 0)],
        [(0, 0), (4, 0), (8, 0), (11, -4), (12, 0)],
        [(0, 0), (4, 0), (6, -6), (8, 0), (12, 0)],
        [(0, 0), (4, 0), (8, 0), (12, 0), (14, -6)],
    ],
    "hip-hop": [
        [(0, 0), (6, -2), (10, -1)],
        [(0, 0), (7, -2), (8, -4), (10, -1)],
        [(0, 0), (3, -4), (6, -2), (10, -1)],
        [(0, 0), (8, -1), (11, -3)],
        [(0, 0), (6, -2), (10, -1), (11, -5)],
        [(0, 0), (5, -3), (10, -2)],
    ],
    "house": [
        [(0, 0), (4, 0), (8, 0), (12, 0)],
        [(0, 0), (4, 0), (8, 0), (12, 0), (14, -5)],
        [(0, 0), (4, 0), (7, -6), (8, 0), (12, 0)],
        [(0, 0), (4, 0), (8, 0), (11, -5), (12, 0)],
    ],
}

SNARE_POOLS = {
    "techno": [
        [(4, -4), (12, -4)],
        [(4, -6), (12, -3)],
        [],  # только клэп
    ],
    "hip-hop": [
        [(4, -1), (12, -1)],
        [(4, -1), (12, -1), (7, -14)],
        [(4, 0), (12, -1), (15, -12)],
    ],
    "house": [
        [(4, -9), (12, -9)],
        [(4, -12), (12, -8)],
        [],
    ],
}

CLAP_POOLS = {
    "techno": [
        [(4, -3), (12, -3)],
        [(4, -4), (12, -2)],
        [(12, -3)],
        [],
    ],
    "hip-hop": [
        [(4, -6), (12, -6)],
        [(4, -8), (12, -5)],
        [],
    ],
    "house": [
        [(4, -2), (12, -2)],
        [(4, -3), (12, -1)],
        [(4, -2), (12, -2), (14, -10)],
    ],
}

HAT_POOLS = {
    "techno": [
        [(1, -12), (3, -10), (5, -12), (7, -10), (9, -12), (11, -10), (13, -12), (15, -9)],
        [(2, -10), (6, -10), (10, -10), (14, -9)],
        [(0, -14), (2, -10), (4, -14), (6, -10), (8, -14), (10, -10), (12, -14), (14, -9)],
        [(1, -13), (2, -11), (3, -13), (5, -13), (6, -10), (7, -13),
         (9, -13), (10, -11), (11, -13), (13, -13), (14, -10), (15, -9)],
    ],
    "hip-hop": [
        [(0, -10), (2, -12), (4, -10), (6, -12), (8, -10), (10, -12), (12, -10), (14, -12)],
        [(0, -11), (2, -13), (3, -16), (4, -11), (6, -13), (8, -11), (10, -13), (12, -11), (14, -13)],
        [(2, -12), (4, -11), (6, -13), (8, -11), (10, -13), (12, -11), (14, -12)],
        [(0, -10), (4, -11), (8, -10), (12, -11), (2, -15), (10, -15)],
    ],
    "house": [
        [(1, -14), (3, -11), (5, -14), (7, -11), (9, -14), (11, -11), (13, -14), (15, -11)],
        [(2, -10), (6, -10), (10, -10), (14, -9)],
        [(1, -15), (2, -12), (3, -12), (5, -15), (6, -11), (7, -12),
         (9, -15), (10, -11), (11, -12), (13, -15), (14, -10), (15, -11)],
        [(3, -12), (7, -11), (11, -12), (15, -10)],
    ],
}

OHAT_POOLS = {
    "techno": [
        [(2, -9), (6, -9), (10, -9), (14, -9)],
        [(6, -8), (14, -8)],
        [(2, -10), (10, -9), (14, -8)],
        [(14, -8)],
    ],
    "hip-hop": [
        [(15, -12)],
        [(7, -14), (15, -11)],
        [(6, -13), (14, -12)],
        [],
    ],
    "house": [
        [(2, -8), (6, -8), (10, -8), (14, -8)],
        [(6, -8), (14, -7)],
        [(2, -9), (6, -9), (10, -9), (14, -7), (15, -14)],
        [(14, -7)],
    ],
}

# Ритмы баса: (шаг, длительность в шагах)
BASS_RHYTHMS = {
    "techno": [
        [(2, 2), (6, 2), (10, 2), (14, 2)],
        [(0, 2), (3, 1), (6, 2), (10, 2), (14, 1)],
        [(2, 1), (3, 1), (6, 2), (10, 1), (11, 1), (14, 2)],
        [(0, 4), (8, 2), (12, 2)],
        [(4, 2), (6, 1), (10, 2), (14, 2)],
    ],
    "hip-hop": [
        [(0, 6), (10, 4)],
        [(0, 4), (8, 2), (10, 4)],
        [(0, 3), (6, 2), (10, 4)],
        [(0, 5), (8, 1), (10, 3), (14, 2)],
        [(0, 4), (7, 1), (10, 5)],
    ],
    "house": [
        [(3, 1), (7, 1), (11, 1), (15, 1)],
        [(0, 2), (3, 1), (7, 1), (8, 2), (11, 1), (15, 1)],
        [(3, 2), (7, 2), (11, 2), (14, 2)],
        [(4, 2), (7, 1), (12, 2), (15, 1)],
        [(0, 3), (7, 1), (10, 2), (15, 1)],
    ],
}

# Множители громкости партии в секции (0 = выключить)
SECTION_MIX = {
    "intro": {"kick": 0.85, "hat": 0.8, "ohat": 0.6, "snare": 0.0, "clap": 0.0, "bass": 0.0, "shaker": 0.0, "stab": 0.0},
    "main": {},
    "variation": {"hat": 1.1, "ohat": 1.15, "shaker": 1.15, "stab": 1.1},
    "break": {"kick": 0.0, "bass": 0.15, "hat": 1.0, "ohat": 1.2, "snare": 0.3, "clap": 0.3, "shaker": 0.8, "stab": 0.0},
}

FILL_KINDS = ("snare_roll", "kick_snare", "hat_roll", "clap_roll")


@lru_cache(maxsize=None)
def _load_sample(style: str, name: str):
    path = os.path.join(SAMPLES_DIR, style, f"{name}.wav")
    if not os.path.isfile(path):
        return None
    sample = AudioSegment.from_wav(path)
    sample = sample.set_frame_rate(SAMPLE_RATE).set_channels(1).set_sample_width(2)
    sample = sample + SAMPLE_GAIN_DB
    if name == "kick":
        sample = sample + KICK_GAIN_DB
    return sample


def _pitch_shift(seg: AudioSegment, semitones: float) -> AudioSegment:
    if abs(semitones) < 0.01:
        return seg
    new_rate = int(round(seg.frame_rate * (2 ** (semitones / 12.0))))
    shifted = seg._spawn(seg.raw_data, overrides={"frame_rate": new_rate})
    return shifted.set_frame_rate(seg.frame_rate)


@lru_cache(maxsize=512)
def _kit_sample(style: str, name: str, semitones: int, fade_ms: int, lowpass: int, highpass: int):
    sample = _load_sample(style, name)
    if sample is None:
        return None
    sample = _pitch_shift(sample, semitones)
    if fade_ms and fade_ms < len(sample):
        sample = sample.fade_out(fade_ms)
    if lowpass:
        sample = sample.low_pass_filter(lowpass)
    if highpass:
        sample = sample.high_pass_filter(highpass)
    return sample


def bars_for_duration(bpm: int, duration_sec: int) -> int:
    bar_sec = 4 * 60 / bpm
    return max(1, math.ceil(duration_sec / bar_sec))


def _duck_layer_slow(layer: AudioSegment, positions_ms, duck_db, attack_ms, hold_ms, release_ms):
    """Запасной вариант (без audioop): поэлементная огибающая."""
    samples = array.array(layer.array_type, layer.get_array_of_samples())
    n = len(samples)
    sr = layer.frame_rate
    env = [1.0] * n
    min_gain = 10 ** (duck_db / 20.0)
    att = max(1, int(round(attack_ms * sr / 1000)))
    hld = max(0, int(round(hold_ms * sr / 1000)))
    rel = max(1, int(round(release_ms * sr / 1000)))
    for t_ms in positions_ms:
        i0 = int(round(t_ms * sr / 1000))
        for k in range(att + hld + rel):
            i = i0 + k
            if not (0 <= i < n):
                continue
            if k < att:
                g = 1.0 + (min_gain - 1.0) * (k / att)
            elif k < att + hld:
                g = min_gain
            else:
                g = min_gain + (1.0 - min_gain) * ((k - att - hld) / rel)
            env[i] = min(env[i], g)
    peak = int(layer.max_possible_amplitude)
    for i in range(n):
        v = int(round(samples[i] * env[i]))
        samples[i] = max(-peak, min(peak - 1, v))
    return AudioSegment(
        data=samples.tobytes(), sample_width=layer.sample_width,
        frame_rate=layer.frame_rate, channels=layer.channels,
    )


def _duck_layer(layer: AudioSegment, positions_ms, duck_db, attack_ms, hold_ms, release_ms):
    """Сайдчейн: приглушает слой около каждого момента positions_ms (быстро, кусками по 32 сэмпла)."""
    if not positions_ms or duck_db == 0:
        return layer
    layer = layer.set_channels(1).set_sample_width(2)
    if audioop is None:
        return _duck_layer_slow(layer, positions_ms, duck_db, attack_ms, hold_ms, release_ms)
    sr = layer.frame_rate
    raw = layer.raw_data
    n = len(raw) // 2
    chunk = 32
    n_chunks = (n + chunk - 1) // chunk
    gains = [1.0] * n_chunks
    min_gain = 10 ** (duck_db / 20.0)
    att = max(1, int(round(attack_ms * sr / 1000)))
    hld = max(0, int(round(hold_ms * sr / 1000)))
    rel = max(1, int(round(release_ms * sr / 1000)))
    total = att + hld + rel
    for t_ms in positions_ms:
        i0 = int(round(t_ms * sr / 1000))
        c_start = max(0, (i0 // chunk))
        c_end = min(n_chunks, (i0 + total) // chunk + 1)
        for c in range(c_start, c_end):
            k = c * chunk + chunk // 2 - i0
            if k < 0 or k >= total:
                continue
            if k < att:
                g = 1.0 + (min_gain - 1.0) * (k / att)
            elif k < att + hld:
                g = min_gain
            else:
                g = min_gain + (1.0 - min_gain) * ((k - att - hld) / rel)
            if g < gains[c]:
                gains[c] = g
    out = bytearray()
    step = chunk * 2
    for c in range(n_chunks):
        piece = raw[c * step:(c + 1) * step]
        g = gains[c]
        out += audioop.mul(piece, 2, g) if g < 0.9999 else piece
    return AudioSegment(data=bytes(out), sample_width=2, frame_rate=sr, channels=1)


def duck_to_kicks(layer: AudioSegment, kick_times, style: str) -> AudioSegment:
    """Приглушает бас/слой под ударами кика с настройками стиля."""
    duck = DUCK.get(style, DUCK["house"])
    return _duck_layer(layer, kick_times, duck["db"], duck["attack"], duck["hold"], duck["release"])


def _build_structure(bars: int, duration_sec: int) -> list:
    sections = ["main"] * bars
    if bars >= 3:
        intro_len = 1 if duration_sec <= 8 or bars < 6 else 2
        for i in range(intro_len):
            sections[i] = "intro"
    if duration_sec >= 16 and bars >= 6:
        end_var = 1 if bars < 10 else 2
        for i in range(bars - end_var, bars):
            if sections[i] != "intro":
                sections[i] = "variation"
    if duration_sec >= 30 and bars >= 10:
        mid = bars // 2
        br = 2 if bars >= 14 else 1
        start = max(2, mid - br // 2)
        for i in range(start, min(bars - 1, start + br)):
            if sections[i] == "main":
                sections[i] = "break"
    return sections


def _fill_hits(kind: str, rng: random.Random) -> dict:
    if kind == "snare_roll":
        start = rng.choice([12, 13])
        hits = [(start + i * 0.5, -9 + i) for i in range(int((16 - start) * 2))]
        return {"snare": hits[:8]}
    if kind == "kick_snare":
        return {
            "kick": [(13, -2), (15, -1)],
            "snare": [(14, -4), (15, -3)],
        }
    if kind == "hat_roll":
        return {"hat": [(12 + i * 0.5, -10 + i * 0.6) for i in range(8)]}
    return {"clap": [(13, -8), (14, -6), (15, -4)]}


def _humanize_gain(gain: float, amount: float, rng: random.Random) -> float:
    if amount <= 0:
        return gain
    return gain + rng.uniform(-amount, amount)


def _make_plan(style: str, rng: random.Random, bars: int, duration_sec: int) -> dict:
    scale_name = rng.choice(STYLE_SCALES[style])
    extra_choices = ["shaker", "stab", "none"]
    if style == "house":
        extra_choices += ["shaker"]
    extra = rng.choice(extra_choices)
    lo, hi = SWING_RANGE[style]
    return {
        "kick": list(rng.choice(KICK_POOLS[style])),
        "snare": list(rng.choice(SNARE_POOLS[style])),
        "clap": list(rng.choice(CLAP_POOLS[style])),
        "hat": list(rng.choice(HAT_POOLS[style])),
        "ohat": list(rng.choice(OHAT_POOLS[style])),
        "bass_rhythm": list(rng.choice(BASS_RHYTHMS[style])),
        "bass_rhythm_b": list(rng.choice(BASS_RHYTHMS[style])),
        "scale": SCALES[scale_name],
        "scale_name": scale_name,
        "root_hz": rng.choice(ROOTS_HZ),
        "swing": rng.uniform(lo, hi),
        "humanize_ms": {"techno": rng.uniform(1, 4), "house": rng.uniform(2, 7), "hip-hop": rng.uniform(5, 13)}[style],
        "humanize_db": rng.uniform(0.8, 2.2),
        "kick_shift": rng.randint(-2, 2),
        "snare_shift": rng.randint(-2, 3),
        "hat_shift": rng.randint(-1, 2),
        "kick_lp": rng.choice([0, 0, 7000, 9000]),
        "snare_hp": rng.choice([0, 0, 200, 400]),
        "hat_fade": rng.choice([0, 0, 20, 35]),
        "fill_kind": rng.choice(FILL_KINDS),
        "fill_kind_b": rng.choice(FILL_KINDS),
        "extra": extra,
        "structure": _build_structure(bars, duration_sec),
        "ghost": rng.random() < 0.75,
        "hat_density": rng.uniform(0.7, 1.0),
    }


def _section_factor(section: str, name: str) -> float:
    mix = SECTION_MIX.get(section, {})
    return mix.get(name, 1.0)


def _bass_degrees(rhythm, scale, rng: random.Random):
    """Подбирает ступени: доля чаще корень или квинту."""
    degrees = []
    prefer = [0, 0, 0, 2, 2, min(4, len(scale) - 1), min(3, len(scale) - 1), 1 % len(scale)]
    for i, (step, dur) in enumerate(rhythm):
        if step == 0 or (i == 0 and step < 2):
            deg_i = 0
        else:
            deg_i = rng.choice(prefer)
            deg_i = min(int(deg_i), len(scale) - 1)
        degrees.append((step, dur, scale[deg_i]))
    return degrees


def _stab_sample(root_hz: float, scale, rng: random.Random) -> AudioSegment:
    third = 3 if 3 in scale else 4
    fifth = 7 if 7 in scale else 5
    ms = rng.randint(180, 320)
    chord = AudioSegment.silent(duration=ms, frame_rate=SAMPLE_RATE).set_channels(1)
    base = root_hz * 4
    for iv in (0, third, fifth):
        freq = base * (2 ** (iv / 12))
        gen = Sine if rng.random() < 0.6 else Triangle
        tone = gen(freq).to_audio_segment(duration=ms, volume=-18)
        chord = chord.overlay(tone.set_frame_rate(SAMPLE_RATE).set_channels(1))
    return (chord + SAMPLE_GAIN_DB - 6).fade_in(8).fade_out(ms // 2).low_pass_filter(3200)


def _apply_bar_variations(patterns: dict, style: str, section: str, plan: dict, rng: random.Random) -> dict:
    """Призрачные снейры, плотность хэтов, открытый хэт, вариации кика — в рамках стиля."""
    out = {k: list(v) for k, v in patterns.items()}

    # Плотность хэтов: случайно убираем тихие доли
    if out.get("hat") and plan["hat_density"] < 0.98 and section != "break":
        kept = []
        for step, gain in out["hat"]:
            if gain > -11 or rng.random() < plan["hat_density"]:
                kept.append((step, gain))
        if kept:
            out["hat"] = kept

    # Иногда добавляем 16-е к офбитам
    if section in ("main", "variation") and rng.random() < 0.35 and style != "hip-hop":
        existing = {h[0] for h in out.get("hat", [])}
        for step in (1, 5, 9, 13):
            if step not in existing and rng.random() < 0.5:
                out.setdefault("hat", []).append((step, rng.uniform(-16, -13)))

    # Открытый хэт: сдвиг/добавление
    if rng.random() < 0.4:
        if out.get("ohat") and rng.random() < 0.5:
            # перенести последний на 15 или 14
            last = out["ohat"].pop()
            out["ohat"].append((rng.choice([14, 15]), last[1]))
        elif rng.random() < 0.5:
            out.setdefault("ohat", []).append((rng.choice([6, 14, 15]), rng.uniform(-12, -8)))

    # Призрачные снейры
    if plan["ghost"] and section in ("main", "variation"):
        candidates = [6, 7, 10, 14, 15] if style != "house" else [6, 10, 14, 15]
        for step in candidates:
            if rng.random() < 0.28:
                inst = "snare" if _load_sample(style, "snare") else "clap"
                out.setdefault(inst, []).append((step, rng.uniform(-16, -12)))

    # Кик: редкий пропуск последней доли или короткий подхват (не на 0)
    if section == "variation" and rng.random() < 0.35:
        kicks = [h for h in out.get("kick", []) if h[0] != 12]
        if rng.random() < 0.5:
            kicks.append((14, -5))
        else:
            kicks.append((10, -5))
        out["kick"] = kicks or out.get("kick", [])
    elif section == "main" and rng.random() < 0.12:
        out["kick"] = [h for h in out.get("kick", []) if h[0] != 12] or out.get("kick", [])

    return out


def _render_bar(style: str, step_ms: float, bar_index: int, bar_ms: int, plan: dict, rng: random.Random) -> dict:
    """Один такт, разложенный на дорожки: drums (с киком), extra (шейкер/стаб), bass (без сайдчейна).

    Возвращает dict: drums, extra, bass (AudioSegment длиной такт + хвост) и kick_times (мс внутри такта).
    """
    length = bar_ms + TAIL_MS
    drums = AudioSegment.silent(duration=length, frame_rate=SAMPLE_RATE).set_channels(1)
    extra = AudioSegment.silent(duration=length, frame_rate=SAMPLE_RATE).set_channels(1)
    bass_layer = AudioSegment.silent(duration=length, frame_rate=SAMPLE_RATE).set_channels(1)
    swing_ms = plan["swing"] * step_ms
    section = plan["structure"][bar_index] if bar_index < len(plan["structure"]) else "main"

    patterns = {
        "kick": list(plan["kick"]),
        "snare": list(plan["snare"]),
        "clap": list(plan["clap"]),
        "hat": list(plan["hat"]),
        "ohat": list(plan["ohat"]),
    }
    patterns = _apply_bar_variations(patterns, style, section, plan, rng)

    # Филл в конце 4-тактовой фразы, в конце брейка и в последнем такте
    is_phrase_end = (bar_index % 4 == 3)
    is_last = bar_index == len(plan["structure"]) - 1
    is_break_end = section == "break" and (
        bar_index + 1 >= len(plan["structure"]) or plan["structure"][bar_index + 1] != "break"
    )
    if section != "intro" and (is_phrase_end or is_last or is_break_end):
        kind = plan["fill_kind_b"] if section == "variation" or is_last else plan["fill_kind"]
        for name, hits in _fill_hits(kind, rng).items():
            patterns.setdefault(name, []).extend(hits)

    def hit_pos(step: float) -> float:
        pos = step * step_ms
        if int(math.floor(step)) % 2 == 1:
            pos += swing_ms
        # сильные доли кика держим ровнее
        tight = step in (0, 4, 8, 12) and "kick" in patterns
        jitter = plan["humanize_ms"] * (0.35 if tight else 1.0)
        if jitter:
            pos += rng.uniform(-jitter, jitter)
        return max(0.0, pos)

    def sample_for(name: str):
        if name == "kick":
            return _kit_sample(style, "kick", plan["kick_shift"], 0, plan["kick_lp"], 0)
        if name == "snare":
            return _kit_sample(style, "snare", plan["snare_shift"], 0, 0, plan["snare_hp"])
        if name == "clap":
            return _kit_sample(style, "clap", plan["snare_shift"] // 2, 0, 0, 0)
        if name in ("hat", "ohat"):
            fade = plan["hat_fade"] if name == "hat" else 0
            return _kit_sample(style, name, plan["hat_shift"], fade, 0, 0)
        return _load_sample(style, name)

    def overlay_hits(dest, name, hits, sample=None, positions=None):
        factor = _section_factor(section, name)
        if factor <= 0:
            return dest
        sample = sample if sample is not None else sample_for(name)
        if sample is None:
            return dest
        extra_db = 20 * math.log10(factor) if factor != 1 else 0
        for idx, (step, gain) in enumerate(hits):
            pos_f = positions[idx] if positions is not None else hit_pos(step)
            pos = int(round(pos_f))
            if pos >= len(dest):
                continue
            g = _humanize_gain(gain + extra_db, plan["humanize_db"], rng)
            dest = dest.overlay(sample + g, position=pos)
        return dest

    # Перкуссия (без баса и кика)
    for name in ("hat", "ohat", "snare", "clap"):
        drums = overlay_hits(drums, name, patterns.get(name, []))

    # Шейкер: тихие 16-е из хэта (отдельная дорожка extra)
    if plan["extra"] == "shaker" and _section_factor(section, "shaker") > 0:
        shaker = _kit_sample(style, "hat", plan["hat_shift"] + 3, 25, 0, 5000)
        if shaker is not None:
            hits = [(i, rng.uniform(-18, -14)) for i in range(16) if rng.random() < 0.85]
            extra = overlay_hits(extra, "shaker", hits, sample=shaker)

    # Короткий аккордовый стаб (extra)
    if plan["extra"] == "stab" and _section_factor(section, "stab") > 0:
        stab = _stab_sample(plan["root_hz"], plan["scale"], rng)
        steps = [4, 12] if style != "techno" else [0, 8]
        if section == "variation":
            steps = [0, 4, 8, 12]
        for step in steps:
            if rng.random() < 0.75:
                pos = int(round(hit_pos(step)))
                if pos < len(extra):
                    extra = extra.overlay(stab + _humanize_gain(-2, 1.0, rng), position=pos)

    # Бас с тональностью (сайдчейн применяется при сведении, по киками выбранной дорожки)
    rhythm = plan["bass_rhythm_b"] if section == "variation" else plan["bass_rhythm"]
    bass_notes = _bass_degrees(rhythm, plan["scale"], rng)
    bass_src = _load_sample(style, "bass")
    if bass_src is not None and _section_factor(section, "bass") > 0:
        f0 = BASS_F0.get(style, 55.0)
        factor = _section_factor(section, "bass")
        extra_db = 20 * math.log10(factor) if factor != 1 else 0
        for step, dur, deg in bass_notes:
            target = plan["root_hz"] * (2 ** (deg / 12.0))
            shift = 12 * math.log2(max(30.0, target) / f0)
            note = _pitch_shift(bass_src, shift)
            note_len = int(dur * step_ms + (80 if style == "hip-hop" else 40))
            if len(note) > note_len:
                note = note[:note_len].fade_out(min(60, note_len // 3))
            pos = int(round(hit_pos(step)))
            if pos < len(bass_layer):
                bass_layer = bass_layer.overlay(
                    note + _humanize_gain(-1 + extra_db, 0.8, rng), position=pos
                )

    # Кик: позиции считаем один раз — и для звука, и для сайдчейна
    factor_k = _section_factor(section, "kick")
    kick_hits = patterns.get("kick", []) if factor_k > 0 else []
    kick_positions = [hit_pos(step) for step, _gain in kick_hits]
    drums = overlay_hits(drums, "kick", kick_hits, positions=kick_positions)

    return {"drums": drums, "extra": extra, "bass": bass_layer, "kick_times": kick_positions}


def _fit_len(seg: AudioSegment, ms: int) -> AudioSegment:
    """Моно 16 бит 44.1 кГц ровно ms миллисекунд (обрезка или тишина в конце)."""
    seg = seg.set_frame_rate(SAMPLE_RATE).set_channels(1).set_sample_width(2)
    if len(seg) > ms:
        return seg[:ms]
    if len(seg) < ms:
        return seg + AudioSegment.silent(duration=ms - len(seg), frame_rate=SAMPLE_RATE).set_channels(1)
    return seg


def combine(style: str, parts, kick_times, duration_ms: int, fade: bool = True, normalize: bool = True):
    """Сводит дорожки: parts = [(AudioSegment, duck_bool), ...]. Сайдчейн по kick_times, сумма без клиппинга.

    Перед сложением все дорожки одинаково ослабляются так, чтобы сумма пиков не превышала ~0.92 FS
    (гарантированно без клиппинга), затем, при normalize, трек нормализуется (запас 1 дБ).
    """
    prepared = []
    for seg, duck in parts:
        if seg is None:
            continue
        seg = _fit_len(seg, duration_ms)
        if duck and kick_times:
            seg = duck_to_kicks(seg, kick_times, style)
        prepared.append(seg)
    bound = sum(int(seg.max) for seg in prepared) or 1
    ceiling = 0.92 * 32768
    db = 20 * math.log10(min(1.0, ceiling / bound))
    track = AudioSegment.silent(duration=duration_ms, frame_rate=SAMPLE_RATE).set_channels(1)
    for seg in prepared:
        track = track.overlay(seg + db if db < 0 else seg)
    if fade:
        track = track.fade_in(10).fade_out(min(FADE_OUT_MS, duration_ms // 4))
    if normalize:
        track = effects.normalize(track, headroom=1.0)
    return track.set_frame_rate(SAMPLE_RATE)


def _render_bars_stems(style: str, plan: dict, bars: int, bar_ms_f: float, step_ms: float, rng: random.Random) -> dict:
    """Рендерит все такты в сплошные дорожки drums/extra/bass + абсолютные позиции кика (мс)."""
    total = int(math.ceil(bars * bar_ms_f)) + TAIL_MS
    stems = {
        name: AudioSegment.silent(duration=total, frame_rate=SAMPLE_RATE).set_channels(1)
        for name in ("drums", "extra", "bass")
    }
    kick_times = []
    for i in range(bars):
        offset = int(round(i * bar_ms_f))
        bar = _render_bar(style, step_ms, i, int(round(bar_ms_f)), plan, rng)
        for name in ("drums", "extra", "bass"):
            stems[name] = stems[name].overlay(bar[name], position=offset)
        kick_times.extend(offset + t for t in bar["kick_times"])
    stems["kick_times"] = kick_times
    return stems


def plan_key(style: str, seed: int):
    """Тональность бита по seed: (root_hz, scale, scale_name). Те же броски, что в генерации."""
    if style not in STYLE_SCALES:
        raise ValueError(f"Неизвестный стиль: {style}")
    rng = random.Random(int(seed))
    plan = _make_plan(style, rng, bars=8, duration_sec=8)
    return float(plan["root_hz"]), tuple(plan["scale"]), plan["scale_name"]


def render_stems(style: str, bpm: int, duration_sec: int, seed: int, key=None, duration_ms: int = None) -> dict:
    """Рендерит бит по seed в раздельные дорожки (воспроизводимо, без хранения WAV).

    Возвращает dict:
      drums, bass (без сайдчейна), extra (шейкер/стаб), ambient — AudioSegment длиной ровно duration_ms;
      kick_times — моменты ударов кика (мс); meta — параметры (тональность, структура, такт и т.д.).
    key=(root_hz, scale) — принудительно задать тональность (для микса с другим битом).
    duration_ms, если задан, имеет приоритет над duration_sec (нужен для точной длины).
    """
    if style not in KICK_POOLS:
        raise ValueError(f"Неизвестный стиль: {style}")
    if bpm <= 0:
        raise ValueError("BPM должен быть положительным")
    rng = random.Random(int(seed))

    if duration_ms is None:
        duration_ms = int(duration_sec * 1000)
    else:
        duration_ms = int(duration_ms)
    duration_sec = max(1, int(math.ceil(duration_ms / 1000)))
    beat_ms = 60000 / bpm
    bar_ms_f = beat_ms * 4
    step_ms = beat_ms / 4
    bars = bars_for_duration(bpm, duration_sec)
    plan = _make_plan(style, rng, bars, duration_sec)
    if key is not None:
        plan["root_hz"], plan["scale"] = float(key[0]), tuple(key[1])
        plan["scale_name"] = "custom"

    ambient, amb_kind = render_ambient(
        duration_ms, rng, plan["root_hz"], plan["scale"], style, plan["structure"], bar_ms_f, step_ms
    )
    bar_stems = _render_bars_stems(style, plan, bars, bar_ms_f, step_ms, rng)
    stems = {
        "drums": _fit_len(bar_stems["drums"], duration_ms),
        "bass": _fit_len(bar_stems["bass"], duration_ms),
        "extra": _fit_len(bar_stems["extra"], duration_ms),
        "ambient": _fit_len(ambient, duration_ms),
        "kick_times": [t for t in bar_stems["kick_times"] if t < duration_ms],
        "meta": {
            "style": style, "bpm": bpm, "seed": int(seed), "duration_ms": duration_ms,
            "bars": bars, "bar_ms": bar_ms_f, "step_ms": step_ms,
            "root_hz": plan["root_hz"], "scale": tuple(plan["scale"]), "scale_name": plan["scale_name"],
            "structure": list(plan["structure"]), "amb_kind": amb_kind, "extra": plan["extra"],
        },
    }
    return stems


def mix_stems(stems: dict, extra_parts=(), fade: bool = True, normalize: bool = True) -> AudioSegment:
    """Полный микс из дорожек одного бита (+ дополнительные слои extra_parts=[(seg, duck)])."""
    meta = stems["meta"]
    parts = [
        (stems["drums"], False),
        (stems["bass"], True),
        (stems["extra"], False),
        (stems["ambient"], False),
    ] + list(extra_parts)
    return combine(meta["style"], parts, stems["kick_times"], meta["duration_ms"], fade=fade, normalize=normalize)


def generate_beat(style: str, bpm: int, output_path: str, duration_sec: int = DEFAULT_LENGTH, seed: int = None):
    """Собирает уникальный бит (seed задаёт воспроизводимость) и пишет WAV точной длины."""
    if style not in KICK_POOLS:
        raise ValueError(f"Неизвестный стиль: {style}")
    if bpm <= 0:
        raise ValueError("BPM должен быть положительным")

    if seed is None:
        seed = random.randrange(2**31)
    generate_beat.last_seed = int(seed)

    stems = render_stems(style, bpm, duration_sec, seed)
    generate_beat.last_ambient = stems["meta"]["amb_kind"]
    track = mix_stems(stems)
    track.export(output_path, format="wav").close()  # закрыть файл (Windows)
    return output_path


generate_beat.last_seed = None
generate_beat.last_ambient = None


def loop_bars_for_bpm(bpm: int) -> int:
    """8 тактов, если луп не длиннее 24 с, иначе 4."""
    if bpm <= 0:
        return 4
    return 8 if (8 * 240 / bpm) <= 24 + 1e-9 else 4


def loop_length_samples(bpm: int, bars: int = None) -> int:
    """Точное число сэмплов на целое число тактов: bars * 4 * 60 * SR / bpm."""
    if bars is None:
        bars = loop_bars_for_bpm(bpm)
    return int(round(bars * 4 * 60 * SAMPLE_RATE / bpm))


def _trim_to_samples(seg: AudioSegment, n_samples: int) -> AudioSegment:
    seg = seg.set_frame_rate(SAMPLE_RATE).set_channels(1).set_sample_width(2)
    samples = array.array(seg.array_type, seg.get_array_of_samples())
    if len(samples) > n_samples:
        samples = samples[:n_samples]
    elif len(samples) < n_samples:
        samples.extend([0] * (n_samples - len(samples)))
    return AudioSegment(
        data=samples.tobytes(),
        sample_width=2,
        frame_rate=SAMPLE_RATE,
        channels=1,
    )


def _wrap_tail(seg: AudioSegment, loop_ms: float, wrap_ms: int) -> AudioSegment:
    """Накладывает хвост после точки лупа на начало, чтобы ревер, эмбиент и 808 не обрывались."""
    body = seg[:loop_ms]
    tail = seg[loop_ms:loop_ms + wrap_ms]
    if len(tail) <= 1:
        return body
    return body.overlay(tail.fade_out(len(tail)), position=0)


def _micro_loop_xfade(seg: AudioSegment, xfade_ms: int = 6) -> AudioSegment:
    """Короткий кроссфейд конца с началом: убирает щелчок на стыке, не смазывая долю."""
    x = min(int(xfade_ms), max(2, len(seg) // 16))
    if x < 2 or len(seg) <= x * 3:
        return seg
    seam = seg[-x:].fade_out(x).overlay(seg[:x].fade_in(x))
    return seg[:-x] + seam


def _match_loop_boundary(seg: AudioSegment, fade_ms: int = 12) -> AudioSegment:
    """Плавно подводит последний сэмпл к первому, не копируя атаку кика в конец лупа."""
    seg = seg.set_frame_rate(SAMPLE_RATE).set_channels(1).set_sample_width(2)
    samples = array.array(seg.array_type, seg.get_array_of_samples())
    n = len(samples)
    x = max(2, int(round(fade_ms * SAMPLE_RATE / 1000)))
    x = min(x, n // 8)
    delta = samples[0] - samples[-1]
    if delta == 0:
        return seg
    peak = 32767
    for i in range(x):
        t = (i + 1) / x
        w = 0.5 - 0.5 * math.cos(t * math.pi)
        v = int(round(samples[n - x + i] + delta * w))
        if v > peak:
            v = peak
        elif v < -peak:
            v = -peak
        samples[n - x + i] = v
    return AudioSegment(
        data=samples.tobytes(),
        sample_width=2,
        frame_rate=SAMPLE_RATE,
        channels=1,
    )


LOOP_REPEATS = (2, 3, 4, 5)
LOOP_MAX_SEC = 120  # потолок длины результата (Telegram спокойно принимает, стыки остаются точными)


def loop_unit_seconds(bpm: int, bars: int = None) -> float:
    bars = bars if bars is not None else loop_bars_for_bpm(bpm)
    return bars * 240 / bpm


def loop_repeat_choices(bpm: int, bars: int = None, max_sec: float = LOOP_MAX_SEC):
    """Доступные повторы 2..5, чтобы N * длина лупа не превышала max_sec.

    Сначала пробуем стандартное число тактов; если даже 2x не влезает — берём 4 такта
    (потом 2, 1), чтобы кнопки 2x/3x/4x/5x оставались, насколько возможно.
    Возвращает (bars, [n, ...]).
    """
    preferred = int(bars) if bars is not None else loop_bars_for_bpm(bpm)
    for candidate in (preferred, 4, 2, 1):
        if candidate <= 0:
            continue
        unit = loop_unit_seconds(bpm, candidate)
        if unit <= 0:
            continue
        choices = [n for n in LOOP_REPEATS if n * unit <= max_sec + 1e-9]
        if choices:
            return candidate, choices
    return max(1, preferred), [2]


def repeat_loop(seg: AudioSegment, repeats: int, fade_out_ms: int = FADE_OUT_MS) -> AudioSegment:
    """Склеивает бесшовный луп repeats раз. Точная длина N * samples; фейд только в самом конце."""
    n = int(repeats)
    if n < 1:
        raise ValueError("repeats должен быть >= 1")
    seg = seg.set_frame_rate(SAMPLE_RATE).set_channels(1).set_sample_width(2)
    unit_samples = len(seg.get_array_of_samples())
    out = seg
    for _ in range(n - 1):
        out += seg
    expected = unit_samples * n
    out = _trim_to_samples(out, expected)
    if fade_out_ms and len(out) > fade_out_ms:
        fade = min(int(fade_out_ms), max(20, len(out) // 8))
        # fade_out у pydub округляет к миллисекундам и может сдвинуть длину на несколько сэмплов
        out = _trim_to_samples(out.fade_out(fade), expected)
    return out.set_frame_rate(SAMPLE_RATE)


def _loop_layer_parts(layers, style, bpm, seed, bars, plan, bar_ms_f, step_ms, loop_ms):
    """Слои поверх лупа: [(AudioSegment, duck)]. Строятся по тому же плану (тональность, такты),
    что и сам луп; края слоя сглажены коротким фейдом, чтобы стык повторов не щёлкал."""
    if not layers:
        return []
    from audio.layers import render_layer  # локально: layers импортирует synth
    meta = {
        "style": style, "bpm": bpm, "seed": int(seed),
        "duration_ms": int(math.ceil(loop_ms)),
        "bars": bars, "bar_ms": bar_ms_f, "step_ms": step_ms,
        "root_hz": plan["root_hz"], "scale": tuple(plan["scale"]), "scale_name": plan["scale_name"],
        "structure": list(plan["structure"]), "amb_kind": None, "extra": plan.get("extra"),
    }
    parts = []
    for layer in layers:
        seg, duck = render_layer(layer["kind"], meta, int(layer["seed"]))
        seg = seg.fade_in(6).fade_out(10)
        parts.append((seg, duck))
    return parts


def generate_loop(style: str, bpm: int, output_path: str, seed: int, bars: int = None, layers=None):
    """Бесшовный луп того же бита (тот же seed): только секция main, целое число тактов,
    без intro/break и без fade in/out. layers=[{"kind","seed"}] — дорожки поверх лупа.

    Возвращает (output_path, bars). Длина ровно bars * 240 / bpm секунд (с точностью до сэмпла).
    """
    if style not in KICK_POOLS:
        raise ValueError(f"Неизвестный стиль: {style}")
    if bpm <= 0:
        raise ValueError("BPM должен быть положительным")

    bars = int(bars) if bars else loop_bars_for_bpm(bpm)
    seed = int(seed)
    generate_loop.last_seed = seed
    generate_loop.last_bars = bars
    rng = random.Random(seed)

    n_samples = loop_length_samples(bpm, bars)
    loop_ms = n_samples * 1000.0 / SAMPLE_RATE
    beat_ms = 60000 / bpm
    bar_ms_f = beat_ms * 4
    step_ms = beat_ms / 4
    wrap_ms = int(max(80, min(TAIL_MS, bar_ms_f)))

    # Тот же план, что у generate_beat с этим seed (структура переопределяется на сплошной main)
    plan = _make_plan(style, rng, bars, duration_sec=max(1, int(round(loop_ms / 1000))))
    plan["structure"] = ["main"] * bars

    ambient, amb_kind = render_ambient(
        int(math.ceil(loop_ms)) + wrap_ms,
        rng, plan["root_hz"], plan["scale"], style, plan["structure"], bar_ms_f, step_ms,
    )
    generate_loop.last_ambient = amb_kind
    ambient = _wrap_tail(ambient, loop_ms, wrap_ms)
    ambient = _micro_loop_xfade(ambient, xfade_ms=80)

    bar_stems = _render_bars_stems(style, plan, bars, bar_ms_f, step_ms, rng)
    drums = _wrap_tail(bar_stems["drums"], loop_ms, wrap_ms)
    extra = _wrap_tail(bar_stems["extra"], loop_ms, wrap_ms)
    bass = _wrap_tail(bar_stems["bass"], loop_ms, wrap_ms)
    # сайдчейн учитывает и удары «из соседнего повтора» — стык не проваливается
    kicks = list(bar_stems["kick_times"])
    kicks = kicks + [t - loop_ms for t in kicks if t > loop_ms - 400]

    total_ms = int(math.ceil(loop_ms)) + 20
    layer_parts = _loop_layer_parts(layers, style, bpm, seed, bars, plan, bar_ms_f, step_ms, loop_ms)
    track = combine(
        style,
        [(drums, False), (bass, True), (extra, False), (ambient, False)] + layer_parts,
        kicks, total_ms, fade=False, normalize=False,
    )
    # Без fade in/out. Сначала точная длина, нормализация, затем стык.
    track = _trim_to_samples(track, n_samples)
    track = effects.normalize(track, headroom=1.0)
    track = _match_loop_boundary(track, fade_ms=12)
    track.export(output_path, format="wav").close()  # закрыть файл (Windows)
    return output_path, bars


generate_loop.last_seed = None
generate_loop.last_bars = None
generate_loop.last_ambient = None


def generate_loop_repeats(style: str, bpm: int, output_path: str, seed: int,
                         repeats: int, bars: int = None, layers=None):
    """Бесшовный луп, повторённый N раз. Возвращает (path, bars, repeats)."""
    preferred = int(bars) if bars else None
    bars, choices = loop_repeat_choices(bpm, preferred)
    n = int(repeats)
    if n not in choices:
        raise ValueError(f"Недоступное число повторов: {n}")
    import tempfile as _tmp
    with _tmp.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        unit_path = os.path.join(tmp, "unit.wav")
        generate_loop(style, bpm, unit_path, seed, bars, layers=layers)
        unit = AudioSegment.from_wav(unit_path)
    out = repeat_loop(unit, n)
    out.export(output_path, format="wav").close()
    return output_path, bars, n
