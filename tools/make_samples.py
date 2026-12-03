"""
Генератор ударных сэмплов Beat Lab De.

Синтезирует реалистичные one-shot'ы (кик с pitch-sweep и щелчком, снейр
из шума + тона, клэп, закрытый/открытый хэт, бас) и сохраняет их в WAV:

    audio/samples/<kit>/{kick,snare,clap,hat,ohat,bass}.wav

Сэмплы полностью синтезированы кодом (numpy), поэтому свободны от чужих
авторских прав. Запуск (нужен numpy, только для генерации, боту он не нужен):

    pip install numpy
    python tools/make_samples.py
"""
import os
import wave

import numpy as np

SR = 44100
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "audio", "samples")


def t_axis(sec):
    return np.arange(int(SR * sec)) / SR


def fft_filter(x, low=None, high=None, smooth=0.15):
    """Мягкий band-pass через FFT: оставляет частоты low..high (Гц)."""
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    mask = np.ones_like(f)
    if low:
        mask *= 1 / (1 + np.exp(-(f - low) / (low * smooth)))
    if high:
        mask *= 1 / (1 + np.exp((f - high) / (high * smooth)))
    return np.fft.irfft(spec * mask, len(x))


def finish(x, peak=0.95, fade_ms=4):
    """Нормализация по пику + короткий fade-out, чтобы не было щелчка в конце."""
    x = x - np.mean(x)
    n = int(SR * fade_ms / 1000)
    x[-n:] *= np.linspace(1, 0, n)
    return x / (np.max(np.abs(x)) + 1e-9) * peak


def kick(
    sec,
    f_start,
    f_end,
    sweep_decay,
    amp_decay,
    click=0.25,
    drive=2.2,
    punch_hz=100,
    punch_amt=0.55,
    punch_decay=0.05,
    sub_decay=None,
):
    """Жирный кик: длинный низкий саб, панч в low-mid (80–120 Гц), мягкий tanh, короткий щелчок."""
    t = t_axis(sec)
    # Тело: pitch-sweep вниз к f_end
    freq = f_end + (f_start - f_end) * np.exp(-t / sweep_decay)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    body = np.sin(phase) * np.exp(-t / amp_decay)

    # Отдельный саб на конечной высоте — держится дольше тела
    sub_d = amp_decay * 1.7 if sub_decay is None else sub_decay
    sub = np.sin(2 * np.pi * f_end * t) * np.exp(-t / sub_d)
    sub2 = np.sin(2 * np.pi * (f_end * 2) * t) * np.exp(-t / (sub_d * 0.55)) * 0.18

    # Панч 80–120 Гц: короткий тон с лёгким свипом вниз
    p_freq = punch_hz + punch_hz * 0.55 * np.exp(-t / 0.01)
    punch = np.sin(2 * np.pi * np.cumsum(p_freq) / SR) * np.exp(-t / punch_decay) * punch_amt

    # Короткий щелчок (шум + тонкий транзиент), чтобы атака не размылась
    rng = np.random.default_rng(1)
    c = fft_filter(rng.standard_normal(len(t)), low=1800, high=8000)
    c *= np.exp(-t / 0.0032) * click
    click_tone = np.sin(2 * np.pi * 2500 * t) * np.exp(-t / 0.0018) * (click * 0.35)

    # Мягкое насыщение: tanh даёт плотность, сухой саб оставляет низ круглым
    raw = body * 0.9 + sub * 0.85 + sub2 + punch + c + click_tone
    sat = np.tanh(raw * drive)
    out = 0.82 * sat + 0.18 * np.tanh(sub * 1.15)
    return finish(out, peak=0.97)


def snare(sec, tone_hz, tone_mix, noise_decay, noise_low=1200):
    t = t_axis(sec)
    rng = np.random.default_rng(2)
    noise = fft_filter(rng.standard_normal(len(t)), low=noise_low, high=11000)
    noise *= np.exp(-t / noise_decay)
    freq = tone_hz * (1 + 0.6 * np.exp(-t / 0.012))
    tone = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-t / 0.07)
    tone2 = np.sin(2 * np.pi * np.cumsum(freq * 1.5) / SR) * np.exp(-t / 0.05) * 0.4
    return finish(np.tanh(1.8 * (noise * (1 - tone_mix) * 1.4 + (tone + tone2) * tone_mix)))


def clap(sec=0.4, tail=0.12):
    t = t_axis(sec)
    rng = np.random.default_rng(3)
    noise = fft_filter(rng.standard_normal(len(t)), low=900, high=6500)
    env = np.zeros_like(t)
    for start in (0.0, 0.011, 0.023):  # три быстрых «хлопка»
        m = t >= start
        env[m] += np.exp(-(t[m] - start) / 0.006)
    m = t >= 0.034
    env[m] += 1.2 * np.exp(-(t[m] - 0.034) / tail)
    return finish(np.tanh(1.5 * noise * env))


def hat(sec, decay, low=7000):
    t = t_axis(sec)
    rng = np.random.default_rng(4)
    noise = rng.standard_normal(len(t))
    # «металлическая» часть: несколько негармоничных прямоугольных осцилляторов
    metal = sum(np.sign(np.sin(2 * np.pi * f * t)) for f in (205, 304, 369, 522, 540, 800))
    x = fft_filter(noise * 0.8 + metal * 0.12, low=low, high=16000)
    return finish(x * np.exp(-t / decay))


def bass(sec, freq, decay, saw_mix=0.25):
    t = t_axis(sec)
    sine = np.sin(2 * np.pi * freq * t)
    saw = 2 * ((freq * t) % 1) - 1
    saw = fft_filter(saw, high=freq * 6)
    env = np.minimum(t / 0.004, 1) * np.exp(-t / decay)
    return finish(np.tanh(1.5 * (sine * (1 - saw_mix) + saw * saw_mix) * env), peak=0.9)


KITS = {
    # жёсткий клубный кик, короткие сухие хэты, ритмичный сабовый бас
    "techno": {
        # панчевый: быстрый свип, яркий low-mid, короткий щелчок, плотный саб
        "kick": lambda: kick(
            0.58, 185, 48, 0.015, 0.22,
            click=0.32, drive=2.5, punch_hz=118, punch_amt=0.72, punch_decay=0.038, sub_decay=0.28,
        ),
        "snare": lambda: snare(0.30, 200, 0.35, 0.07, 1500),
        "clap": lambda: clap(0.35, 0.09),
        "hat": lambda: hat(0.07, 0.014),
        "ohat": lambda: hat(0.35, 0.09),
        "bass": lambda: bass(0.35, 55, 0.12, 0.35),
    },
    # длинный «808»-кик, хрусткий снейр, мягкие хэты, протяжный 808-бас
    "hip-hop": {
        # самый глубокий и бумы: саб ~43 Гц, длинный хвост, мягкий щелчок
        "kick": lambda: kick(
            0.95, 125, 43, 0.045, 0.42,
            click=0.14, drive=2.0, punch_hz=82, punch_amt=0.48, punch_decay=0.06, sub_decay=0.58,
        ),
        "snare": lambda: snare(0.40, 185, 0.45, 0.11, 1000),
        "clap": lambda: clap(0.40, 0.14),
        "hat": lambda: hat(0.09, 0.018, low=6000),
        "ohat": lambda: hat(0.40, 0.12, low=6000),
        "bass": lambda: bass(0.70, 48, 0.35, 0.1),
    },
    # круглый «four on the floor» кик, клэп, открытый хэт на офбите
    "house": {
        # круглый four-on-the-floor: саб ~50 Гц, мягкий панч, без острого щелчка
        "kick": lambda: kick(
            0.58, 155, 50, 0.024, 0.24,
            click=0.20, drive=2.15, punch_hz=100, punch_amt=0.62, punch_decay=0.05, sub_decay=0.34,
        ),
        "snare": lambda: snare(0.30, 210, 0.4, 0.08, 1300),
        "clap": lambda: clap(0.40, 0.11),
        "hat": lambda: hat(0.07, 0.015, low=7500),
        "ohat": lambda: hat(0.30, 0.075, low=7500),
        "bass": lambda: bass(0.30, 55, 0.10, 0.3),
    },
}


def write_wav(path, x):
    data = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())


def main():
    for kit, sounds in KITS.items():
        kit_dir = os.path.join(OUT_DIR, kit)
        os.makedirs(kit_dir, exist_ok=True)
        for name, make in sounds.items():
            path = os.path.join(kit_dir, f"{name}.wav")
            write_wav(path, make())
            print("saved", os.path.normpath(path))


if __name__ == "__main__":
    main()
