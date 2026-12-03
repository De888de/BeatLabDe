"""Эффекты для голосовой записи: робот, бейбивойс, Тёмный властелин, автотюн.

Сдвиг высоты: ffmpeg asetrate + atempo (есть в Windows essentials; rubberband не нужен).
Металлические/искажающие окраски — numpy. Если ffmpeg недоступен, остаётся ресэмпл
(бейбивойс тогда ускоряется — это допустимо).
"""
import math
import os
import shutil
import subprocess
import tempfile

import numpy as np
from pydub import AudioSegment

from audio.synth import SAMPLE_RATE

# код в callback: mx_ef_<код>  (коротко, < 64 байт)
VOICE_FX = {
    "n": {"button": "Без эффекта", "title": None, "note": "без эффекта"},
    "r": {"button": "🤖 Медленный робот", "title": "Робот", "note": "медленный робот"},
    "b": {"button": "👶 Бейбивойс", "title": "Бейбивойс", "note": "бейбивойс"},
    "d": {"button": "😈 Тёмный властелин", "title": "Тёмный властелин", "note": "Тёмный властелин"},
    "a": {"button": "🎤 Автотюн (аля Шер)", "title": "Автотюн", "note": "автотюн аля Шер"},
}
FX_CODES = tuple(VOICE_FX)


def voice_title(base_title: str, code: str) -> str:
    suffix = VOICE_FX.get(code, {}).get("title")
    if suffix:
        return f"{base_title} + Голос ({suffix})"
    return f"{base_title} + Голос"


def _to_float(seg: AudioSegment) -> np.ndarray:
    return np.array(seg.set_channels(1).set_sample_width(2).get_array_of_samples(), dtype=np.float64)


def _from_float(x: np.ndarray, frame_rate: int = SAMPLE_RATE) -> AudioSegment:
    y = np.clip(np.nan_to_num(x), -32767, 32767).astype(np.int16)
    return AudioSegment(data=y.tobytes(), sample_width=2, frame_rate=frame_rate, channels=1)


def _ffmpeg() -> str:
    return shutil.which("ffmpeg") or "ffmpeg"


def _atempo_chain(factor: float) -> str:
    """atempo принимает только 0.5–2.0, длинные цепочки собираем из этих шагов."""
    parts = []
    f = float(factor)
    if f <= 0:
        raise ValueError("atempo factor must be positive")
    while f < 0.5 + 1e-12:
        parts.append("atempo=0.5")
        f /= 0.5
    while f > 2.0 + 1e-12:
        parts.append("atempo=2.0")
        f /= 2.0
    parts.append(f"atempo={f:.8f}")
    return ",".join(parts)


def _run_ffmpeg_af(seg: AudioSegment, af: str) -> AudioSegment:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        inp = os.path.join(tmp, "in.wav")
        out = os.path.join(tmp, "out.wav")
        seg.export(inp, format="wav").close()
        subprocess.run(
            [_ffmpeg(), "-y", "-loglevel", "error", "-i", inp, "-af", af, out],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        result = AudioSegment.from_wav(out)
    return result.set_channels(1).set_frame_rate(seg.frame_rate or SAMPLE_RATE).set_sample_width(2)


def _resample_linear(seg: AudioSegment, ratio: float) -> AudioSegment:
    """Пич и скорость вместе (как asetrate). ratio>1 — выше и короче."""
    x = _to_float(seg)
    n = max(16, int(round(len(x) / ratio)))
    idx = np.linspace(0, len(x) - 1, n)
    y = np.interp(idx, np.arange(len(x)), x)
    return _from_float(y, seg.frame_rate)


def pitch_shift(seg: AudioSegment, semitones: float, keep_duration: bool = True) -> AudioSegment:
    """Сдвиг на semitones. keep_duration: asetrate + atempo, иначе только скорость+высота."""
    if abs(semitones) < 0.05:
        return seg
    ratio = 2 ** (semitones / 12.0)
    sr = seg.frame_rate or SAMPLE_RATE
    af = f"asetrate={sr * ratio:.6f},aresample={sr}"
    if keep_duration:
        af += "," + _atempo_chain(1.0 / ratio)
    try:
        out = _run_ffmpeg_af(seg, af)
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        out = _resample_linear(seg, ratio)
        if keep_duration:
            # грубый OLA, если ffmpeg нет
            out = _time_stretch(out, 1.0 / ratio)
    return out


def change_tempo(seg: AudioSegment, tempo: float) -> AudioSegment:
    """tempo=0.8 — медленнее (длиннее), высота та же."""
    if abs(tempo - 1.0) < 0.01:
        return seg
    try:
        return _run_ffmpeg_af(seg, _atempo_chain(tempo))
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return _time_stretch(seg, 1.0 / tempo)


def _time_stretch(seg: AudioSegment, factor: float) -> AudioSegment:
    """Простой overlap-add. factor>1 — длиннее."""
    x = _to_float(seg)
    if factor <= 0 or abs(factor - 1) < 0.01:
        return seg
    win = 1024
    hop_in = 256
    hop_out = max(1, int(round(hop_in * factor)))
    window = np.hann(win)
    n_hops = max(1, (len(x) - win) // hop_in)
    out_len = n_hops * hop_out + win
    y = np.zeros(out_len)
    wsum = np.zeros(out_len)
    for i in range(n_hops):
        s = i * hop_in
        d = i * hop_out
        chunk = x[s:s + win]
        if len(chunk) < win:
            chunk = np.pad(chunk, (0, win - len(chunk)))
        y[d:d + win] += chunk * window
        wsum[d:d + win] += window
    y /= np.maximum(wsum, 1e-6)
    target = max(16, int(round(len(x) * factor)))
    if len(y) > target:
        y = y[:target]
    elif len(y) < target:
        y = np.pad(y, (0, target - len(y)))
    return _from_float(y, seg.frame_rate)


def ring_mod(seg: AudioSegment, hz: float, mix: float = 0.5) -> AudioSegment:
    x = _to_float(seg)
    t = np.arange(len(x)) / float(seg.frame_rate)
    y = x * np.sin(2 * math.pi * hz * t)
    return _from_float((1 - mix) * x + mix * y, seg.frame_rate)


def bitcrush(seg: AudioSegment, bits: int = 7, hold: int = 5) -> AudioSegment:
    x = _to_float(seg)
    step = float(2 ** (16 - int(bits)))
    y = np.round(x / step) * step
    if hold > 1:
        n = len(y)
        held = np.repeat(y[::hold], hold)[:n]
        if len(held) < n:
            held = np.pad(held, (0, n - len(held)), mode="edge")
        y = held
    return _from_float(y, seg.frame_rate)


def comb_feedforward(seg: AudioSegment, delay_ms: float, gain: float = 0.45) -> AudioSegment:
    x = _to_float(seg)
    d = max(1, int(round(seg.frame_rate * delay_ms / 1000.0)))
    y = x.copy()
    if d < len(y):
        y[d:] += gain * x[:-d]
    return _from_float(y, seg.frame_rate)


def distort(seg: AudioSegment, drive: float = 3.5) -> AudioSegment:
    x = _to_float(seg)
    peak = np.max(np.abs(x)) + 1e-9
    y = np.tanh(x / peak * drive) * peak
    return _from_float(y, seg.frame_rate)


def dark_reverb(seg: AudioSegment, tail_ms: int = 1600) -> AudioSegment:
    """Большое тёмное пространство: длинные отражения и эхо, верх срезан."""
    sr = seg.frame_rate
    out = seg + AudioSegment.silent(duration=tail_ms, frame_rate=sr)
    wet = seg.low_pass_filter(1600)
    for delay, gain in ((110, -9), (190, -12), (280, -14), (430, -17),
                        (640, -20), (880, -23), (1150, -26), (1450, -29)):
        if delay < len(out):
            out = out.overlay(wet + gain, position=delay)
    echo = (wet - 10).fade_out(min(800, len(wet)))
    out = out.overlay(echo, position=320)
    out = out.overlay(echo - 5, position=640)
    return out


def _fx_robot(seg: AudioSegment) -> AudioSegment:
    """Медленнее (~0.8x), чуть ниже, кольцевая модуляция, биткраш, расчёска — монотонный металл."""
    v = pitch_shift(seg, -3, keep_duration=True)
    v = change_tempo(v, 0.80)
    v = ring_mod(v, 42, mix=0.58)
    v = ring_mod(v, 86, mix=0.22)
    v = comb_feedforward(v, 9.0, gain=0.42)
    v = bitcrush(v, bits=7, hold=5)
    v = v.high_pass_filter(250).low_pass_filter(3800)
    return v


def _fx_baby(seg: AudioSegment) -> AudioSegment:
    """+7 полутонов с сохранением длины, яркий «бурундук»."""
    v = pitch_shift(seg, 7, keep_duration=True)
    bright = v.high_pass_filter(2200) - 5
    v = v.overlay(bright)
    v = v.high_pass_filter(140)
    v = v.overlay(v - 18, position=16)
    return v


def _fx_demon(seg: AudioSegment) -> AudioSegment:
    """−8 полутонов, октава вниз, дисторшн, тёмная реверберация — низкий рык."""
    low = pitch_shift(seg, -8, keep_duration=True)
    octave = pitch_shift(seg, -12, keep_duration=True).low_pass_filter(550) - 3
    growl = pitch_shift(seg, -17, keep_duration=True).low_pass_filter(280) - 7
    n = max(len(low), len(octave), len(growl))
    silent = AudioSegment.silent(duration=n, frame_rate=seg.frame_rate).set_channels(1)
    v = silent.overlay(low).overlay(octave).overlay(growl)
    v = distort(v, drive=3.8)
    v = v.low_pass_filter(4200).high_pass_filter(40)
    v = dark_reverb(v, tail_ms=1500)
    return v


def _yin_f0(frame, sr, fmin=65.0, fmax=800.0, threshold=0.12) -> float:
    """YIN (FFT-автокорреляция) — частота основного тона кадра, 0 если без голоса."""
    x = np.asarray(frame, dtype=np.float64)
    if x.size < 64 or np.max(np.abs(x)) < 80:
        return 0.0
    x = x - x.mean()
    n = len(x)
    tau_min = max(2, int(sr / fmax))
    tau_max = min(int(sr / fmin), n // 2 - 2)
    if tau_max <= tau_min + 2:
        return 0.0
    nfft = 1 << (2 * n - 1).bit_length()
    fx = np.fft.rfft(x, nfft)
    r = np.fft.irfft(fx * np.conj(fx), nfft)[:n]
    energy = np.cumsum(x * x)
    taus = np.arange(1, tau_max + 1)
    d = np.empty(tau_max + 1, dtype=np.float64)
    d[0] = 0.0
    d[1:] = energy[n - taus - 1] + energy[n - 1] - energy[taus - 1] - 2.0 * r[1:tau_max + 1]
    cum = np.cumsum(d)
    cmnd = np.ones_like(d)
    cmnd[1:] = d[1:] * taus / (cum[1:] + 1e-12)
    region = cmnd[tau_min:tau_max]
    below = np.where(region < threshold)[0]
    if below.size:
        tau = tau_min + int(below[0])
        while tau + 1 < tau_max and cmnd[tau + 1] < cmnd[tau]:
            tau += 1
    else:
        tau = tau_min + int(np.argmin(region))
        if cmnd[tau] > 0.4:
            return 0.0
    if 1 <= tau < len(cmnd) - 1:
        a, b, c = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
        den = a - 2 * b + c
        if abs(den) > 1e-12:
            tau = tau + (a - c) / (2 * den)
    if tau <= 0:
        return 0.0
    return float(sr / tau)


def _snap_hz(f0, root_hz=None, scale=None) -> float:
    """Ближайшая ступень лада (или хроматика). Без портаменто — мгновенный скачок."""
    if f0 <= 0:
        return 0.0
    if root_hz is None or scale is None:
        midi = 69 + 12 * math.log2(f0 / 440.0)
        return 440.0 * (2 ** ((round(midi) - 69) / 12.0))
    best, best_d = f0, 99.0
    for k in range(-3, 8):
        for deg in scale:
            freq = root_hz * (2 ** (k + deg / 12.0))
            if 60 <= freq <= 1400:
                d = abs(math.log2(freq / f0))
                if d < best_d:
                    best, best_d = freq, d
    return float(best)


def _psola(x, sr, f0, hop, target) -> np.ndarray:
    """TD-PSOLA: высота по target, длительность как у исходника. 0 в f0 — без голоса, копируем."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    marks = []
    t = 0.0
    while t < n - 1:
        i = min(int(t / hop), len(f0) - 1)
        f = f0[i]
        period = (sr / f) if f >= 60 else hop
        marks.append(int(round(t)))
        t += period
        if period < 2:
            break
    if not marks:
        return x.copy()
    marks = np.asarray(marks, dtype=np.int64)
    y = np.zeros(n + 8192, dtype=np.float64)
    t = 0.0
    safety = 0
    limit = n * 8 + 16
    while t < n - 1 and safety < limit:
        safety += 1
        i = min(int(t / hop), len(target) - 1)
        tf = target[i]
        f = f0[i]
        if f < 60 or tf < 60:
            t += hop
            continue
        am = int(marks[np.argmin(np.abs(marks - t))])
        half = int(max(16, round(sr / f)))
        a0, a1 = am - half, am + half
        grain = np.zeros(a1 - a0, dtype=np.float64)
        src0, src1 = max(0, a0), min(n, a1)
        grain[src0 - a0: src1 - a0] = x[src0:src1]
        grain *= np.hanning(len(grain))
        s0 = int(round(t)) - half
        d0 = max(0, s0)
        d1 = min(len(y), s0 + len(grain))
        g0 = d0 - s0
        if d1 > d0:
            y[d0:d1] += grain[g0:g0 + (d1 - d0)]
        step = sr / tf
        if step < 2:
            break
        t += step
    y = y[:n]
    voicemask = np.zeros(n, dtype=np.float64)
    for i, f in enumerate(f0):
        if f >= 60:
            a = i * hop
            voicemask[a:min(n, a + hop)] = 1.0
    kern = np.hanning(max(3, hop * 2 + 1))
    kern /= kern.sum()
    voicemask = np.convolve(voicemask, kern, mode="same")
    voicemask = np.clip(voicemask, 0.0, 1.0)
    return y * voicemask + x * (1.0 - voicemask)


def _fx_autotune(seg: AudioSegment, key=None) -> AudioSegment:
    """Жёсткий автотюн в стиле Cher «Believe»: детекция YIN, квантование в лад, PSOLA."""
    sr = int(seg.frame_rate or SAMPLE_RATE)
    x = _to_float(seg)
    hop = max(64, int(round(sr * 0.010)))
    win = max(hop * 2, int(round(sr * 0.046)))
    n = len(x)
    n_frames = max(1, int(math.ceil(n / hop)))
    pad = np.pad(x, (win // 2, win))
    f0 = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        start = i * hop
        frame = pad[start:start + win]
        if len(frame) < win:
            frame = np.pad(frame, (0, win - len(frame)))
        f0[i] = _yin_f0(frame, sr)
    root = scale = None
    if key and len(key) >= 2 and key[0] and key[1] is not None:
        root, scale = float(key[0]), tuple(key[1])
    target = np.array([_snap_hz(f, root, scale) for f in f0], dtype=np.float64)
    y = _psola(x, sr, f0, hop, target)
    return _from_float(y, sr)


def apply_voice_effect(seg: AudioSegment, code: str, key=None) -> AudioSegment:
    """Накладывает эффект. 'n' / неизвестный код — без изменений. Моно, 44.1 кГц.

    key=(root_hz, scale) — тональность бита для автотюна; иначе хроматика.
    """
    seg = seg.set_channels(1).set_frame_rate(SAMPLE_RATE).set_sample_width(2)
    if code == "r":
        seg = _fx_robot(seg)
    elif code == "b":
        seg = _fx_baby(seg)
    elif code == "d":
        seg = _fx_demon(seg)
    elif code == "a":
        seg = _fx_autotune(seg, key=key)
    if seg.max_dBFS > -1.0:
        seg = seg.apply_gain(-1.0 - seg.max_dBFS)
    return seg.set_channels(1).set_frame_rate(SAMPLE_RATE).set_sample_width(2)
