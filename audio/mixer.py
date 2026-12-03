"""Пульт: микс двух битов и добавление дорожек. Всё воспроизводимо по seed — WAV хранить не нужно."""
import math
import random

from pydub import AudioSegment, effects

from audio.layers import LAYER_KINDS, LAYER_NAMES, render_layer
from audio.synth import (
    SAMPLE_RATE, combine, generate_beat, generate_loop, generate_loop_repeats,
    mix_stems, render_stems,
)

# Режимы микса: код -> (название кнопки, пояснение)
MIX_MODES = {
    "d": ("🥁 Ударные A + бас B", "ударные A, бас и атмосфера B (в тональности A)"),
    "x": ("🔀 Кроссфейд A → B", "A плавно переходит в B на том же BPM"),
    "o": ("🎹 A + фактура B", "бит A целиком, сверху верха ударных, фактура и атмосфера B (в тональности A)"),
}


def mix_title(title_a: str, title_b: str) -> str:
    return f"{title_a} × {title_b}"


def layer_title(base_title: str, layer_kinds) -> str:
    names = [LAYER_NAMES[k] for k in layer_kinds]
    return f"{base_title} + " + " + ".join(names)


def _stems_for(p: dict, bpm=None, key=None, duration=None, duration_ms=None):
    dur = duration if duration is not None else p["duration"]
    return render_stems(
        p["style"], int(bpm or p["bpm"]), int(math.ceil(float(dur))), int(p["seed"]),
        key=key, duration_ms=duration_ms,
    )


def mix_beats(a: dict, b: dict, mode: str, output_path: str, duration_ms: int = None):
    """Микс бита A с битом B. a/b: {style, bpm, duration, seed}. BPM и длина берутся у A.

    B пересобирается из своего seed в BPM A (и, где нужно, в тональности A).
    duration_ms — переопределить длину (для голоса поверх микса).
    """
    if mode not in MIX_MODES:
        raise ValueError(f"Неизвестный режим микса: {mode}")
    bpm = int(a["bpm"])
    A = _stems_for(a, duration_ms=duration_ms)
    meta = A["meta"]
    duration_ms = meta["duration_ms"]
    key = (meta["root_hz"], meta["scale"])

    if mode == "x":
        B = _stems_for(b, bpm=bpm, duration_ms=duration_ms)
        full_a = mix_stems(A)
        full_b = mix_stems(B)
        bar_ms = meta["bar_ms"]
        split_ms = int(round(max(1, meta["bars"] // 2) * bar_ms))
        xf = int(min(bar_ms, 2500, split_ms // 2))
        out = AudioSegment.silent(duration=duration_ms, frame_rate=SAMPLE_RATE).set_channels(1)
        out = out.overlay(full_a[:split_ms + xf].fade_out(xf))
        out = out.overlay(full_b[split_ms:].fade_in(xf), position=split_ms)
        out = effects.normalize(out, headroom=1.0)
    else:
        B = _stems_for(b, bpm=bpm, key=key, duration_ms=duration_ms)
        if mode == "d":
            parts = [(A["drums"], False), (B["bass"], True), (A["extra"], False), (B["ambient"], False)]
        else:
            parts = [
                (A["drums"], False), (A["bass"], True), (A["extra"], False), (A["ambient"], False),
                (B["ambient"], False), (B["extra"], False),
                (B["drums"].high_pass_filter(900) - 1, False),  # хэты/снейры/клэп B без кика и баса
            ]
        out = combine(a["style"], parts, A["kick_times"], duration_ms)
    out = out.set_frame_rate(SAMPLE_RATE)
    out.export(output_path, format="wav").close()  # закрыть файл (Windows)
    return output_path


def add_layers(base: dict, layers, output_path: str):
    """Бит base + список дорожек layers=[{"kind": ..., "seed": ...}, ...].

    Если base — луп (kind="loop", bars, repeats), дорожки ложатся на весь луп ×N, а не на исходный бит.
    """
    if base.get("kind") == "loop":
        generate_loop_repeats(
            base["style"], int(base["bpm"]), output_path, int(base["seed"]),
            int(base.get("repeats") or 1), base.get("bars"), layers=layers,
        )
        return output_path
    stems = _stems_for(base)
    extra_parts = [render_layer(l["kind"], stems["meta"], int(l["seed"])) for l in layers]
    out = mix_stems(stems, extra_parts=extra_parts)
    out.export(output_path, format="wav").close()  # закрыть файл (Windows)
    return output_path


def new_layer(kind: str, rng: random.Random = None) -> dict:
    if kind not in LAYER_KINDS:
        raise ValueError(f"Неизвестная дорожка: {kind}")
    rng = rng or random.Random()
    return {"kind": kind, "seed": rng.randrange(2**31)}


def render_recipe(track: dict, output_path: str):
    """Пересобирает WAV записи истории по её рецепту (seed/meta). Возвращает путь или None, если нельзя."""
    kind = track.get("kind") or "beat"
    meta = track.get("meta") or {}
    if kind == "beat":
        if track.get("seed") is None or not track.get("duration"):
            return None
        generate_beat(track["style"], int(track["bpm"]), output_path, int(track["duration"]), int(track["seed"]))
        return output_path
    if kind == "loop":
        if track.get("seed") is None:
            return None
        repeats = int(meta.get("repeats") or 1)
        bars = meta.get("bars")
        if repeats > 1:
            generate_loop_repeats(
                track["style"], int(track["bpm"]), output_path, int(track["seed"]), repeats, bars,
            )
        else:
            generate_loop(track["style"], int(track["bpm"]), output_path, int(track["seed"]), bars)
        return output_path
    if kind == "mix":
        if "a" not in meta or "b" not in meta or "mode" not in meta:
            return None
        return mix_beats(meta["a"], meta["b"], meta["mode"], output_path)
    if kind == "layer":
        if "base" not in meta or not meta.get("layers"):
            return None
        return add_layers(meta["base"], meta["layers"], output_path)
    return None
