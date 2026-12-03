"""
Тесты пульта (без Telegram): дорожки, микс, новые дорожки, миграция БД, имитация обработчиков.
Запуск из корня проекта:  python tools/test_mixer.py
"""
import asyncio
import os
import sqlite3
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402
import pydub.effects as pydub_effects  # noqa: E402
from pydub import AudioSegment  # noqa: E402

import db  # noqa: E402
from audio.convert import wav_to_ogg  # noqa: E402
from audio.layers import LAYER_KINDS, render_layer  # noqa: E402
from audio.mixer import MIX_MODES, add_layers, mix_beats, new_layer, render_recipe  # noqa: E402
from audio.synth import (  # noqa: E402
    duck_to_kicks, generate_beat, render_stems,
)
from audio.voice import (  # noqa: E402
    VoiceError, duck_envelope, load_voice, mix_voice, plan_total_sec, process_voice,
)

failed = 0


def check(ok, label, detail=""):
    global failed
    if not ok:
        failed += 1
    print(f"{'OK  ' if ok else 'FAIL'} {label} {detail}".rstrip())
    return ok


def arr(seg):
    return np.array(seg.get_array_of_samples(), dtype=np.float64)


def corr(a, b):
    x, y = arr(a), arr(b)
    n = min(len(x), len(y))
    x, y = x[:n] - x[:n].mean(), y[:n] - y[:n].mean()
    return float(np.dot(x, y) / ((np.linalg.norm(x) * np.linalg.norm(y)) + 1e-12))


def residual(seg, ref):
    """Доля энергии seg, которой нет в ref (после подбора масштаба): 0 — одинаково."""
    x, y = arr(seg), arr(ref)
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    k = float(np.dot(x, y) / (np.dot(y, y) + 1e-12))
    return float(np.linalg.norm(x - k * y) / (np.linalg.norm(x) + 1e-12))


# Следим за пиком ПЕРЕД нормализацией (клиппинг при сведении)
_pre_peaks = []
_orig_norm = pydub_effects.normalize


def _spy_normalize(seg, headroom=0.1):
    _pre_peaks.append(int(np.abs(arr(seg)).max()))
    return _orig_norm(seg, headroom=headroom)


pydub_effects.normalize = _spy_normalize


def audio_ok(seg, expect_ms, label):
    peak = seg.max / seg.max_possible_amplitude
    ok = abs(len(seg) - expect_ms) <= 1 and 0.3 < peak < 1.0 and seg.max < 32767
    check(ok, label, f"len {len(seg)} ms (expect {expect_ms}), peak {peak:.2f}")
    return ok


def test_stems(tmp):
    print("\n== Дорожки (stems) ==")
    for style, bpm, sec in (("techno", 128, 8), ("hip-hop", 90, 16), ("house", 124, 30)):
        st = render_stems(style, bpm, sec, seed=31337)
        lens_ok = all(len(st[k]) == sec * 1000 for k in ("drums", "bass", "extra", "ambient"))
        check(lens_ok, f"stems length {style} {bpm} {sec}s")
        check(st["drums"].max > 0 and st["ambient"].max > 0, f"stems drums/ambient not silent {style}")
        check(len(st["kick_times"]) > 0, f"kick_times present {style}", f"({len(st['kick_times'])})")
        # Сумма дорожек ~ полный микс (с сайдчейном баса)
        wav = os.path.join(tmp, f"full_{style}.wav")
        generate_beat(style, bpm, wav, sec, seed=31337)
        full = AudioSegment.from_wav(wav)
        manual = (
            arr(st["drums"]) + arr(duck_to_kicks(st["bass"], st["kick_times"], style))
            + arr(st["extra"]) + arr(st["ambient"])
        )
        # без краёв: в полном миксе есть финальный фейд-аут
        n = len(manual)
        lo, hi = int(n * 0.2), int(n * 0.8)
        x = manual[lo:hi] - manual[lo:hi].mean()
        y = arr(full)[:n][lo:hi]
        y = y - y.mean()
        c = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
        check(c > 0.995, f"sum of stems ~ full mix {style}", f"corr {c:.5f}")
        # воспроизводимость по seed
        wav2 = os.path.join(tmp, f"full2_{style}.wav")
        generate_beat(style, bpm, wav2, sec, seed=31337)
        check(corr(full, AudioSegment.from_wav(wav2)) > 0.9999, f"same seed same beat {style}")


def test_mix_and_layers(tmp):
    print("\n== Микс ==")
    pairs = (
        (dict(style="house", bpm=124, duration=16, seed=11), dict(style="hip-hop", bpm=90, duration=8, seed=22)),
        (dict(style="techno", bpm=128, duration=8, seed=33), dict(style="house", bpm=118, duration=30, seed=44)),
        (dict(style="hip-hop", bpm=100, duration=30, seed=55), dict(style="techno", bpm=140, duration=16, seed=66)),
    )
    for a, b in pairs:
        wav_a = os.path.join(tmp, "a.wav")
        generate_beat(a["style"], a["bpm"], wav_a, a["duration"], a["seed"])
        seg_a = AudioSegment.from_wav(wav_a)
        for mode in MIX_MODES:
            out = os.path.join(tmp, f"mix_{mode}.wav")
            mix_beats(a, b, mode, out)
            seg = AudioSegment.from_wav(out)
            label = f"mix {mode} {a['style']}({a['duration']}s)×{b['style']}"
            if audio_ok(seg, a["duration"] * 1000, label):
                r = residual(seg, seg_a)
                check(r > 0.05, f"  differs from A {label}", f"residual {r:.3f}")
        # воспроизводимость микса
        o1, o2 = os.path.join(tmp, "m1.wav"), os.path.join(tmp, "m2.wav")
        mix_beats(a, b, "d", o1)
        mix_beats(a, b, "d", o2)
        check(corr(AudioSegment.from_wav(o1), AudioSegment.from_wav(o2)) > 0.9999, "mix reproducible")

    print("\n== Новая дорожка ==")
    base = dict(style="house", bpm=124, duration=16, seed=11)
    wav_a = os.path.join(tmp, "a.wav")
    generate_beat(base["style"], base["bpm"], wav_a, base["duration"], base["seed"])
    seg_a = AudioSegment.from_wav(wav_a)
    for style, bpm, sec in (("techno", 128, 8), ("hip-hop", 90, 30), ("house", 124, 16)):
        b2 = dict(style=style, bpm=bpm, duration=sec, seed=77)
        wav_b = os.path.join(tmp, "b.wav")
        generate_beat(style, bpm, wav_b, sec, 77)
        seg_b = AudioSegment.from_wav(wav_b)
        for kind in LAYER_KINDS:
            out = os.path.join(tmp, f"layer_{kind}.wav")
            add_layers(b2, [new_layer(kind)], out)
            seg = AudioSegment.from_wav(out)
            if audio_ok(seg, sec * 1000, f"layer {kind:5} {style} {sec}s"):
                r = residual(seg, seg_b)
                check(r > 0.02, f"  layer adds audible content {kind}", f"residual {r:.3f}")
    # стек из трёх слоёв и воспроизводимость
    layers = [new_layer("pad"), new_layer("arp"), new_layer("perc")]
    o1, o2 = os.path.join(tmp, "l1.wav"), os.path.join(tmp, "l2.wav")
    add_layers(base, layers, o1)
    add_layers(base, layers, o2)
    seg1 = AudioSegment.from_wav(o1)
    audio_ok(seg1, base["duration"] * 1000, "stacked pad+arp+perc")
    check(corr(seg1, AudioSegment.from_wav(o2)) > 0.9999, "layers reproducible from recipe")
    meta = render_stems(base["style"], base["bpm"], base["duration"], base["seed"])["meta"]
    for kind in LAYER_KINDS:
        seg, _duck = render_layer(kind, meta, 5)
        check(len(seg) == meta["duration_ms"] and abs(seg.max_dBFS) < 40, f"layer stem {kind} length/level")

    # рецепты истории (пересборка из seed/meta)
    print("\n== Рецепты (пересборка без файла) ==")
    rows = [
        dict(kind="beat", style="house", bpm=124, duration=8, seed=5, meta={}),
        dict(kind="loop", style="house", bpm=124, duration=15, seed=5, meta={"bars": 8}),
        dict(kind="mix", style="house", bpm=124, duration=8, seed=None,
             meta={"mode": "o", "a": dict(style="house", bpm=124, duration=8, seed=5),
                   "b": dict(style="techno", bpm=130, duration=8, seed=6)}),
        dict(kind="layer", style="house", bpm=124, duration=8, seed=5,
             meta={"base": dict(style="house", bpm=124, duration=8, seed=5),
                   "layers": [dict(kind="pad", seed=1), dict(kind="amb", seed=2)]}),
    ]
    for row in rows:
        out = os.path.join(tmp, f"recipe_{row['kind']}.wav")
        res = render_recipe(row, out)
        seg = AudioSegment.from_wav(out) if res else None
        check(bool(res) and seg.max > 0, f"recipe {row['kind']}", f"{len(seg) if seg else 0} ms")
    check(render_recipe(dict(kind="beat", style="house", bpm=124, duration=8, seed=None, meta={}),
                        os.path.join(tmp, "x.wav")) is None, "recipe without seed -> None")


# ---------- БД ----------

OLD_SCHEMA = """
CREATE TABLE users (tg_id INTEGER PRIMARY KEY, username TEXT, is_subscribed INTEGER DEFAULT 0,
    subscription_until TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE tracks (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, style TEXT, bpm INTEGER,
    file_path TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE daily_counts (user_id INTEGER, date TEXT, count INTEGER DEFAULT 0, PRIMARY KEY (user_id, date));
"""


async def test_db_migration(tmp):
    print("\n== Миграция БД (старая схема) ==")
    path = os.path.join(tmp, "old.db")
    con = sqlite3.connect(path)
    con.executescript(OLD_SCHEMA)
    con.execute("INSERT INTO users (tg_id, username) VALUES (7, 'oldie')")
    con.execute("INSERT INTO tracks (user_id, style, bpm, file_path) VALUES (7, 'techno', 128, 'tracks/old1.ogg')")
    con.execute("INSERT INTO tracks (user_id, style, bpm, file_path) VALUES (7, 'house', 124, 'tracks/old2.ogg')")
    con.commit()
    cols_before = {r[1] for r in con.execute("PRAGMA table_info(tracks)")}
    con.close()
    db.DB_PATH = path
    await db.init_db()
    await db.init_db()  # повторный запуск безопасен
    con = sqlite3.connect(path)
    cols = {r[1] for r in con.execute("PRAGMA table_info(tracks)")}
    user_cols = {r[1] for r in con.execute("PRAGMA table_info(users)")}
    count = con.execute("SELECT COUNT(*) FROM tracks").fetchone()[0]
    used = con.execute("SELECT mixer_free_used FROM users WHERE tg_id=7").fetchone()
    con.close()
    new_cols = {"title", "seed", "duration", "kind", "parent_id", "meta"}
    check(not (new_cols & cols_before) and new_cols <= cols, "ALTER TABLE added columns", str(sorted(new_cols)))
    check("mixer_free_used" in user_cols and used == (0,), "ALTER TABLE users added mixer_free_used=0 for old users")
    check(count == 2, "old rows preserved", f"{count} rows")
    old = await db.get_track(1, 7)
    check(old and old["kind"] == "beat" and old["seed"] is None and old["title"] == "Трек #1"
          and old["file_path"] == "tracks/old1.ogg", "old row readable with defaults", str(old and old["title"]))
    check(await db.get_track(1, 8) is None, "ownership: other user cannot read track")
    # старый вызов save_track (позиционный) по-прежнему работает
    new_id = await db.save_track(7, "techno", 130, "tracks/new.ogg")
    check(new_id == 3, "legacy save_track signature works", f"id {new_id}")
    check(len(await db.get_user_tracks(7)) == 3, "legacy get_user_tracks works")
    # свежая БД с нуля
    db.DB_PATH = os.path.join(tmp, "fresh.db")
    await db.init_db()
    tid = await db.save_track(1, "house", 124, "tracks/f.ogg", title="T", seed=5, duration=8,
                              kind="layer", parent_id=None, meta={"a": 1})
    t = await db.get_track(tid, 1)
    check(t["meta"] == {"a": 1} and t["kind"] == "layer" and t["seed"] == 5, "fresh DB save/get with meta")


async def test_mixer_access(tmp):
    print("\n== Доступ к пульту (попытка, Pass, админ) ==")
    db.DB_PATH = os.path.join(tmp, "access.db")
    await db.init_db()
    F, P, A = 10, 20, 30
    await db.get_or_create_user(F, "free")
    await db.get_or_create_user(P, "pass")
    await db.get_or_create_user(A, "admin")
    check(await db.mixer_access(F) == "trial", "new free user has trial")
    check(await db.reserve_mixer_trial(F) and not await db.reserve_mixer_trial(F),
          "reserve is atomic: second claim fails")
    check(await db.mixer_access(F) == "locked", "reserved trial -> locked")
    await db.release_mixer_trial(F)
    check(await db.mixer_access(F) == "trial" and await db.reserve_mixer_trial(F),
          "release restores the trial")
    await db.release_mixer_trial(F)

    await db.activate_subscription(P)
    check(await db.mixer_access(P) == "pass", "active Pass -> pass")
    check(await db.reserve_mixer_trial(P) and await db.reserve_mixer_trial(P),
          "Pass can reserve many times without consuming trial")
    check(await db.mixer_access(P) == "pass", "Pass reserve does not set mixer_free_used")
    # истёкший Pass: снова trial, если попытка не использована
    import sqlite3 as _sql
    con = _sql.connect(db.DB_PATH)
    con.execute("UPDATE users SET subscription_until='2000-01-01T00:00:00' WHERE tg_id=?", (P,))
    con.commit(); con.close()
    check(not await db.has_active_pass(P) and await db.mixer_access(P) == "trial",
          "expired Pass without used trial -> trial")

    db.ADMIN_IDS.add(A)
    check(await db.mixer_access(A) == "admin", "admin access")
    check(await db.reserve_mixer_trial(A) and await db.reserve_mixer_trial(A), "admin reserve always ok")
    con = _sql.connect(db.DB_PATH)
    used = con.execute("SELECT mixer_free_used FROM users WHERE tg_id=?", (A,)).fetchone()[0]
    con.close()
    check(not used, "admin reserve does not set mixer_free_used")
    db.ADMIN_IDS.discard(A)
    check(await db.mixer_access(A) == "trial", "removing admin without used trial -> trial")


async def test_db_listing(tmp):
    print("\n== История: пагинация, mixable, удаление ==")
    db.DB_PATH = os.path.join(tmp, "list.db")
    await db.init_db()
    files = []
    for i in range(12):
        f = os.path.join(tmp, f"t{i}.ogg")
        open(f, "wb").write(b"x")
        files.append(f)
        await db.save_track(5, "house", 120 + i, f, title=f"T{i}", seed=100 + i, duration=8,
                            kind="beat" if i % 4 else "loop")
    await db.save_track(6, "techno", 130, "x.ogg", title="Other", seed=1, duration=8)
    check(await db.count_tracks(5) == 12 and await db.count_tracks(6) == 1, "count per user")
    p1 = await db.list_tracks(5, 5, 0)
    p3 = await db.list_tracks(5, 5, 10)
    check([t["title"] for t in p1] == ["T11", "T10", "T9", "T8", "T7"], "newest first page 1")
    check([t["title"] for t in p3] == ["T1", "T0"], "last page has 2")
    mixable = await db.list_mixable(5, exclude_id=12, limit=50)
    check(all(t["kind"] == "beat" and t["id"] != 12 for t in mixable) and len(mixable) == 8,
          "list_mixable only beats, excludes selected", f"{len(mixable)}")
    check(not await db.delete_track(13, 5), "cannot delete someone else's track")
    check(await db.delete_track(2, 5) and not os.path.exists(files[1]), "delete removes row and file")
    check(await db.get_track(2, 5) is None, "deleted row gone")


# ---------- Имитация обработчиков ----------

class FakeMessage:
    def __init__(self, text="screen"):
        self.text = text
        self.log = []

    async def edit_text(self, text, reply_markup=None, parse_mode=None):
        self.log.append(("edit", text, reply_markup))

    async def answer(self, text, reply_markup=None, parse_mode=None):
        self.log.append(("answer", text, reply_markup))

    async def answer_audio(self, audio=None, title=None, duration=None, performer=None,
                           caption=None, parse_mode=None, reply_markup=None):
        self.log.append(("audio", dict(title=title, duration=duration, performer=performer, caption=caption), reply_markup))


class FakeCallback:
    def __init__(self, data, user_id, audio_message=False):
        self.data = data
        self.from_user = SimpleNamespace(id=user_id, username=f"u{user_id}")
        self.message = FakeMessage(text=None if audio_message else "screen")
        self.alerts = []
        self.answers = []

    async def answer(self, text=None, show_alert=False):
        self.answers.append(text)
        if show_alert:
            self.alerts.append(text)


def all_callback_data(markup):
    return [b.callback_data for row in markup.inline_keyboard for b in row]


async def run(handler, data, user_id, audio_message=False):
    cb = FakeCallback(data, user_id, audio_message)
    await handler(cb)
    return cb


# --- 🎤 Голос ---

def synth_voice(seconds, f0=170.0, rumble=False):
    """Синтетическая «речь»: слоги с гармониками и огибающей, паузы между ними."""
    from pydub.generators import Sine
    out = AudioSegment.silent(duration=0, frame_rate=44100)
    k = 0
    while len(out) < seconds * 1000:
        f = f0 * (1 + 0.12 * ((k * 7) % 5 - 2) / 2)
        syl = Sine(f).to_audio_segment(duration=320, volume=-10)
        for h, g in ((2, -18), (3, -24), (4, -30)):
            syl = syl.overlay(Sine(f * h).to_audio_segment(duration=320, volume=g))
        if rumble:
            syl = syl.overlay(Sine(40).to_audio_segment(duration=320, volume=-8))
        out += syl.fade_in(25).fade_out(70) + AudioSegment.silent(duration=110, frame_rate=44100)
        k += 1
    return out[: int(seconds * 1000)].set_channels(1)


def band_power(seg, freq, width=6.0):
    x = arr(seg)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / seg.frame_rate)
    return float(spec[(freqs > freq - width) & (freqs < freq + width)].sum()) + 1e-9


def test_voice_audio(tmp):
    print("\n== Голос: обработка и сведение ==")
    from pydub.generators import Sine

    ogg = os.path.join(tmp, "voice.ogg")           # как голосовое Telegram: OGG/Opus
    synth_voice(4).export(ogg, format="ogg", codec="libopus")
    v = load_voice(ogg)
    check(v.channels == 1 and v.frame_rate == 44100 and abs(len(v) - 4000) < 120, "ogg/opus voice decoded via ffmpeg", f"{len(v)} ms")

    # фильтр 80 Гц убирает гул
    rum = synth_voice(3, rumble=True)
    pr = process_voice(rum, reverb=False)
    before = band_power(rum, 40) / band_power(rum, 170)
    after = band_power(pr, 40) / band_power(pr, 170)
    check(after < before * 0.4, "high-pass ~80 Hz reduces 40 Hz rumble", f"{10 * np.log10(after / before):.1f} dB")
    check(abs(pr.max / 32768 - 0.5) < 0.02, "processed voice peak at ~0.5 FS", f"{pr.max / 32768:.2f}")

    # сайдчейн: бит проседает под голосом на несколько дБ
    beat = Sine(220).to_audio_segment(duration=5000, volume=-12).set_channels(1)
    voice = AudioSegment.silent(duration=2000, frame_rate=44100) + Sine(300).to_audio_segment(duration=1500, volume=-10) \
        + AudioSegment.silent(duration=1500, frame_rate=44100)
    voice = voice.set_channels(1)
    ducked = duck_envelope(beat, voice)
    in_voice = ducked[2600:3400].dBFS - beat[2600:3400].dBFS
    out_voice = ducked[500:1500].dBFS - beat[500:1500].dBFS
    check(-8 < in_voice < -3.5 and abs(out_voice) < 0.3 and len(ducked) == len(beat),
          "beat ducks under voice, untouched elsewhere", f"under {in_voice:.1f} dB, outside {out_voice:.1f} dB")

    base = {"style": "hip-hop", "bpm": 90, "duration": 8, "seed": 4242}
    # короткий голос: длина бита сохраняется
    out = os.path.join(tmp, "vm_short.wav")
    info = mix_voice(base, ogg, out)
    seg = AudioSegment.from_wav(out)
    audio_ok(seg, 8000, "voice mix short voice keeps beat length (8 s)")
    check(not info["extended"] and not info["trimmed"], "short voice: not extended/trimmed", str(info))
    gen = os.path.join(tmp, "vbeat.wav")
    generate_beat("hip-hop", 90, gen, 8, 4242)
    r = residual(seg, AudioSegment.from_wav(gen))
    check(r > 0.4, "voice is clearly present in the mix", f"residual vs beat {r:.2f}")
    # голос стартует с первого такта: в первые 600 мс уже есть голос (голос ≥ бит)
    head = seg[:600]
    check(head.dBFS > seg.dBFS - 14, "voice starts at bar 1", f"head {head.dBFS:.1f} vs mix {seg.dBFS:.1f} dBFS")

    # воспроизводимость: тот же голос и бит -> тот же результат
    out2 = os.path.join(tmp, "vm_short2.wav")
    mix_voice(base, ogg, out2)
    check(residual(AudioSegment.from_wav(out2), seg) < 0.001, "voice mix is reproducible")

    # длинный голос: бит продлевается до голоса + 1 такт
    wav_long = os.path.join(tmp, "long.wav")
    synth_voice(20).export(wav_long, format="wav")
    out = os.path.join(tmp, "vm_long.wav")
    info = mix_voice(base, wav_long, out)
    seg = AudioSegment.from_wav(out)
    bar_ms = 4 * 60000 / 90
    expect = plan_total_sec(info["voice_ms"], 8, 90)
    audio_ok(seg, expect * 1000, f"voice mix long voice extends beat to {expect} s")
    check(info["extended"] and expect * 1000 - info["voice_ms"] >= bar_ms - 1000, "long voice: +1 bar after voice", str(info))
    tail = seg[-int(bar_ms * 0.8):-700]
    check(tail.dBFS > -45, "beat keeps playing for the last bar", f"{tail.dBFS:.1f} dBFS")

    # потолок 60 с: 55-секундный голос на медленном бите — бит продлён, голос при необходимости обрезан
    wav55 = os.path.join(tmp, "v55.wav")
    synth_voice(54.5).export(wav55, format="wav")
    slow = {"style": "house", "bpm": 40, "duration": 8, "seed": 5}
    out = os.path.join(tmp, "vm_cap.wav")
    info = mix_voice(slow, wav55, out)
    seg = AudioSegment.from_wav(out)
    audio_ok(seg, 60000, "voice mix capped at 60 s (slow 40 BPM, ~55 s voice)")
    check(info["total_sec"] == 60 and info["trimmed"], "voice trimmed to leave 1 bar", str(info))

    # некорректные записи
    for label, voice_seg in (
        ("too short (0.3 s)", synth_voice(0.3)),
        ("silence", AudioSegment.silent(duration=3000, frame_rate=44100)),
        ("too long (70 s)", synth_voice(70)),
    ):
        path = os.path.join(tmp, "bad.wav")
        voice_seg.export(path, format="wav")
        try:
            mix_voice(base, path, os.path.join(tmp, "bad_out.wav"))
            check(False, f"rejects {label}")
        except VoiceError as e:
            check(True, f"rejects {label}", str(e))
    junk = os.path.join(tmp, "junk.ogg")
    with open(junk, "wb") as f:
        f.write(b"not audio at all" * 50)
    try:
        mix_voice(base, junk, os.path.join(tmp, "bad_out.wav"))
        check(False, "rejects corrupt file")
    except VoiceError as e:
        check(True, "rejects corrupt file", str(e))

    # голос на бит с дорожками
    layered = dict(base, layers=[new_layer("pad"), new_layer("arp")])
    out = os.path.join(tmp, "vm_layers.wav")
    mix_voice(layered, ogg, out)
    audio_ok(AudioSegment.from_wav(out), 8000, "voice over beat with layers")


async def test_handlers(tmp):
    print("\n== Имитация обработчиков (aiogram-колбэки с заглушками) ==")
    from handlers import mixer as mx

    cwd = os.getcwd()
    work = os.path.join(tmp, "work")
    os.makedirs(work)
    os.chdir(work)
    try:
        db.DB_PATH = os.path.join(work, "flow.db")
        await db.init_db()
        U, OTHER = 111, 222

        # два бита пользователя, один бит чужого — как после обычной генерации
        ids = []
        for style, bpm, sec, seed, title in (
            ("house", 124, 8, 1001, "Тихая ночь"), ("techno", 128, 8, 1002, "Стальной ритм"),
        ):
            os.makedirs("tracks", exist_ok=True)
            path = f"tracks/{U}_{title}_{seed}.ogg"
            wav = os.path.join(work, "t.wav")
            generate_beat(style, bpm, wav, sec, seed)
            wav_to_ogg(wav, path, title, seed=seed)
            ids.append(await db.save_track(U, style, bpm, path, title=title, seed=seed, duration=sec, kind="beat"))
        other_id = await db.save_track(OTHER, "house", 120, "tracks/other.ogg", title="Чужой", seed=9, duration=8)
        a_id, b_id = ids

        # список
        cb = await run(mx.mixer_list, "mx_l_0", U)
        kind, text, markup = cb.message.log[-1]
        datas = all_callback_data(markup)
        check(kind == "edit" and "Пульт" in text and f"mx_o_{a_id}" in datas and f"mx_o_{other_id}" not in datas,
              "list shows only own tracks (edit_text on screen)")
        labels = [b.text for row in markup.inline_keyboard for b in row if b.callback_data.startswith("mx_o_")]
        check(labels and "·" in labels[0] and "BPM" in labels[0], "label format", labels[0])
        cb = await run(mx.mixer_list, "mx_l_0", U, audio_message=True)
        check(cb.message.log[-1][0] == "answer", "list from audio message -> new message")

        # открыть трек
        cb = await run(mx.mixer_open, f"mx_o_{a_id}", U)
        kind, info, markup = cb.message.log[-1]
        datas = all_callback_data(markup)
        check(kind == "audio" and "delta-lab-black.vercel.app" in info["caption"]
              and "Лаборатория Δ Delta Lab" == info["performer"], "open: audio + authorship caption")
        check(any(d.startswith("loop_house_124_8_1001") for d in datas) and f"mx_b_{a_id}_0" in datas
              and f"mx_lay_{a_id}" in datas and f"mx_del_{a_id}" in datas, "open: actions Луп/Миксовать/Дорожка/Удалить")
        cb = await run(mx.mixer_open, f"mx_o_{other_id}", U)
        check(cb.alerts == ["Трек не найден"], "open someone else's track denied")

        # ограничения: файл удалён -> пересборка из seed
        os.remove(f"tracks/{U}_Тихая ночь_1001.ogg")
        cb = await run(mx.mixer_open, f"mx_o_{a_id}", U)
        check(cb.message.log[-1][0] == "audio" and os.path.exists(f"tracks/{U}_Тихая ночь_1001.ogg"),
              "missing file regenerated from seed")

        # микс: выбор второго, режима
        cb = await run(mx.mixer_pick_second, f"mx_b_{a_id}_0", U, audio_message=True)
        datas = all_callback_data(cb.message.log[-1][2])
        check(f"mx_m_{a_id}_{b_id}" in datas and f"mx_m_{a_id}_{other_id}" not in datas, "pick second: own beats only")
        cb = await run(mx.mixer_pick_mode, f"mx_m_{a_id}_{b_id}", U)
        datas = all_callback_data(cb.message.log[-1][2])
        check({f"mx_r_{a_id}_{b_id}_{m}" for m in "dxo"} <= set(datas), "pick mode: three modes")
        cb = await run(mx.mixer_run_mix, f"mx_r_{a_id}_{other_id}_d", U)
        check(cb.alerts, "mix with someone else's track denied")
        # шапка пульта: бесплатная попытка
        cb = await run(mx.mixer_list, "mx_l_0", U)
        check("🎁 Бесплатная попытка: 1" in cb.message.log[-1][1], "panel header: trial available")

        # бесплатная попытка: первый микс проходит и списывает попытку + 1 генерацию
        before = await db.count_tracks(U)
        allowed0, rem0 = await db.check_daily_limit(U)
        cb = await run(mx.mixer_run_mix, f"mx_r_{a_id}_{b_id}_d", U)
        audio = [e for e in cb.message.log if e[0] == "audio"]
        check(len(audio) == 1 and " × " in audio[0][1]["title"] and "Δ Delta Lab" in audio[0][1]["caption"],
              "free trial mix delivered with title 'A × B' and authorship", audio[0][1]["title"] if audio else "")
        check(await db.count_tracks(U) == before + 1, "trial mix saved to history")
        check(await db.mixer_access(U) == "locked", "successful mix consumes the free trial")
        allowed, remaining = await db.check_daily_limit(U)
        check(allowed and remaining == rem0 - 1, "trial mix counts as one daily generation", f"remaining={remaining}")

        # шапка и повторные платные действия блокируются с кнопкой покупки
        cb = await run(mx.mixer_list, "mx_l_0", U)
        check("🔒 Нужен Pass" in cb.message.log[-1][1], "panel header: locked after trial")
        locked_msg = "🔒 Пульт доступен по подписке Beat Lab De Pass"
        for handler, data, label in (
            (mx.mixer_pick_second, f"mx_b_{a_id}_0", "Миксовать"),
            (mx.mixer_pick_mode, f"mx_m_{a_id}_{b_id}", "режим микса"),
            (mx.mixer_run_mix, f"mx_r_{a_id}_{b_id}_x", "запуск микса"),
            (mx.mixer_pick_layer, f"mx_lay_{a_id}", "Новая дорожка"),
            (mx.mixer_run_layer, f"mx_y_{a_id}_pad", "запуск дорожки"),
            (mx.mixer_voice_start, f"mx_v_{a_id}", "Голос"),
        ):
            cb = await run(handler, data, U)
            text = cb.message.log[-1][1] if cb.message.log else ""
            markup = cb.message.log[-1][2] if cb.message.log else None
            datas = all_callback_data(markup) if markup else []
            check(locked_msg in text and "buy_pass" in datas and not [e for e in cb.message.log if e[0] == "audio"],
                  f"trial used blocks {label} with Pass prompt")
        check(await db.count_tracks(U) == before + 1, "blocked actions do not create tracks")
        cb = await run(mx.mixer_open, f"mx_o_{a_id}", U)
        check(cb.message.log[-1][0] == "audio", "opening history stays free after trial is used")

        # дневной лимит у пользователя с неиспользованной попыткой: блокирует, попытку не тратит
        D = 777
        await db.get_or_create_user(D)
        d_a = await db.save_track(D, "house", 124, f"tracks/{U}_Тихая ночь_1001.ogg",
                                  title="Тихая ночь", seed=1001, duration=8, kind="beat")
        d_b = await db.save_track(D, "techno", 128, f"tracks/{U}_Стальной ритм_1002.ogg",
                                  title="Стальной ритм", seed=1002, duration=8, kind="beat")
        for _ in range(3):
            await db.increment_daily_count(D)
        cb = await run(mx.mixer_run_mix, f"mx_r_{d_a}_{d_b}_d", D)
        text = cb.message.log[-1][1]
        check("лимит" in text and locked_msg not in text and await db.mixer_access(D) == "trial",
              "daily limit blocks trial mix, trial not consumed")

        # ошибка сведения и отмена голоса не тратят попытку
        E = 778
        await db.get_or_create_user(E)
        e_id = await db.save_track(E, "house", 124, f"tracks/{U}_Тихая ночь_1001.ogg",
                                   title="Тихая ночь", seed=1001, duration=8, kind="beat")
        real_mix = mx.mix_beats
        mx.mix_beats = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
        e_b = await db.save_track(E, "techno", 128, f"tracks/{U}_Стальной ритм_1002.ogg",
                                  title="Стальной ритм", seed=1002, duration=8, kind="beat")
        cb = await run(mx.mixer_run_mix, f"mx_r_{e_id}_{e_b}_d", E)
        mx.mix_beats = real_mix
        err = " ".join(str(e[1]) for e in cb.message.log)
        check("Ошибка микса" in err and await db.mixer_access(E) == "trial",
              "mix error does not consume the free trial")
        cb = await run(mx.mixer_voice_start, f"mx_v_{e_id}", E, audio_message=True)
        check(E in mx.VOICE_PENDING and await db.mixer_access(E) == "trial", "voice start does not consume trial")
        cb = await run(mx.mixer_voice_cancel, "mx_vc", E)
        check(E not in mx.VOICE_PENDING and await db.mixer_access(E) == "trial", "cancel does not consume trial")

        # Pass: безлимит, шапка, все три режима микса
        await db.activate_subscription(U)
        check(await db.mixer_access(U) == "pass", "Pass unlocks mixer after trial is used")
        cb = await run(mx.mixer_list, "mx_l_0", U)
        check("⭐ Pass активен" in cb.message.log[-1][1], "panel header: Pass active")
        before = await db.count_tracks(U)
        for mode in "dxo":
            cb = await run(mx.mixer_run_mix, f"mx_r_{a_id}_{b_id}_{mode}", U)
            audio = [e for e in cb.message.log if e[0] == "audio"]
            check(len(audio) == 1 and " × " in audio[0][1]["title"] and "Δ Delta Lab" in audio[0][1]["caption"],
                  f"pass mix {mode}: audio delivered with title 'A × B' and authorship",
                  audio[0][1]["title"] if audio else "")
        check(await db.count_tracks(U) == before + 3, "pass mixes saved to history")

        # админ — без лимита и без Pass (подменяем ADMIN_IDS как в db)
        db.ADMIN_IDS.add(U)
        check(await db.mixer_access(U) == "admin", "admin status wins over Pass")
        cb = await run(mx.mixer_list, "mx_l_0", U)
        check("♾ Админ" in cb.message.log[-1][1], "panel header: admin")
        cb = await run(mx.mixer_run_layer, f"mx_y_{a_id}_pad", U)
        audio = [e for e in cb.message.log if e[0] == "audio"]
        check(len(audio) == 1, "admin bypasses daily limit and trial for layers")
        db.ADMIN_IDS.discard(U)

        # дорожка на дорожку (у U теперь Pass)
        layer_row = (await db.list_tracks(U, 1, 0))[0]
        check(layer_row["kind"] == "layer" and layer_row["title"].endswith(" + Пэд"), "layer saved: title '<title> + Пэд'",
              layer_row["title"])
        cb = await run(mx.mixer_pick_layer, f"mx_lay_{layer_row['id']}", U, audio_message=True)
        check(len(all_callback_data(cb.message.log[-1][2])) == len(LAYER_KINDS) + 1, "layer picker has all kinds")
        cb = await run(mx.mixer_run_layer, f"mx_y_{layer_row['id']}_arp", U)
        stacked = (await db.list_tracks(U, 1, 0))[0]
        check(stacked["title"].endswith(" + Пэд + Арп") and len(stacked["meta"]["layers"]) == 2
              and stacked["meta"]["base"]["seed"] == 1001, "layer stacked on layer", stacked["title"])
        # открыть слой после удаления файла — пересобирается по рецепту
        os.remove(stacked["file_path"])
        cb = await run(mx.mixer_open, f"mx_o_{stacked['id']}", U)
        check(cb.message.log[-1][0] == "audio" and os.path.exists(stacked["file_path"]), "layer regenerated from recipe")
        mix_row = [t for t in await db.list_tracks(U, 20, 0) if t["kind"] == "mix"][0]
        os.remove(mix_row["file_path"])
        cb = await run(mx.mixer_open, f"mx_o_{mix_row['id']}", U)
        check(cb.message.log[-1][0] == "audio" and os.path.exists(mix_row["file_path"]), "mix regenerated from recipe")

        # все callback_data < 64 байт
        longest = 0
        for t in await db.list_tracks(U, 50, 0):
            for e in (await run(mx.mixer_open, f"mx_o_{t['id']}", U)).message.log:
                if e[2]:
                    for d in all_callback_data(e[2]):
                        longest = max(longest, len(d.encode()))
        check(0 < longest <= 64, "callback_data <= 64 bytes in all menus", f"max {longest}")

        # удаление с подтверждением
        victim = (await db.list_tracks(U, 1, 0))[0]
        cb = await run(mx.mixer_confirm_delete, f"mx_del_{victim['id']}", U, audio_message=True)
        datas = all_callback_data(cb.message.log[-1][2])
        check(f"mx_dy_{victim['id']}" in datas, "delete asks confirmation")
        cb = await run(mx.mixer_delete, f"mx_dy_{other_id}", U)
        check(cb.alerts and await db.get_track(other_id, OTHER), "cannot delete someone else's track via handler")
        cb = await run(mx.mixer_delete, f"mx_dy_{victim['id']}", U)
        check(await db.get_track(victim["id"], U) is None and not os.path.exists(victim["file_path"])
              and "Удалено" in cb.message.log[-1][1], "delete confirmed: row+file removed, list refreshed")

        # пагинация в списке
        for i in range(7):
            await db.save_track(U, "house", 120, f"tracks/p{i}.ogg", title=f"P{i}", seed=i, duration=8)
        cb = await run(mx.mixer_list, "mx_l_1", U)
        datas = all_callback_data(cb.message.log[-1][2])
        check("mx_l_0" in datas and "mx_l_2" in datas, "pagination: prev/next buttons")
        # пустая история
        cb = await run(mx.mixer_list, "mx_l_0", 999)
        check("пуста" in cb.message.log[-1][1], "empty history message")
    finally:
        os.chdir(cwd)


class FakeBot:
    def __init__(self, src):
        self.src = src
        self.downloads = 0

    async def download(self, item, destination=None):
        import shutil
        import io
        self.downloads += 1
        if destination is None:  # как aiogram: без destination возвращает BytesIO
            with open(self.src, "rb") as f:
                return io.BytesIO(f.read())
        shutil.copy(self.src, destination)


class FakeVoiceMessage(FakeMessage):
    def __init__(self, user_id, src, voice=None, audio=None, document=None):
        super().__init__(text=None)
        self.from_user = SimpleNamespace(id=user_id, username=f"u{user_id}")
        self.voice, self.audio, self.document = voice, audio, document
        self.bot = FakeBot(src)


async def test_voice_handlers(tmp):
    print("\n== Голос: обработчики (кнопка, ожидание, приём, лимиты) ==")
    import time
    from handlers import mixer as mx

    cwd = os.getcwd()
    work = os.path.join(tmp, "work_voice")
    os.makedirs(work)
    os.chdir(work)
    try:
        db.DB_PATH = os.path.join(work, "voice.db")
        await db.init_db()
        U, OTHER, USED = 333, 444, 555
        os.makedirs("tracks", exist_ok=True)

        async def mk_beat(uid, style, bpm, sec, seed, title):
            path = f"tracks/{uid}_{title}_{seed}.ogg"
            wav = os.path.join(work, "t.wav")
            generate_beat(style, bpm, wav, sec, seed)
            wav_to_ogg(wav, path, title, seed=seed)
            return await db.save_track(uid, style, bpm, path, title=title, seed=seed, duration=sec, kind="beat")

        beat_id = await mk_beat(U, "house", 124, 8, 2001, "Тихая ночь")
        other_id = await mk_beat(OTHER, "techno", 128, 8, 2002, "Чужой")
        used_beat = await mk_beat(USED, "house", 120, 8, 2003, "Занятый")
        layer_id = await db.save_track(
            U, "house", 124, "tracks/none.ogg", title="Тихая ночь + Пэд", kind="layer", duration=8,
            meta={"base": {"style": "house", "bpm": 124, "duration": 8, "seed": 2001}, "layers": [new_layer("pad")]},
        )

        voice_wav = os.path.join(work, "in_voice.ogg")
        synth_voice(3.5).export(voice_wav, format="ogg", codec="libopus")
        silent_wav = os.path.join(work, "silent.wav")
        AudioSegment.silent(duration=2000, frame_rate=44100).export(silent_wav, format="wav")
        voice_item = SimpleNamespace(file_size=40000, duration=4, mime_type="audio/ogg", file_name=None)

        # кнопка «🎤 Голос» в открытом треке и под результатом
        cb = await run(mx.mixer_open, f"mx_o_{beat_id}", U)
        check(f"mx_v_{beat_id}" in all_callback_data(cb.message.log[-1][2]), "opened beat has 🎤 Голос button")
        check(f"mx_v_{layer_id}" in all_callback_data(mx.track_menu(await db.get_track(layer_id, U))),
              "opened layer track has 🎤 Голос button")
        check(f"mx_v_{beat_id}" in all_callback_data(mx.result_menu_for(beat_id, True)), "layer result menu has 🎤 Голос")

        # чужой трек и нулевой лимит — не стартуем
        cb = await run(mx.mixer_voice_start, f"mx_v_{other_id}", U)
        check(cb.alerts and U not in mx.VOICE_PENDING, "voice for someone else's track denied")
        for _ in range(3):
            await db.increment_daily_count(USED)
        cb = await run(mx.mixer_voice_start, f"mx_v_{used_beat}", USED)
        check("лимит" in cb.message.log[-1][1] and USED not in mx.VOICE_PENDING, "voice blocked when daily limit is used")

        # старт: просит запись, есть ❌ Отмена
        cb = await run(mx.mixer_voice_start, f"mx_v_{beat_id}", U, audio_message=True)
        kind, text, markup = cb.message.log[-1]
        check(kind == "answer" and "голосовое" in text and "mx_vc" in all_callback_data(markup)
              and mx.VOICE_PENDING[U][0] == beat_id, "voice start: prompt + ❌ Отмена + pending set")
        remaining_before = (await db.check_daily_limit(U))[1]

        # фильтр: ждёт только того, кто нажал; просрочка выключает
        msg = FakeVoiceMessage(U, voice_wav, voice=voice_item)
        check(mx._pending_user(msg) and not mx._pending_user(FakeVoiceMessage(OTHER, voice_wav, voice=voice_item)),
              "pending filter: only waiting user")
        mx.VOICE_PENDING[U] = (beat_id, time.time() - 1)
        check(not mx._pending_user(msg) and U not in mx.VOICE_PENDING, "pending expires after timeout")
        mx.VOICE_PENDING[U] = (beat_id, time.time() + 600)

        # отмена
        cb = await run(mx.mixer_voice_cancel, "mx_vc", U)
        check(U not in mx.VOICE_PENDING and "отменена" in cb.message.log[-1][1], "❌ Отмена clears pending")
        mx.VOICE_PENDING[U] = (beat_id, time.time() + 600)

        # слишком длинная запись / не аудио-документ: отказ, ждём дальше, лимит не тронут
        long_item = SimpleNamespace(file_size=40000, duration=120, mime_type="audio/ogg", file_name=None)
        m = FakeVoiceMessage(U, voice_wav, voice=long_item)
        await mx.mixer_voice_receive(m)
        check("длиннее" in m.log[-1][1] and m.bot.downloads == 0 and U in mx.VOICE_PENDING, "too long voice rejected, pending kept")
        doc = SimpleNamespace(file_size=100, mime_type="application/pdf", file_name="x.pdf")
        m = FakeVoiceMessage(U, voice_wav, document=doc)
        await mx.mixer_voice_receive(m)
        check("аудиозапись" in m.log[-1][1] and m.bot.downloads == 0, "non-audio document rejected")
        m = FakeVoiceMessage(U, silent_wav, voice=voice_item)
        await mx.mixer_voice_receive(m)
        check("не слышно" in m.log[-1][1] and U in mx.VOICE_PENDING and (await db.check_daily_limit(U))[1] == remaining_before
              and await db.mixer_access(U) == "trial",
              "silent recording rejected, pending kept, no generation or trial spent")

        # успешный приём голосового
        before = await db.count_tracks(U)
        m = FakeVoiceMessage(U, voice_wav, voice=voice_item)
        await mx.mixer_voice_receive(m)
        audio = [e for e in m.log if e[0] == "audio"]
        check(len(audio) == 1 and audio[0][1]["title"] == "Тихая ночь + Голос"
              and "Δ Delta Lab" in audio[0][1]["caption"] and audio[0][1]["performer"] == "Лаборатория Δ Delta Lab",
              "voice result delivered: title '<title> + Голос', authorship", audio[0][1]["title"] if audio else str(m.log))
        row = (await db.list_tracks(U, 1, 0))[0]
        check(await db.count_tracks(U) == before + 1 and row["kind"] == "voice" and row["parent_id"] == beat_id
              and os.path.isfile(row["file_path"]) and row["meta"]["base_id"] == beat_id, "voice saved to history (kind='voice')")
        check((await db.check_daily_limit(U))[1] == remaining_before - 1, "voice counts as one generation")
        check(await db.mixer_access(U) == "locked", "successful voice consumes the free trial")
        check(U not in mx.VOICE_PENDING and not mx._pending_user(FakeVoiceMessage(U, voice_wav, voice=voice_item)),
              "pending cleared after success")
        # повторный голос без Pass блокируется
        mx.VOICE_PENDING[U] = (beat_id, time.time() + 600)
        m2 = FakeVoiceMessage(U, voice_wav, voice=voice_item)
        await mx.mixer_voice_receive(m2)
        check("Пульт доступен по подписке" in m2.log[-1][1] and "buy_pass" in all_callback_data(m2.log[-1][2])
              and m2.bot.downloads == 0 and U not in mx.VOICE_PENDING,
              "second voice without Pass blocked at receive with buy prompt")
        out_markup = audio[0][2]
        check({"mx_l_0", "main_menu"} <= set(all_callback_data(out_markup)), "voice result menu: Пульт / Меню")

        # голосовой трек в истории: открыть, меню только «удалить», без файла не пересобрать
        cb = await run(mx.mixer_open, f"mx_o_{row['id']}", U)
        datas = all_callback_data(cb.message.log[-1][2])
        check(cb.message.log[-1][0] == "audio" and f"mx_del_{row['id']}" in datas
              and not any(d.startswith(("loop_", "mx_b_", "mx_lay_", "mx_v_")) for d in datas)
              and "🎤" in cb.message.log[-1][1]["caption"], "voice track opens; only delete/navigation actions")
        labels = [b.text for r_ in (await run(mx.mixer_list, "mx_l_0", U)).message.log[-1][2].inline_keyboard for b in r_]
        check(any(t.startswith("🎤 Тихая ночь + Голос") for t in labels), "voice track listed with 🎤 icon")
        os.remove(row["file_path"])
        cb = await run(mx.mixer_open, f"mx_o_{row['id']}", U)
        check(cb.message.log[-1][0] == "answer" and "пересобрать" in cb.message.log[-1][1],
              "voice track with deleted file cannot be rebuilt: warning shown")

        # голос на трек с дорожками (аудиофайл mp3), расширение бита — с Pass
        await db.activate_subscription(U)
        mp3 = os.path.join(work, "long_voice.mp3")
        synth_voice(12).export(mp3, format="mp3")
        mx.VOICE_PENDING[U] = (layer_id, time.time() + 600)
        m = FakeVoiceMessage(U, mp3, audio=SimpleNamespace(file_size=90000, duration=12, mime_type="audio/mpeg", file_name="rap.mp3"))
        await mx.mixer_voice_receive(m)
        audio = [e for e in m.log if e[0] == "audio"]
        check(len(audio) == 1 and audio[0][1]["title"] == "Тихая ночь + Пэд + Голос" and audio[0][1]["duration"] > 8
              and "продлён" in audio[0][1]["caption"], "voice over layered beat from mp3: beat extended",
              str(audio[0][1]["duration"]) if audio else str(m.log))

        # лимит закончился, пока шла запись
        mx.VOICE_PENDING[USED] = (used_beat, time.time() + 600)
        m = FakeVoiceMessage(USED, voice_wav, voice=voice_item)
        await mx.mixer_voice_receive(m)
        check("лимит" in m.log[-1][1] and m.bot.downloads == 0 and USED not in mx.VOICE_PENDING,
              "limit reached while recording: nothing generated")
        # админ без лимита
        db.ADMIN_IDS.add(USED)
        mx.VOICE_PENDING[USED] = (used_beat, time.time() + 600)
        m = FakeVoiceMessage(USED, voice_wav, voice=voice_item)
        await mx.mixer_voice_receive(m)
        check(any(e[0] == "audio" for e in m.log), "admin bypasses limit for voice")
        db.ADMIN_IDS.discard(USED)

        # чужой трек в pending (подмена) — не работает
        mx.VOICE_PENDING[U] = (other_id, time.time() + 600)
        m = FakeVoiceMessage(U, voice_wav, voice=voice_item)
        await mx.mixer_voice_receive(m)
        check("не найден" in m.log[-1][1] and U not in mx.VOICE_PENDING and m.bot.downloads == 0,
              "pending for foreign track is refused")

        longest = max(len(d.encode()) for d in all_callback_data(mx.track_menu(await db.get_track(beat_id, U)))
                      + all_callback_data(mx.result_menu_for(beat_id, True)) + ["mx_vc"])
        check(longest <= 64, "voice callback_data <= 64 bytes", f"max {longest}")
    finally:
        os.chdir(cwd)


def main():
    global failed
    with tempfile.TemporaryDirectory() as tmp:
        test_stems(tmp)
        test_mix_and_layers(tmp)
        asyncio.run(test_db_migration(tmp))
        asyncio.run(test_mixer_access(tmp))
        asyncio.run(test_db_listing(tmp))
        asyncio.run(test_handlers(tmp))
        test_voice_audio(tmp)
        asyncio.run(test_voice_handlers(tmp))
    clipped = [p for p in _pre_peaks if p >= 32767]
    check(not clipped, "no clipping before normalization in any render",
          f"{len(_pre_peaks)} renders, max {max(_pre_peaks)}")
    print("\nВсе проверки пульта пройдены" if not failed else f"\nОшибок: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
