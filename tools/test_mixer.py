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
    SAMPLE_RATE, duck_to_kicks, generate_beat, generate_loop, generate_loop_repeats, plan_key,
    loop_bars_for_bpm, loop_length_samples, loop_repeat_choices, loop_unit_seconds,
    repeat_loop, render_stems,
)
from audio.voice import (  # noqa: E402
    VoiceError, duck_envelope, load_voice, mix_voice, plan_total_ms, plan_total_sec, process_voice,
    source_length_ms,
)
from audio.share import SHARE_CAPTION, clean_title, cover_thumbnail, export_share_mp3, share_caption  # noqa: E402
from audio.voice_fx import (  # noqa: E402
    FX_CODES, VOICE_FX, apply_voice_effect, voice_title,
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
                           caption=None, parse_mode=None, reply_markup=None, thumbnail=None):
        import shutil as _sh
        copy = thumb_copy = None
        if thumbnail is not None and getattr(thumbnail, "path", None):
            thumb_copy = tempfile.mktemp(suffix=".jpg")
            _sh.copy(thumbnail.path, thumb_copy)
        if getattr(audio, "path", None) and os.path.isfile(audio.path):  # файл живёт только на время отправки
            ext = os.path.splitext(getattr(audio, "filename", None) or audio.path)[1] or ".ogg"
            copy = tempfile.mktemp(suffix=ext)
            _sh.copy(audio.path, copy)
        self.log.append(("audio", dict(title=title, duration=duration, performer=performer, caption=caption,
                                       parse_mode=parse_mode, thumbnail=thumb_copy, file=copy,
                                       filename=getattr(audio, "filename", None)), reply_markup))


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


def spectral_centroid(seg):
    x = arr(seg)
    if len(x) < 32:
        return 0.0
    x = x * np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(len(x), 1 / seg.frame_rate)
    return float(np.sum(freqs * spec) / (np.sum(spec) + 1e-12))


def estimate_f0(seg, lo=50, hi=600):
    x = arr(seg)
    x = x - x.mean()
    if len(x) < 256:
        return 0.0
    c = np.correlate(x, x, mode="full")[len(x) - 1:]
    minlag, maxlag = int(seg.frame_rate / hi), int(seg.frame_rate / lo)
    maxlag = min(maxlag, len(c) - 1)
    if maxlag <= minlag + 2:
        return 0.0
    peak = minlag + int(np.argmax(c[minlag:maxlag]))
    return float(seg.frame_rate / max(peak, 1))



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
    expect_ms, _ = plan_total_ms(info["voice_ms"], 8000, 90)
    audio_ok(seg, int(round(expect_ms)), f"voice mix long voice extends beat to {expect_ms/1000:.3f} s")
    check(info["extended"] and expect_ms - info["voice_ms"] >= bar_ms - 20, "long voice: +1 bar after voice", str(info))
    tail = seg[-int(bar_ms * 0.8):-700]
    check(tail.dBFS > -45, "beat keeps playing for the last bar", f"{tail.dBFS:.1f} dBFS")

    # потолок 120 с: 54.5 с голос @ 40 BPM больше не упирается в 60 с — продлевается до голоса + 1 такт
    wav55 = os.path.join(tmp, "v55.wav")
    synth_voice(54.5).export(wav55, format="wav")
    slow = {"style": "house", "bpm": 40, "duration": 8, "seed": 5}
    out = os.path.join(tmp, "vm_cap.wav")
    info = mix_voice(slow, wav55, out)
    seg = AudioSegment.from_wav(out)
    expect_ms, _ = plan_total_ms(info["voice_ms"], 8000, 40)
    audio_ok(seg, int(round(expect_ms)), "voice mix 54.5 s @ 40 BPM extends under 120 s cap")
    check(info["extended"] and not info["trimmed"] and info["total_sec"] > 60,
          "no longer trimmed at 60 s", str(info))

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

    # --- эффекты голоса ---
    dry = synth_voice(3.5, f0=170)
    dry_path = os.path.join(tmp, "fx_dry.wav")
    dry.export(dry_path, format="wav")
    c_dry, f_dry = spectral_centroid(dry), estimate_f0(dry)
    check(140 < f_dry < 220, "synth voice has a measurable f0 near 170 Hz", f"{f_dry:.1f} Hz")

    baby = apply_voice_effect(dry, "b")
    demon = apply_voice_effect(dry, "d")
    robot = apply_voice_effect(dry, "r")
    c_b, f_b = spectral_centroid(baby), estimate_f0(baby)
    c_d, f_d = spectral_centroid(demon), estimate_f0(demon)
    check(f_b > f_dry * 1.25 and c_b > c_dry * 1.1,
          "baby pitch and centroid go up", f"f0 {f_dry:.1f}->{f_b:.1f}  c {c_dry:.0f}->{c_b:.0f}")
    check(f_d < f_dry * 0.85,
          "demon f0 goes down", f"f0 {f_dry:.1f}->{f_d:.1f}")
    # робот медленнее ~0.8x (длина ≈ 1.25 от сухой, допуск на фейды)
    ratio = len(robot) / max(len(dry), 1)
    check(1.10 < ratio < 1.45, "robot is slowed ~0.8x (longer)", f"len ratio {ratio:.2f}")

    for code, name in (("n", "dry"), ("r", "robot"), ("b", "baby"), ("d", "demon"), ("a", "autotune")):
        out = os.path.join(tmp, f"vm_{code}.wav")
        info = mix_voice(base, dry_path, out, effect=code)
        seg = AudioSegment.from_wav(out)
        expect = plan_total_sec(info["voice_ms"], 8, 90) * 1000
        if audio_ok(seg, expect, f"voice mix effect {name} exact length"):
            check(info.get("effect") == code and 0.3 < (seg.max / seg.max_possible_amplitude) < 1.0,
                  f"voice mix effect {name} metadata and no clip", f"peak {seg.max}")
    check(voice_title("Ночь", "r") == "Ночь + Голос (Робот)"
          and voice_title("Ночь", "b") == "Ночь + Голос (Бейбивойс)"
          and voice_title("Ночь", "d") == "Ночь + Голос (Тёмный властелин)"
          and voice_title("Ночь", "a") == "Ночь + Голос (Автотюн)"
          and voice_title("Ночь", "n") == "Ночь + Голос",
          "voice titles include the effect suffix")

    # --- длина = исходник (короткий голос) / продление (длинный) на битах, лупе, миксе, слоях ---
    # короткие биты 8 / 16 / 30 с
    for sec in (8, 16, 30):
        bsec = {"style": "hip-hop", "bpm": 90, "duration": sec, "seed": 4242, "kind": "beat"}
        out = os.path.join(tmp, f"vm_{sec}s.wav")
        info = mix_voice(bsec, ogg, out)
        audio_ok(AudioSegment.from_wav(out), sec * 1000, f"short voice keeps {sec} s beat length")
        check(not info["extended"], f"short voice on {sec}s beat is not extended")

    # луп ×3 и ×5: точное число сэмплов, хвост после голоса живой
    bars = loop_bars_for_bpm(124)
    unit_frames = loop_length_samples(124, bars)
    for n in (3, 5):
        loop_base = {
            "kind": "loop", "style": "house", "bpm": 124, "seed": 4242,
            "duration": int(round(bars * n * 240 / 124)), "bars": bars, "repeats": n,
        }
        out = os.path.join(tmp, f"vm_loopx{n}.wav")
        info = mix_voice(loop_base, ogg, out)
        seg = AudioSegment.from_wav(out)
        expect_frames = unit_frames * n
        check(abs(int(seg.frame_count()) - expect_frames) <= 1,
              f"short voice on loop ×{n} keeps exact N×loop samples",
              f"{int(seg.frame_count())}/{expect_frames}")
        check(not info["extended"], f"short voice on loop ×{n} is not extended")
        tail = seg[-800:-80]
        check(tail.dBFS > -45, f"loop ×{n}: beat continues after the voice", f"{tail.dBFS:.1f} dBFS")

    # 8 тактов @ 80 BPM ×5 = 120 с — короткий голос не обрезает, потолок держится
    bars80, choices80 = loop_repeat_choices(80, bars=8, max_sec=120)
    check(5 in choices80, "8 bars @ 80 BPM ×5 is allowed at 120 s cap")
    loop120 = {
        "kind": "loop", "style": "house", "bpm": 80, "seed": 11,
        "duration": 120, "bars": bars80, "repeats": 5,
    }
    out = os.path.join(tmp, "vm_loop120.wav")
    info = mix_voice(loop120, ogg, out)
    seg = AudioSegment.from_wav(out)
    expect_frames = loop_length_samples(80, bars80) * 5
    check(abs(int(seg.frame_count()) - expect_frames) <= 1 and abs(len(seg) / 1000 - 120) < 0.05,
          "loop ×5 @ 80 BPM stays 120 s under the new cap",
          f"frames {int(seg.frame_count())}/{expect_frames} len {len(seg)}")
    check(not info["extended"] and not info["trimmed"], "120 s loop is not trimmed or extended")

    # микс и слои: короткий голос сохраняет длину исходника
    mix_base = {
        "kind": "mix", "style": "hip-hop", "bpm": 90, "duration": 8,
        "mode": "d",
        "a": {"style": "hip-hop", "bpm": 90, "duration": 8, "seed": 4242},
        "b": {"style": "techno", "bpm": 128, "duration": 8, "seed": 7},
    }
    out = os.path.join(tmp, "vm_mix.wav")
    mix_voice(mix_base, ogg, out)
    audio_ok(AudioSegment.from_wav(out), 8000, "short voice keeps mix length (8 s)")

    # длинный голос на коротком лупе ×2 (4 такта): ещё целые круги, не длина голоса
    wav_loop_long = os.path.join(tmp, "loop_long.wav")
    synth_voice(20).export(wav_loop_long, format="wav")
    short_bars = 4
    short_unit = loop_length_samples(124, short_bars)
    loop2 = {
        "kind": "loop", "style": "house", "bpm": 124, "seed": 4242,
        "duration": int(round(short_bars * 2 * 240 / 124)), "bars": short_bars, "repeats": 2,
    }
    source2 = source_length_ms(loop2)
    out = os.path.join(tmp, "vm_loop2_long.wav")
    info = mix_voice(loop2, wav_loop_long, out)
    seg = AudioSegment.from_wav(out)
    expect_ms, expect_n = plan_total_ms(info["voice_ms"], source2, 124,
                                        unit_ms=short_unit * 1000.0 / SAMPLE_RATE)
    check(abs(int(seg.frame_count()) - int(round(expect_ms * SAMPLE_RATE / 1000.0))) <= 1
          and info["extended"] and expect_n > 2,
          "long voice on loop ×2 extends by whole repeats",
          f"repeats {expect_n} frames {int(seg.frame_count())} info={info}")

    # «Другой эффект»: та же длина
    out_a = os.path.join(tmp, "vm_re_n.wav")
    out_b = os.path.join(tmp, "vm_re_a.wav")
    ia = mix_voice(base, dry_path, out_a, effect="n")
    ib = mix_voice(base, dry_path, out_b, effect="a")
    check(abs(ia["total_ms"] - ib["total_ms"]) <= 2 and abs(len(AudioSegment.from_wav(out_a)) - len(AudioSegment.from_wav(out_b))) <= 2,
          "re-effect keeps the same mix length", f"{ia['total_ms']} vs {ib['total_ms']}")

    # автотюн: 270 Гц → ближайшая хроматика (~C#4 277 Гц); с ключом бита — ступень лада
    off = Sine(270).to_audio_segment(duration=1200, volume=-8).set_channels(1).set_frame_rate(44100)
    tuned = apply_voice_effect(off, "a")
    f_tuned = estimate_f0(tuned)
    chromatic = 440.0 * (2 ** ((round(69 + 12 * np.log2(270 / 440.0)) - 69) / 12.0))
    check(abs(f_tuned - chromatic) < 8,
          "autotune snaps 270 Hz to nearest chromatic", f"{f_tuned:.1f} Hz (expect {chromatic:.1f})")
    root, scale, sname = plan_key("hip-hop", 4242)
    tuned_k = apply_voice_effect(off, "a", key=(root, scale))
    f_key = estimate_f0(tuned_k)
    # ожидаемая ступень
    best, best_d = 270.0, 99.0
    for k in range(-3, 8):
        for deg in scale:
            freq = root * (2 ** (k + deg / 12.0))
            if 60 <= freq <= 1400:
                d = abs(np.log2(freq / 270.0))
                if d < best_d:
                    best, best_d = freq, d
    check(abs(f_key - best) < 8,
          f"autotune snaps 270 Hz to beat key ({sname})", f"{f_key:.1f} Hz (expect {best:.1f})")
    check(VOICE_FX["a"]["button"] == "🎤 Автотюн" and VOICE_FX["d"]["button"] == "😈 Тёмный властелин",
          "picker labels: 🎤 Автотюн and 😈 Тёмный властелин")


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

        # «Пульт» под готовым битом ведёт на пульт этого бита, из меню — в историю
        rm = mx.result_menu("house", 124, 8, 1001, track_id=a_id)
        check(f"mx_lay_{a_id}" in all_callback_data(rm) and "mx_l_0" not in all_callback_data(rm),
              "result_menu Пульт opens layer desk of this beat")
        rm0 = mx.result_menu("house", 124, 8, 1001)
        check("mx_l_0" in all_callback_data(rm0), "result_menu without track_id falls back to history")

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
            (mx.mixer_run_layer, f"mx_y_{a_id}_pad", "запуск дорожки"),
            (mx.mixer_voice_start, f"mx_v_{a_id}", "Голос"),
        ):
            cb = await run(handler, data, U)
            text = cb.message.log[-1][1] if cb.message.log else ""
            markup = cb.message.log[-1][2] if cb.message.log else None
            datas = all_callback_data(markup) if markup else []
            check(locked_msg in text and "buy_pass" in datas and not [e for e in cb.message.log if e[0] == "audio"],
                  f"trial used blocks {label} with Pass prompt")
        # Пульт под битом / выбор дорожки открывается и у заблокированного, со статусом и кнопкой истории
        cb = await run(mx.mixer_pick_layer, f"mx_lay_{a_id}", U, audio_message=True)
        text, markup = cb.message.log[-1][1], cb.message.log[-1][2]
        datas = all_callback_data(markup)
        check("Новая дорожка" in text and "🔒 Нужен Pass" in text
              and {f"mx_y_{a_id}_{k}" for k in LAYER_KINDS} <= set(datas)
              and f"mx_b_{a_id}_0" in datas and f"mx_v_{a_id}" in datas and "mx_l_0" in datas
              and not [e for e in cb.message.log if e[0] == "audio"],
              "pult/layer desk opens for this beat when locked (status + mix/voice/history)")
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
        datas = all_callback_data(cb.message.log[-1][2])
        check({f"mx_y_{layer_row['id']}_{k}" for k in LAYER_KINDS} <= set(datas) and "mx_l_0" in datas,
              "layer picker has all kinds plus history")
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

        # успешный приём — выбор эффекта, попытка ещё не списана
        before = await db.count_tracks(U)
        m = FakeVoiceMessage(U, voice_wav, voice=voice_item)
        await mx.mixer_voice_receive(m)
        kind, text, markup = m.log[-1]
        datas = all_callback_data(markup)
        check(kind == "answer" and "эффект" in text
              and {f"mx_ef_{c}" for c in FX_CODES} <= set(datas) and "mx_vc" in datas
              and not [e for e in m.log if e[0] == "audio"],
              "receive shows effect picker, no mix yet")
        check(U not in mx.VOICE_PENDING and mx._session_live(U)
              and os.path.isfile(mx.VOICE_SESSION[U]["path"])
              and await db.mixer_access(U) == "trial"
              and (await db.check_daily_limit(U))[1] == remaining_before,
              "session keeps the file; trial and daily limit not spent yet")
        check(max(len(d.encode()) for d in datas) <= 64, "effect picker callback_data <= 64 bytes")

        # применение «Без эффекта»
        cb = await run(mx.mixer_voice_effect, "mx_ef_n", U, audio_message=True)
        audio = [e for e in cb.message.log if e[0] == "audio"]
        check(len(audio) == 1 and audio[0][1]["title"] == "Тихая ночь + Голос"
              and "Δ Delta Lab" in audio[0][1]["caption"] and audio[0][1]["performer"] == "Лаборатория Δ Delta Lab",
              "voice result delivered: title '<title> + Голос', authorship",
              audio[0][1]["title"] if audio else str(cb.message.log))
        row = (await db.list_tracks(U, 1, 0))[0]
        check(await db.count_tracks(U) == before + 1 and row["kind"] == "voice" and row["parent_id"] == beat_id
              and os.path.isfile(row["file_path"]) and row["meta"].get("effect") == "n",
              "voice saved to history (kind='voice', effect=n)")
        check((await db.check_daily_limit(U))[1] == remaining_before - 1, "first mix counts as one generation")
        check(await db.mixer_access(U) == "locked", "successful first mix consumes the free trial")
        check("mx_ee" in all_callback_data(audio[0][2]) and {"mx_l_0", "main_menu"} <= set(all_callback_data(audio[0][2])),
              "result menu has 🔄 Другой эффект + Пульт / Меню")

        # пересведение другим эффектом бесплатно
        rem_after = (await db.check_daily_limit(U))[1]
        count_after = await db.count_tracks(U)
        cb = await run(mx.mixer_voice_reeffect, "mx_ee", U, audio_message=True)
        check("эффект" in cb.message.log[-1][1] and "mx_ef_r" in all_callback_data(cb.message.log[-1][2]),
              "🔄 Другой эффект shows the picker again")
        cb = await run(mx.mixer_voice_effect, "mx_ef_r", U, audio_message=True)
        audio = [e for e in cb.message.log if e[0] == "audio"]
        check(len(audio) == 1 and audio[0][1]["title"] == "Тихая ночь + Голос (Робот)"
              and "Робот" in audio[0][1]["caption"],
              "re-effect robot: title '<title> + Голос (Робот)'")
        check(await db.count_tracks(U) == count_after + 1
              and (await db.check_daily_limit(U))[1] == rem_after
              and await db.mixer_access(U) == "locked",
              "re-mixing the same recording is free (no trial/daily charge)")
        cb = await run(mx.mixer_voice_effect, "mx_ef_d", U, audio_message=True)
        audio = [e for e in cb.message.log if e[0] == "audio"]
        check(len(audio) == 1 and "Тёмный властелин" in audio[0][1]["title"]
              and (await db.check_daily_limit(U))[1] == rem_after,
              "dark-lord re-effect also free")
        cb = await run(mx.mixer_voice_effect, "mx_ef_a", U, audio_message=True)
        audio = [e for e in cb.message.log if e[0] == "audio"]
        check(len(audio) == 1 and "Автотюн" in audio[0][1]["title"]
              and (await db.check_daily_limit(U))[1] == rem_after,
              "autotune re-effect also free")

        # неизвестный эффект
        cb = await run(mx.mixer_voice_effect, "mx_ef_z", U)
        check(cb.alerts, "unknown effect rejected")

        # повторный голос (новая запись) без Pass блокируется
        mx.VOICE_PENDING[U] = (beat_id, time.time() + 600)
        m2 = FakeVoiceMessage(U, voice_wav, voice=voice_item)
        await mx.mixer_voice_receive(m2)
        check("Пульт доступен по подписке" in m2.log[-1][1] and "buy_pass" in all_callback_data(m2.log[-1][2])
              and m2.bot.downloads == 0 and U not in mx.VOICE_PENDING,
              "second recording without Pass blocked at receive with buy prompt")

        # голосовой трек в истории
        cb = await run(mx.mixer_open, f"mx_o_{row['id']}", U)
        datas = all_callback_data(cb.message.log[-1][2])
        check(cb.message.log[-1][0] == "audio" and f"mx_del_{row['id']}" in datas
              and not any(d.startswith(("loop_", "mx_b_", "mx_lay_", "mx_v_")) for d in datas)
              and "🎤" in cb.message.log[-1][1]["caption"], "voice track opens; only delete/navigation actions")
        labels = [b.text for r_ in (await run(mx.mixer_list, "mx_l_0", U)).message.log[-1][2].inline_keyboard for b in r_]
        check(any("Тихая ночь + Голос" in t and t.startswith("🎤") for t in labels),
              "voice track listed with 🎤 icon")
        os.remove(row["file_path"])
        cb = await run(mx.mixer_open, f"mx_o_{row['id']}", U)
        check(cb.message.log[-1][0] == "answer" and "пересобрать" in cb.message.log[-1][1],
              "voice track with deleted file cannot be rebuilt: warning shown")

        # голос на трек с дорожками (mp3) + Pass, затем эффект
        await db.activate_subscription(U)
        mx._drop_session(U)
        mp3 = os.path.join(work, "long_voice.mp3")
        synth_voice(12).export(mp3, format="mp3")
        mx.VOICE_PENDING[U] = (layer_id, time.time() + 600)
        m = FakeVoiceMessage(U, mp3, audio=SimpleNamespace(file_size=90000, duration=12, mime_type="audio/mpeg", file_name="rap.mp3"))
        await mx.mixer_voice_receive(m)
        check("эффект" in m.log[-1][1] and mx._session_live(U), "layered beat: picker after mp3")
        cb = await run(mx.mixer_voice_effect, "mx_ef_n", U, audio_message=True)
        audio = [e for e in cb.message.log if e[0] == "audio"]
        check(len(audio) == 1 and audio[0][1]["title"] == "Тихая ночь + Пэд + Голос" and audio[0][1]["duration"] > 8
              and "продлён" in audio[0][1]["caption"], "voice over layered beat from mp3: beat extended",
              str(audio[0][1]["duration"]) if audio else str(cb.message.log))

        # лимит закончился, пока шла запись
        mx.VOICE_PENDING[USED] = (used_beat, time.time() + 600)
        m = FakeVoiceMessage(USED, voice_wav, voice=voice_item)
        await mx.mixer_voice_receive(m)
        check("лимит" in m.log[-1][1] and m.bot.downloads == 0 and USED not in mx.VOICE_PENDING,
              "limit reached while recording: nothing generated")
        # админ без лимита: тоже сначала выбор эффекта
        db.ADMIN_IDS.add(USED)
        mx.VOICE_PENDING[USED] = (used_beat, time.time() + 600)
        m = FakeVoiceMessage(USED, voice_wav, voice=voice_item)
        await mx.mixer_voice_receive(m)
        check("эффект" in m.log[-1][1] and mx._session_live(USED), "admin reaches effect picker")
        cb = await run(mx.mixer_voice_effect, "mx_ef_b", USED, audio_message=True)
        check(any(e[0] == "audio" and "Бейбивойс" in e[1]["title"] for e in cb.message.log),
              "admin bypasses limit and can apply baby effect")
        db.ADMIN_IDS.discard(USED)
        mx._drop_session(USED)

        # чужой трек в pending (подмена) — не работает
        mx.VOICE_PENDING[U] = (other_id, time.time() + 600)
        m = FakeVoiceMessage(U, voice_wav, voice=voice_item)
        await mx.mixer_voice_receive(m)
        check("не найден" in m.log[-1][1] and U not in mx.VOICE_PENDING and m.bot.downloads == 0,
              "pending for foreign track is refused")

        # истекшая сессия
        mx.VOICE_SESSION[U] = {"track_id": beat_id, "path": "missing.ogg", "expires": time.time() - 1, "charged": True}
        cb = await run(mx.mixer_voice_reeffect, "mx_ee", U)
        check(cb.alerts and any("истекла" in (a or "") for a in cb.alerts), "expired session rejected")

        longest = max(len(d.encode()) for d in all_callback_data(mx.track_menu(await db.get_track(beat_id, U)))
                      + all_callback_data(mx.result_menu_for(beat_id, True, re_effect=True))
                      + all_callback_data(mx.voice_fx_menu()) + ["mx_vc", "mx_ee"])
        check(longest <= 64, "voice callback_data <= 64 bytes", f"max {longest}")

    finally:
        os.chdir(cwd)


def test_loop_repeats_audio(tmp):
    print("\n== Луп × N: длина и стыки ==")
    # доступные повторы и потолок 2 мин
    bars, choices = loop_repeat_choices(128)
    check(bars == loop_bars_for_bpm(128) and choices == [2, 3, 4, 5],
          "128 BPM offers 2..5 repeats", f"bars={bars} {choices}")
    # 8 тактов @ 80 BPM = 24 с, 5× = 120 с — ещё влезает
    bars, choices = loop_repeat_choices(80, bars=8, max_sec=120)
    check(choices == [2, 3, 4, 5], "8 bars @ 80 BPM ×5 = 120 s still allowed")
    # 8 тактов @ 80 BPM = 24 с, потолок 50 с — только 2×
    bars, choices = loop_repeat_choices(80, bars=8, max_sec=50)
    check(bars == 8 and choices == [2], "options shrink when N×unit exceeds cap", f"{bars} {choices}")
    # даже 2× 8 тактов не влезает — переходим на 4 такта
    bars, choices = loop_repeat_choices(60, bars=8, max_sec=50)
    # 8 bars @ 60 = 32 с, 2×=64 > 50 -> fallback 4 bars = 16 с, 2×=32, 3×=48, 4×=64>50
    check(bars == 4 and choices == [2, 3], "fallback to 4-bar loop when 8-bar 2× exceeds cap", f"{bars} {choices}")

    unit_path = os.path.join(tmp, "unit.wav")
    path, bars = generate_loop("house", 124, unit_path, seed=4242)
    unit = AudioSegment.from_wav(unit_path)
    n_samples = loop_length_samples(124, bars)
    check(abs(int(unit.frame_count()) - n_samples) <= 1, "unit loop exact sample length")

    for n in (2, 3, 5):
        out = os.path.join(tmp, f"rep{n}.wav")
        generate_loop_repeats("house", 124, out, seed=4242, repeats=n, bars=bars)
        seg = AudioSegment.from_wav(out)
        expect_frames = n_samples * n
        expect_sec = bars * n * 240 / 124
        len_ok = abs(int(seg.frame_count()) - expect_frames) <= 1
        peak = seg.max / seg.max_possible_amplitude
        check(len_ok and 0.3 < peak < 1.0,
              f"loop ×{n} exact length {expect_sec:.3f}s",
              f"frames {int(seg.frame_count())}/{expect_frames} peak {peak:.2f}")
        # первые N-1 копий побитно совпадают с единицей (фейд только в конце)
        u = np.array(unit.get_array_of_samples(), dtype=np.int16)
        x = np.array(seg.get_array_of_samples(), dtype=np.int16)
        copies_ok = all(np.array_equal(x[i * len(u):(i + 1) * len(u)], u) for i in range(n - 1))
        # последний кусок совпадает, кроме зоны фейда
        last = x[(n - 1) * len(u): n * len(u)]
        fade_samples = int(round(0.6 * SAMPLE_RATE))  # FADE_OUT_MS по умолчанию 600
        head = len(u) - fade_samples - 100
        last_ok = head > 1000 and np.array_equal(last[:head], u[:head])
        check(copies_ok, f"loop ×{n}: first {n-1} copies identical to unit")
        check(last_ok, f"loop ×{n}: last copy matches unit before fade-out")
        # стыки бесшовные: скачок на границе как у единичного лупа
        typ = float(np.percentile(np.abs(np.diff(u.astype(np.float64))), 95))
        peak_v = float(np.max(np.abs(u)) + 1)
        seams_ok = True
        max_jump = 0
        for i in range(1, n):
            jump = abs(int(x[i * len(u)]) - int(x[i * len(u) - 1]))
            max_jump = max(max_jump, jump)
            if jump > max(0.12 * peak_v, typ * 10, 2000):
                seams_ok = False
        check(seams_ok, f"loop ×{n} seamless joins", f"max jump {max_jump:.0f}")

    # один и тот же seed+N — один и тот же файл
    a, b = os.path.join(tmp, "r3a.wav"), os.path.join(tmp, "r3b.wav")
    generate_loop_repeats("techno", 128, a, seed=7, repeats=3)
    generate_loop_repeats("techno", 128, b, seed=7, repeats=3)
    check(corr(AudioSegment.from_wav(a), AudioSegment.from_wav(b)) > 0.9999, "same seed+N loop is reproducible")
    # рецепт с repeats восстанавливает ту же длину
    from audio.mixer import render_recipe
    rec = os.path.join(tmp, "recipe_loop.wav")
    bars = loop_bars_for_bpm(128)
    render_recipe(
        dict(kind="loop", style="techno", bpm=128, seed=7, duration=int(round(bars * 3 * 240 / 128)),
             meta={"bars": bars, "repeats": 3}),
        rec,
    )
    check(abs(int(AudioSegment.from_wav(rec).frame_count()) - loop_length_samples(128, bars) * 3) <= 1,
          "render_recipe restores loop ×N length")


async def test_loop_handlers(tmp):
    print("\n== Луп × N: обработчики (выбор, сборка, бесплатность) ==")
    from handlers import mixer as mx
    from handlers.common import beat_caption

    cwd = os.getcwd()
    work = os.path.join(tmp, "work_loop")
    os.makedirs(work)
    os.chdir(work)
    try:
        db.DB_PATH = os.path.join(work, "loop.db")
        await db.init_db()
        U = 501
        await db.get_or_create_user(U)
        os.makedirs("tracks", exist_ok=True)
        path = "tracks/beat.ogg"
        wav = os.path.join(work, "t.wav")
        generate_beat("house", 124, wav, 8, 4242)
        wav_to_ogg(wav, path, "Тихая ночь", seed=4242)
        beat_id = await db.save_track(U, "house", 124, path, title="Тихая ночь", seed=4242, duration=8, kind="beat")

        # кнопка лупа в меню трека открывает выбор повторов
        cb = await run(mx.mixer_open, f"mx_o_{beat_id}", U)
        datas = all_callback_data(cb.message.log[-1][2])
        check("loop_house_124_8_4242" in datas, "opened beat has 🔁 Луп with picker callback")

        cb = await run(mx.loop_entry, "loop_house_124_8_4242", U, audio_message=True)
        kind, text, markup = cb.message.log[-1]
        datas = all_callback_data(markup)
        bars, choices = loop_repeat_choices(124)
        expect = {f"loop_house_124_8_4242_{n}" for n in choices} | {"loopx"}
        check(kind in ("answer", "edit") and "Луп" in text and expect <= set(datas),
              "loop picker shows 2×..5× and back", f"{datas}")
        longest = max(len(d.encode()) for d in datas)
        check(longest <= 64, "loop picker callback_data <= 64 bytes", f"max {longest}")

        # отмена
        cb = await run(mx.loop_cancel, "loopx", U)
        check("отменён" in cb.message.log[-1][1], "loop cancel message")

        # недоступный N
        cb = await run(mx.loop_entry, "loop_house_124_8_4242_9", U)
        check(cb.alerts, "invalid repeat count rejected")

        before = await db.count_tracks(U)
        rem_before = (await db.check_daily_limit(U))[1]
        access_before = await db.mixer_access(U)
        cb = await run(mx.loop_entry, "loop_house_124_8_4242_3", U, audio_message=True)
        audio = [e for e in cb.message.log if e[0] == "audio"]
        cap = audio[0][1]["caption"] if audio else ""
        title = audio[0][1]["title"] if audio else ""
        check(len(audio) == 1 and title.endswith("(Loop ×3)") and " × 3" in cap
              and "сек" in cap and "Δ Delta Lab" in cap,
              "loop ×3 delivered: title '(Loop ×N)', caption bars×N + seconds, authorship",
              f"title={title!r}")
        total = bars * 3 * 240 / 124
        check(abs((audio[0][1]["duration"] or 0) - round(total)) <= 1, "telegram duration is total seconds")
        row = (await db.list_tracks(U, 1, 0))[0]
        check(row["kind"] == "loop" and row["meta"].get("repeats") == 3 and row["meta"].get("bars") == bars
              and await db.count_tracks(U) == before + 1, "loop ×3 saved to history as kind=loop")
        loop_datas = all_callback_data(audio[0][2])
        check(f"mx_v_{row['id']}" in loop_datas,
              "loop result 🎤 Голос points at the loop, not the 8 s beat")
        check(f"mx_lay_{row['id']}" in loop_datas and f"mx_lay_{beat_id}" not in loop_datas,
              "loop result 🎚 Пульт opens the loop's own desk (not the beat desk)")
        check((await db.check_daily_limit(U))[1] == rem_before and await db.mixer_access(U) == access_before,
              "loop stays free: daily limit and mixer trial untouched")
        # повтор той же склейки не дублирует запись
        cb = await run(mx.loop_entry, "loop_house_124_8_4242_3", U, audio_message=True)
        check(await db.count_tracks(U) == before + 1, "same seed+repeats not duplicated in history")
        # другой N — новая запись
        cb = await run(mx.loop_entry, "loop_house_124_8_4242_2", U, audio_message=True)
        check(await db.count_tracks(U) == before + 2, "different N is a separate history row")

        # после израсходованной попытки луп всё ещё бесплатен
        await db.reserve_mixer_trial(U)
        check(await db.mixer_access(U) == "locked", "trial reserved before free loop")
        rem = (await db.check_daily_limit(U))[1]
        cb = await run(mx.loop_entry, "loop_house_124_8_4242_4", U, audio_message=True)
        audio = [e for e in cb.message.log if e[0] == "audio"]
        check(len(audio) == 1 and audio[0][1]["title"].endswith("(Loop ×4)")
              and await db.mixer_access(U) == "locked"
              and (await db.check_daily_limit(U))[1] == rem,
              "loop remains free after mixer trial is used")

        # открыть луп из истории (файл удалили) — пересборка по рецепту
        loop_row = [t for t in await db.list_tracks(U, 10, 0) if t["kind"] == "loop" and t["meta"].get("repeats") == 3][0]
        os.remove(loop_row["file_path"])
        cb = await run(mx.mixer_open, f"mx_o_{loop_row['id']}", U)
        check(cb.message.log[-1][0] == "audio" and os.path.exists(loop_row["file_path"])
              and " × 3" in cb.message.log[-1][1]["caption"],
              "loop ×N regenerated from recipe after missing file")
        all_open = []
        for ev in cb.message.log:
            if ev[0] == "audio":
                all_open += all_callback_data(ev[2])
            elif ev[0] in ("answer", "edit") and ev[2] is not None:
                all_open += all_callback_data(ev[2])
        check(f"mx_v_{loop_row['id']}" in all_open, "opened loop from history has 🎤 Голос on the loop id")

        # hip-hop в callback (дефис) и лимит 64 байт на запуск
        cbdata = "loop_hip-hop_200_30_2147483647_5"
        check(len(cbdata.encode()) <= 64 and mx._parse_loop_callback(cbdata)[0] == "run",
              "hip-hop loop ×5 callback parses and fits 64 bytes", f"{len(cbdata.encode())} bytes")
    finally:
        os.chdir(cwd)



async def test_loop_voice_flow(tmp):
    """Сквозной сценарий через обработчики: луп ×4 8-секундного бита + голос 3 с по всем путям UI."""
    print("\n== Луп ×4 + голос: все пути UI, длина результата ==")
    import time
    from handlers import mixer as mx

    cwd = os.getcwd()
    work = os.path.join(tmp, "work_loopvoice")
    os.makedirs(work)
    os.chdir(work)
    try:
        db.DB_PATH = os.path.join(work, "lv.db")
        await db.init_db()
        U = 7001
        db.ADMIN_IDS.add(U)  # без Pass/лимитов: проверяем длину, а не пэйволл
        os.makedirs("tracks", exist_ok=True)
        style, bpm, seed = "house", 200, 4242
        wav = os.path.join(work, "t.wav")
        generate_beat(style, bpm, wav, 8, seed)
        wav_to_ogg(wav, "tracks/lv_beat.ogg", "Тихая ночь", seed=seed)
        beat_id = await db.save_track(U, style, bpm, "tracks/lv_beat.ogg", title="Тихая ночь",
                                      seed=seed, duration=8, kind="beat")
        voice_ogg = os.path.join(work, "in_voice.ogg")
        synth_voice(3.0).export(voice_ogg, format="ogg", codec="libopus")
        voice_item = SimpleNamespace(file_size=30000, duration=3, mime_type="audio/ogg", file_name=None)

        # 1) луп ×4 через обработчик, как в чате
        cb = await run(mx.loop_entry, f"loop_{style}_{bpm}_8_{seed}_4", U, audio_message=True)
        audio = [e for e in cb.message.log if e[0] == "audio"]
        loop_msg_markup = audio[0][2]
        bars, _ = loop_repeat_choices(bpm)
        loop_frames = loop_length_samples(bpm, bars) * 4
        loop_ms = loop_frames * 1000.0 / SAMPLE_RATE
        loop_row = await db.find_loop_track(U, seed, 4)
        check(loop_row and loop_row["meta"].get("repeats") == 4 and loop_row["meta"].get("bars") == bars
              and loop_row["seed"] == seed and loop_row["kind"] == "loop",
              "loop ×4 row has seed, bars and repeats in DB", str(loop_row and loop_row["meta"]))
        check(abs(loop_ms / 1000 - 38.4) < 0.01 and loop_ms > 8000 * 4,
              "loop ×4 is much longer than the 8 s beat", f"{loop_ms / 1000:.2f} s")
        loop_id = loop_row["id"]
        base = mx.voice_base(loop_row)
        check(base["kind"] == "loop" and base["repeats"] == 4 and base["bars"] == bars,
              "voice_base keeps loop recipe (kind, bars, repeats)", str(base))

        async def record_and_mix(start_data, code, label, expect_ms, keep_session=False):
            """mx_v_* → запись голоса → mx_ef_<эффект> → длина сохранённого результата."""
            cb = await run(mx.mixer_voice_start, start_data, U, audio_message=True)
            check(U in mx.VOICE_PENDING, f"{label}: voice prompt shown", str(cb.alerts))
            target = mx.VOICE_PENDING[U][0]
            m = FakeVoiceMessage(U, voice_ogg, voice=voice_item)
            await mx.mixer_voice_receive(m)
            check(mx.VOICE_SESSION.get(U, {}).get("track_id") == target,
                  f"{label}: session keeps the same track id", f"{target}")
            before = await db.count_tracks(U)
            cb = await run(mx.mixer_voice_effect, f"mx_ef_{code}", U, audio_message=True)
            audio = [e for e in cb.message.log if e[0] == "audio"]
            row = (await db.list_tracks(U, 1, 0))[0]
            ok = len(audio) == 1 and row["kind"] == "voice" and await db.count_tracks(U) == before + 1
            seg = AudioSegment.from_file(row["file_path"]) if ok else None
            got = len(seg) if seg else -1
            check(ok and abs(got - expect_ms) <= 60,
                  f"{label}: output length == saved loop ({expect_ms / 1000:.2f} s)",
                  f"got {got} ms, parent {row.get('parent_id')}, msg={cb.message.log[-1][1] if not audio else ''}")
            if ok:
                check(row["parent_id"] == target and abs((audio[0][1]["duration"] or 0) - round(expect_ms / 1000)) <= 1,
                      f"{label}: parent is the loop, telegram duration ≈ loop")
            return row

        # 2) кнопка «🎤 Голос» под сообщением лупа
        voice_btn = [d for d in all_callback_data(loop_msg_markup) if d.startswith("mx_v_")]
        check(voice_btn == [f"mx_v_{loop_id}"], "loop message 🎤 Голос targets the loop id", str(voice_btn))
        for code in FX_CODES:
            await record_and_mix(voice_btn[0], code, f"loop msg Голос, effect {code}", loop_ms)

        # 3) «🎚 Пульт» под сообщением лупа → пульт лупа → «🎤 Голос»
        pult = [d for d in all_callback_data(loop_msg_markup) if d.startswith("mx_lay_") or d == "mx_l_0"]
        check(pult == [f"mx_lay_{loop_id}"], "loop message 🎚 Пульт targets the loop id", str(pult))
        cb = await run(mx.mixer_pick_layer, pult[0], U, audio_message=True)
        desk = all_callback_data(cb.message.log[-1][2])
        check(f"mx_v_{loop_id}" in desk and f"mx_v_{beat_id}" not in desk,
              "loop desk offers 🎤 Голос on the loop (not on the 8 s beat)", str(desk))
        check({f"mx_y_{loop_id}_{k}" for k in LAYER_KINDS} <= set(desk) and not any(f"_{beat_id}_" in d for d in desk),
              "loop desk layer buttons target the loop (not the beat)", str(desk))
        check(all(len(d.encode()) <= 64 for d in desk), "loop desk callback_data <= 64 bytes")
        await record_and_mix(f"mx_v_{loop_id}", "n", "loop Пульт → Голос", loop_ms)
        # пульт самого бита — голос и дорожки там на бит (8 с), это осознанно
        cb = await run(mx.mixer_pick_layer, f"mx_lay_{beat_id}", U, audio_message=True)
        beat_desk = all_callback_data(cb.message.log[-1][2])
        check(f"mx_v_{beat_id}" in beat_desk, "beat desk 🎤 Голос targets the beat")

        # 4) из истории: список → открыть луп → «🎤 Голос»
        hist, page = [], 0
        while f"mx_o_{loop_id}" not in hist and page < 10:
            cb = await run(mx.mixer_list, f"mx_l_{page}", U)
            hist = all_callback_data(cb.message.log[-1][2])
            page += 1
        check(f"mx_o_{loop_id}" in hist, "history lists the loop", f"pages checked {page}")
        cb = await run(mx.mixer_open, f"mx_o_{loop_id}", U)
        opened = [d for e in cb.message.log if e[0] in ("audio", "answer", "edit") and e[-1] is not None
                  for d in all_callback_data(e[-1])]
        check(f"mx_v_{loop_id}" in opened, "history: opened loop has 🎤 Голос on the loop", str(opened))
        await record_and_mix(f"mx_v_{loop_id}", "r", "history loop → Голос", loop_ms)

        # 5) «🔄 Другой эффект» после голоса: длина прежняя, голос не записывается заново
        cb = await run(mx.mixer_voice_reeffect, "mx_ee", U, audio_message=True)
        check("mx_ef_a" in all_callback_data(cb.message.log[-1][2]), "re-effect picker lists Автотюн")
        for code in ("a", "b", "d"):
            cb = await run(mx.mixer_voice_effect, f"mx_ef_{code}", U, audio_message=True)
            row = (await db.list_tracks(U, 1, 0))[0]
            got = len(AudioSegment.from_file(row["file_path"]))
            check(row["kind"] == "voice" and row["parent_id"] == loop_id and abs(got - loop_ms) <= 60,
                  f"re-effect {code} keeps the loop length", f"{got} ms vs {loop_ms:.0f}")

        # 6) голос под обычным битом по-прежнему даёт длину бита
        row = await record_and_mix(f"mx_v_{beat_id}", "n", "beat Голос", 8000)

        # 7) тот же луп, повторно открытый из истории после удаления файла
        os.remove(loop_row["file_path"])
        cb = await run(mx.mixer_open, f"mx_o_{loop_id}", U)
        check(os.path.exists(loop_row["file_path"]), "loop regenerated from recipe for voice flow")
        await record_and_mix(f"mx_v_{loop_id}", "a", "regenerated loop → Голос (autotune)", loop_ms)
    finally:
        db.ADMIN_IDS.discard(7001)
        os.chdir(cwd)


async def test_loop_layers_flow(tmp):
    """Луп ×4 → дорожка Бас → дорожка Перкуссия → голос (все эффекты, в т.ч. автотюн): длина всегда как у лупа."""
    print("\n== Луп ×4 → слои → голос: длина = луп на каждом шаге ==")
    from handlers import mixer as mx

    cwd = os.getcwd()
    work = os.path.join(tmp, "work_looplayers")
    os.makedirs(work)
    os.chdir(work)
    try:
        db.DB_PATH = os.path.join(work, "ll.db")
        await db.init_db()
        U = 7101
        db.ADMIN_IDS.add(U)
        os.makedirs("tracks", exist_ok=True)
        style, bpm, seed = "house", 200, 4242
        wav = os.path.join(work, "t.wav")
        generate_beat(style, bpm, wav, 8, seed)
        wav_to_ogg(wav, "tracks/ll_beat.ogg", "Тихая ночь", seed=seed)
        beat_id = await db.save_track(U, style, bpm, "tracks/ll_beat.ogg", title="Тихая ночь",
                                      seed=seed, duration=8, kind="beat")
        voice_ogg = os.path.join(work, "in_voice.ogg")
        synth_voice(3.0).export(voice_ogg, format="ogg", codec="libopus")
        voice_item = SimpleNamespace(file_size=30000, duration=3, mime_type="audio/ogg", file_name=None)

        cb = await run(mx.loop_entry, f"loop_{style}_{bpm}_8_{seed}_4", U, audio_message=True)
        loop_row = await db.find_loop_track(U, seed, 4)
        bars, _ = loop_repeat_choices(bpm)
        loop_ms = loop_length_samples(bpm, bars) * 4 * 1000.0 / SAMPLE_RATE
        loop_id = loop_row["id"]

        async def ogg_len(row):
            return len(AudioSegment.from_file(row["file_path"]))

        async def newest():
            return (await db.list_tracks(U, 1, 0))[0]

        # шаг 1: Пульт лупа → Бас
        cb = await run(mx.mixer_pick_layer, f"mx_lay_{loop_id}", U, audio_message=True)
        check(f"mx_y_{loop_id}_bass" in all_callback_data(cb.message.log[-1][2]), "loop desk offers layers on the loop")
        cb = await run(mx.mixer_run_layer, f"mx_y_{loop_id}_bass", U, audio_message=True)
        audio = [e for e in cb.message.log if e[0] == "audio"]
        l1 = await newest()
        check(len(audio) == 1 and l1["kind"] == "layer" and l1["meta"]["base"].get("kind") == "loop"
              and l1["meta"]["base"].get("repeats") == 4 and l1["parent_id"] == loop_id,
              "layer on loop stores loop recipe (kind=loop, repeats=4)", str(l1["meta"]["base"]))
        got = await ogg_len(l1)
        check(abs(got - loop_ms) <= 60, "loop + Бас keeps full loop ×4 length", f"{got} vs {loop_ms:.0f} ms")
        check(abs((audio[0][1]["duration"] or 0) - round(loop_ms / 1000)) <= 1, "telegram duration of layered loop ≈ loop")
        menu1 = all_callback_data(audio[0][2])
        check(f"mx_lay_{l1['id']}" in menu1 and menu1.count(f"mx_lay_{l1['id']}") == 2,
              "layered loop: ➕ Ещё дорожка and 🎚 Пульт both open the loop desk", str(menu1))

        # шаг 2: ещё дорожка на результате (цепочка) → Перкуссия
        cb = await run(mx.mixer_pick_layer, f"mx_lay_{l1['id']}", U, audio_message=True)
        desk = all_callback_data(cb.message.log[-1][2])
        check({f"mx_y_{l1['id']}_{k}" for k in LAYER_KINDS} <= set(desk) and f"mx_v_{l1['id']}" in desk,
              "chained loop desk offers layers + voice on the layered loop")
        cb = await run(mx.mixer_run_layer, f"mx_y_{l1['id']}_perc", U, audio_message=True)
        l2 = await newest()
        got = await ogg_len(l2)
        check(l2["kind"] == "layer" and [x["kind"] for x in l2["meta"]["layers"]] == ["bass", "perc"]
              and abs(got - loop_ms) <= 60,
              "loop + Бас + Перкуссия keeps full loop ×4 length", f"{got} vs {loop_ms:.0f} ms")
        check(l2["title"].endswith("+ Бас + Перкуссия") and "Loop ×4" in l2["title"], "chain title accumulates layers", l2["title"])

        # слои реально слышны: отличается от чистого лупа
        a = AudioSegment.from_file(loop_row["file_path"]) if os.path.exists(loop_row["file_path"]) else None
        if a is not None:
            b = AudioSegment.from_file(l2["file_path"])
            check(residual(b[:20000], a[:20000]) > 0.05, "layers audibly change the loop")

        # из истории после потери файла — пересборка с теми же слоями и длиной
        os.remove(l2["file_path"])
        cb = await run(mx.mixer_open, f"mx_o_{l2['id']}", U)
        check(os.path.exists(l2["file_path"]) and abs(await ogg_len(l2) - loop_ms) <= 60,
              "layered loop regenerated from recipe keeps loop length")

        # шаг 3: голос на цепочке — каждый эффект, включая автотюн
        for code in FX_CODES:
            cb = await run(mx.mixer_voice_start, f"mx_v_{l2['id']}", U, audio_message=True)
            m = FakeVoiceMessage(U, voice_ogg, voice=voice_item)
            await mx.mixer_voice_receive(m)
            cb = await run(mx.mixer_voice_effect, f"mx_ef_{code}", U, audio_message=True)
            v = await newest()
            got = await ogg_len(v)
            check(v["kind"] == "voice" and v["parent_id"] == l2["id"] and abs(got - loop_ms) <= 60,
                  f"loop + Бас + Перк + Голос (effect {code}) keeps loop length", f"{got} vs {loop_ms:.0f} ms")
        # «Другой эффект» на том же голосе
        cb = await run(mx.mixer_voice_effect, "mx_ef_a", U, audio_message=True)
        v = await newest()
        check(abs(await ogg_len(v) - loop_ms) <= 60, "re-effect autotune on layered loop keeps loop length")

        # Пульт под результатом голоса недоступен для слоёв; голос на слое одного бита не затронут
        cb = await run(mx.mixer_run_layer, f"mx_y_{beat_id}_pad", U, audio_message=True)
        lb = await newest()
        check(lb["kind"] == "layer" and abs(await ogg_len(lb) - 8000) <= 60, "layer on a plain beat stays 8 s")
    finally:
        db.ADMIN_IDS.discard(7101)
        os.chdir(cwd)


def test_loop_layers_audio(tmp):
    print("\n== Луп + дорожки: точная длина и стыки ==")
    bars = loop_bars_for_bpm(124)
    n_samples = loop_length_samples(124, bars)
    layers = [new_layer("bass"), new_layer("perc"), new_layer("pad")]
    out = os.path.join(tmp, "loop_layers.wav")
    generate_loop_repeats("house", 124, out, seed=4242, repeats=3, bars=bars, layers=layers)
    seg = AudioSegment.from_wav(out)
    check(abs(int(seg.frame_count()) - n_samples * 3) <= 1 and 0.3 < seg.max / seg.max_possible_amplitude < 1.0,
          "layered loop ×3 exact sample length", f"{int(seg.frame_count())}/{n_samples * 3}")
    x = np.array(seg.get_array_of_samples(), dtype=np.float64)
    jumps = [abs(x[i * n_samples] - x[i * n_samples - 1]) for i in (1, 2)]
    check(max(jumps) < 3000, "layered loop seams have no click", f"jumps {jumps}")
    again = os.path.join(tmp, "loop_layers2.wav")
    generate_loop_repeats("house", 124, again, seed=4242, repeats=3, bars=bars, layers=layers)
    check(corr(AudioSegment.from_wav(again), seg) > 0.9999, "layered loop is reproducible from recipe")
    plain = os.path.join(tmp, "loop_plain.wav")
    generate_loop_repeats("house", 124, plain, seed=4242, repeats=3, bars=bars)
    check(residual(seg, AudioSegment.from_wav(plain)) > 0.05, "layers differ from the plain loop")
    rec = os.path.join(tmp, "loop_layers_recipe.wav")
    base = {"kind": "loop", "style": "house", "bpm": 124, "seed": 4242, "duration": 46, "bars": bars, "repeats": 3}
    add_layers(base, layers, rec)
    check(abs(int(AudioSegment.from_wav(rec).frame_count()) - n_samples * 3) <= 1
          and corr(AudioSegment.from_wav(rec), seg) > 0.9999,
          "add_layers(loop base) matches generate_loop_repeats(layers)")


async def test_share(tmp):
    print("\n== 📤 Отправить: чистое имя, обложка, подпись ==")
    import subprocess
    from handlers import mixer as mx
    import config

    cases = {
        "Ритм неоновых волн": "Ритм неоновых волн",
        "Ритм неоновых волн (Loop ×4)": "Ритм неоновых волн",
        "Ритм неоновых волн (Loop ×3) + Бас + Перкуссия": "Ритм неоновых волн",
        "Тихая ночь + Пэд": "Тихая ночь",
        "Тихая ночь + Голос (Автотюн)": "Тихая ночь",
        "Тихая ночь + Голос (Тёмный властелин)": "Тихая ночь",
        "Тихая ночь (Loop ×5) + Бас + Голос (Робот)": "Тихая ночь",
        "Тихая ночь × Дождь у моря": "Тихая ночь",
    }
    bad = {k: clean_title(k) for k, v in cases.items() if clean_title(k) != v}
    check(not bad, "clean_title strips (Loop ×N), + слои, + Голос (эффект), микс A × B", str(bad))

    thumb = cover_thumbnail(config.COVER_PATH)
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0", thumb], capture_output=True, text=True).stdout.strip()
    w, h = (int(v) for v in probe.split(","))
    check(thumb and max(w, h) <= 320 and os.path.getsize(thumb) < 200 * 1024,
          "cover thumbnail ≤320 px JPEG <200 KB", f"{w}x{h} {os.path.getsize(thumb)} B")
    big = os.path.join(tmp, "big_cover.jpg")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", config.COVER_PATH, "-vf", "scale=1600:1600", big], check=True)
    t2 = cover_thumbnail(big)
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0", t2], capture_output=True, text=True).stdout.strip()
    w, h = (int(v) for v in probe.split(","))
    check(max(w, h) <= 320 and os.path.getsize(t2) < 200 * 1024, "large cover is shrunk at runtime", f"{w}x{h}")
    check(cover_thumbnail(os.path.join(tmp, "missing.jpg")) is None, "missing cover → no thumbnail, no crash")

    cap = share_caption("Тихая ночь (Loop ×4) + Бас")
    check(cap.startswith("🎵 <b>Тихая ночь</b>") and "@BeatLabDe_bot" in cap and "Лаборатория Δ Delta Lab" in cap and SHARE_CAPTION in cap,
          "share_caption starts with 🎵 clean name", cap)
    wav = os.path.join(tmp, "share_src.wav")
    generate_beat("house", 124, wav, 8, 7)
    mp3 = os.path.join(tmp, "share_out.mp3")
    export_share_mp3(wav, mp3, "Стекло тени", config.COVER_PATH)
    tags = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=title,artist",
                           "-of", "default=nw=1", mp3], capture_output=True, text=True).stdout
    pic = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                          "-show_entries", "stream=codec_type:stream_disposition=attached_pic",
                          "-of", "default=nw=1", mp3], capture_output=True, text=True).stdout
    check("title=Стекло тени" in tags and "Delta Lab" in tags and "attached_pic=1" in pic,
          "export_share_mp3 writes ID3 title/artist and APIC cover", (tags + pic).strip())
    os.remove(mp3)  # файл уже закрыт (Windows)
    check(not os.path.exists(mp3), "export_share_mp3 leaves the file closed (can be deleted)")

    cwd = os.getcwd()
    work = os.path.join(tmp, "work_share")
    os.makedirs(work)
    os.chdir(work)
    try:
        db.DB_PATH = os.path.join(work, "sh.db")
        await db.init_db()
        U, OTHER = 7201, 7202
        await db.get_or_create_user(U)
        os.makedirs("tracks", exist_ok=True)
        wav = os.path.join(work, "t.wav")

        async def mk(kind, title, seed, **kw):
            path = f"tracks/{kind}_{seed}.ogg"
            generate_beat("house", 124, wav, 8, seed)
            wav_to_ogg(wav, path, title, seed=seed)
            return await db.save_track(U, "house", 124, path, title=title, seed=seed, duration=8, kind=kind, **kw)

        ids = {
            "beat": await mk("beat", "Тихая ночь", 1),
            "loop": await mk("loop", "Тихая ночь (Loop ×4)", 2, meta={"bars": 8, "repeats": 4}),
            "layer": await mk("layer", "Тихая ночь (Loop ×4) + Бас", 3,
                              meta={"base": {"kind": "loop", "style": "house", "bpm": 124, "seed": 3, "duration": 8,
                                             "bars": 8, "repeats": 2, "title": "Тихая ночь (Loop ×4)"},
                                    "layers": [new_layer("bass")]}),
            "mix": await mk("mix", "Тихая ночь × Дождь", 4,
                            meta={"a": {"style": "house", "bpm": 124, "duration": 8, "seed": 4},
                                  "b": {"style": "techno", "bpm": 128, "duration": 8, "seed": 5}, "mode": "d"}),
            "voice": await mk("voice", "Тихая ночь + Голос (Автотюн)", 6),
        }
        other = await db.save_track(OTHER, "house", 124, "x.ogg", title="Чужой", seed=9, duration=8)

        used_before = (await db.check_daily_limit(U))[1], await db.mixer_access(U)
        for kind, tid in ids.items():
            cb = await run(mx.mixer_share, f"mx_s_{tid}", U, audio_message=True)
            audio = [e for e in cb.message.log if e[0] == "audio"]
            ok = len(audio) == 1
            info = audio[0][1] if ok else {}
            markup = audio[0][2] if ok else None
            datas = [d for d in (all_callback_data(markup) if markup else []) if d]
            urls = [b.url for row in markup.inline_keyboard for b in row] if markup else []
            cap = info.get("caption") or ""
            check(ok and info["title"] == "Тихая ночь" and info["performer"] == "Лаборатория Δ Delta Lab",
                  f"share {kind}: clean title + Delta Lab performer", str(info.get("title")))
            check(ok and cap.startswith("🎵 <b>Тихая ночь</b>") and "@BeatLabDe_bot" in cap and "Лаборатория Δ Delta Lab" in cap
                  and SHARE_CAPTION in cap and info.get("parse_mode") == "HTML",
                  f"share {kind}: caption starts with 🎵 name, then authorship and invite", cap)
            check(ok and (info.get("filename") or "").endswith("Тихая ночь.mp3")
                  and (info.get("file") or "").endswith(".mp3"),
                  f"share {kind}: sent as '<poetic name>.mp3'", f"{info.get('filename')} {info.get('file')}")
            check(ok and info["thumbnail"] and os.path.getsize(info["thumbnail"]) < 200 * 1024,
                  f"share {kind}: cover thumbnail attached")
            check(ok and not datas and any("BeatLabDe_bot" in (u or "") for u in urls),
                  f"share {kind}: URL button to the bot, no mixer buttons", f"{urls} {datas}")
            if ok and info["file"]:
                tags = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                                       "format_tags=title,artist", "-of", "default=nw=1", info["file"]],
                                      capture_output=True, text=True).stdout
                check("title=Тихая ночь" in tags and "Delta Lab" in tags,
                      f"share {kind}: ID3 title and artist tags", tags.strip().replace("\n", " | "))
                pic = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                      "-show_entries", "stream=codec_type,codec_name:stream_disposition=attached_pic",
                                      "-of", "default=nw=1", info["file"]],
                                     capture_output=True, text=True).stdout
                check("codec_type=video" in pic and "attached_pic=1" in pic,
                      f"share {kind}: MP3 has embedded APIC cover", pic.strip().replace("\n", " | "))
        check((await db.check_daily_limit(U))[1] == used_before[0] and await db.mixer_access(U) == used_before[1],
              "share is free: no daily limit, no trial spent")
        # чужой трек
        cb = await run(mx.mixer_share, f"mx_s_{other}", U, audio_message=True)
        check(cb.alerts and not [e for e in cb.message.log if e[0] == "audio"], "share of someone else's track denied")
        # файл удалён и пересобрать нельзя (голос)
        os.remove((await db.get_track(ids["voice"], U))["file_path"])
        cb = await run(mx.mixer_share, f"mx_s_{ids['voice']}", U, audio_message=True)
        check("Отправить нечего" in cb.message.log[-1][1], "share of an unrecoverable voice track warns")
        # файл бита удалён, пересборка по seed
        os.remove((await db.get_track(ids["beat"], U))["file_path"])
        cb = await run(mx.mixer_share, f"mx_s_{ids['beat']}", U, audio_message=True)
        check([e for e in cb.message.log if e[0] == "audio"], "share rebuilds a deleted beat from its recipe")

        # кнопка есть на каждом результате
        seed_menu = mx.result_menu("house", 124, 8, 1, track_id=ids["beat"])
        loop_menu = mx.result_menu("house", 124, 8, 2, track_id=ids["beat"], voice_id=ids["loop"])
        check(f"mx_s_{ids['beat']}" in all_callback_data(seed_menu), "beat result has 📤 Отправить")
        check(f"mx_s_{ids['loop']}" in all_callback_data(loop_menu), "loop result 📤 Отправить targets the loop")
        for name, m in (("layer/mix", mx.result_menu_for(ids["layer"], True)),
                        ("voice", mx.result_menu_for(ids["voice"], False, re_effect=True)),
                        ("history", mx.track_menu(await db.get_track(ids["mix"], U)))):
            tid = {"layer/mix": ids["layer"], "voice": ids["voice"], "history": ids["mix"]}[name]
            d = all_callback_data(m)
            check(f"mx_s_{tid}" in d and all(len(x.encode()) <= 64 for x in d), f"{name} menu has 📤 Отправить, callback ≤ 64 bytes")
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
        test_loop_repeats_audio(tmp)
        asyncio.run(test_loop_handlers(tmp))
        asyncio.run(test_loop_voice_flow(tmp))
        test_loop_layers_audio(tmp)
        asyncio.run(test_loop_layers_flow(tmp))
        asyncio.run(test_share(tmp))
        test_voice_audio(tmp)
        asyncio.run(test_voice_handlers(tmp))
    clipped = [p for p in _pre_peaks if p >= 32767]
    check(not clipped, "no clipping before normalization in any render",
          f"{len(_pre_peaks)} renders, max {max(_pre_peaks)}")
    print("\nВсе проверки пульта пройдены" if not failed else f"\nОшибок: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
