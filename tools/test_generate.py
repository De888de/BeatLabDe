"""
Проверка генерации без Telegram: все стили x все длины.
Запуск из корня проекта:  python tools/test_generate.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from pydub import AudioSegment  # noqa: E402

from audio.convert import wav_to_ogg  # noqa: E402
from audio.synth import VALID_LENGTHS, generate_beat  # noqa: E402
from config import BPM_MAX, BPM_MIN, VALID_STYLES  # noqa: E402

BPMS = {"techno": [120, 140], "hip-hop": [80, 100], "house": [118, 128]}
extra = [BPM_MIN, BPM_MAX]  # крайние значения BPM


def main():
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        for style in VALID_STYLES:
            for bpm in BPMS.get(style, [120]) + extra:
                for sec in VALID_LENGTHS:
                    wav = os.path.join(tmp, f"{style}_{bpm}_{sec}.wav")
                    ogg = wav[:-4] + ".ogg"
                    generate_beat(style, bpm, wav, sec)
                    wav_to_ogg(wav, ogg)
                    seg = AudioSegment.from_wav(wav)
                    ms = len(seg)
                    peak = seg.max / seg.max_possible_amplitude
                    ogg_ms = len(AudioSegment.from_file(ogg))
                    ok = (
                        abs(ms - sec * 1000) <= 1
                        and abs(ogg_ms - sec * 1000) <= 100
                        and 0.3 < peak < 1.0
                        and os.path.getsize(ogg) > 0
                    )
                    failed += not ok
                    print(f"{'OK  ' if ok else 'FAIL'} {style:8} {bpm:3} BPM {sec:2}s -> "
                          f"wav {ms} ms, ogg {ogg_ms} ms, peak {peak:.2f}")
    from audio.titles import (  # noqa: E402
        ADJECTIVES, NOUNS, generate_title, sanitize_filename, _as_adj, _as_noun,
    )
    rng = __import__("random").Random(42)
    titles = [generate_title(style, rng) for style in VALID_STYLES for _ in range(80)]
    adjs = [_as_adj(a) for a in ADJECTIVES]
    nouns = {_as_noun(n)["nom"]: _as_noun(n) for n in NOUNS}
    gender_ok = 0
    gender_n = 0
    for title in titles:
        parts = title.split()
        if len(parts) == 2 and parts[1] in nouns:
            noun = nouns[parts[1]]
            forms = {a["nom"][noun["gender"]] for a in adjs}
            if parts[0] in forms:
                gender_ok += 1
                gender_n += 1
            elif any(parts[0] == a["nom"][g] for a in adjs for g in "mfn"):
                gender_n += 1  # прилагательное есть, но род не совпал
        if not title or title != title.strip():
            failed += 1
            print("FAIL title empty/spaces:", repr(title))
    bad = sanitize_filename('A<>:"/\\|?*B')
    reserved = sanitize_filename("CON")
    if " " not in titles[0] or any(ch in bad for ch in '<>:"/\\|?*') or reserved.upper() == "CON":
        failed += 1
        print("FAIL sanitize", bad, reserved)
    if gender_n and gender_ok != gender_n:
        failed += 1
        print(f"FAIL gender agreement {gender_ok}/{gender_n}")
    unique = len(set(titles))
    print(f"titles: {len(titles)} generated, {unique} unique; gender {gender_ok}/{gender_n}")
    for style in VALID_STYLES:
        print(f"  {style}:", ", ".join(generate_title(style, rng) for _ in range(4)))


    import numpy as np  # noqa: E402
    from audio.convert import BOT_CREDIT  # noqa: E402

    def _corr(a, b):
        x = np.array(a.get_array_of_samples(), dtype=np.float64)
        y = np.array(b.get_array_of_samples(), dtype=np.float64)
        n = min(len(x), len(y))
        x, y = x[:n] - x[:n].mean(), y[:n] - y[:n].mean()
        return float(np.dot(x, y) / ((np.linalg.norm(x) * np.linalg.norm(y)) + 1e-12))

    with tempfile.TemporaryDirectory() as tmp2:
        p1 = os.path.join(tmp2, "s1.wav")
        p2 = os.path.join(tmp2, "s2.wav")
        generate_beat("house", 124, p1, 8, seed=4242)
        generate_beat("house", 124, p2, 8, seed=4242)
        same = _corr(AudioSegment.from_wav(p1), AudioSegment.from_wav(p2))
        print(f"same seed correlation: {same:.4f}")
        if same < 0.999:
            failed += 1
            print("FAIL same seed should be identical")

        for style, bpm in (("techno", 128), ("hip-hop", 90), ("house", 124)):
            segs = []
            for i in range(5):
                path = os.path.join(tmp2, f"var_{style}_{i}.wav")
                generate_beat(style, bpm, path, 8, seed=1000 + i * 17 + {'techno': 1, 'hip-hop': 2, 'house': 3}[style])
                segs.append(AudioSegment.from_wav(path))
            corrs = []
            for i in range(5):
                for j in range(i + 1, 5):
                    corrs.append(_corr(segs[i], segs[j]))
            mx, mn = max(corrs), min(corrs)
            ok = mx < 0.9
            failed += not ok
            print(f"{'OK  ' if ok else 'FAIL'} variety {style:8} {bpm} BPM  "
                  f"pair corr min={mn:.3f} max={mx:.3f}")

        # теги авторства в OGG
        ogg = os.path.join(tmp2, "meta.ogg")
        wav_to_ogg(p1, ogg, title="Тестовый дождь", seed=4242)
        import subprocess
        meta = subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries", "stream_tags:format_tags",
            "-of", "default=nw=1", ogg
        ], text=True)
        print("ogg tags:", meta.replace("\n", " | "))
        if "Delta Lab" not in meta or "BeatLabDe_bot" not in meta:
            failed += 1
            print("FAIL missing authorship tags")


    from audio.synth import generate_loop, loop_bars_for_bpm, loop_length_samples, SAMPLE_RATE  # noqa: E402

    def _seam_stats(seg):
        x = np.array(seg.get_array_of_samples(), dtype=np.float64)
        peak = float(np.max(np.abs(x)) + 1)
        jump = float(abs(x[0] - x[-1]))
        typ = float(np.percentile(np.abs(np.diff(x)), 95))
        # стык при склейке: соседние сэмплы вокруг границы loop+loop
        y = np.concatenate([x, x])
        mid = len(x)
        seam_jump = float(abs(y[mid] - y[mid - 1]))
        return jump, typ, peak, seam_jump

    with tempfile.TemporaryDirectory() as tmp3:
        cases = (("techno", 128), ("techno", 60), ("hip-hop", 90), ("hip-hop", 80), ("house", 124), ("house", 200))
        for style, bpm in cases:
            path = os.path.join(tmp3, f"loop_{style}_{bpm}.wav")
            out, bars = generate_loop(style, bpm, path, seed=77 + bpm)
            seg = AudioSegment.from_wav(path)
            n = loop_length_samples(bpm, bars)
            expected_sec = bars * 240 / bpm
            frames = int(seg.frame_count())
            # длина ровно bars*240/bpm (с точностью до 1 сэмпла)
            len_ok = abs(frames - n) <= 1 and abs(seg.duration_seconds - expected_sec) <= (1.5 / SAMPLE_RATE)
            jump, typ, peak, seam_jump = _seam_stats(seg)
            # скачок на границе небольшой относительно пика и типичной дельты
            seam_ok = seam_jump < max(0.12 * peak, typ * 10, 2000)
            ok = len_ok and seam_ok and 0.3 < (seg.max / seg.max_possible_amplitude) < 1.0
            failed += not ok
            print(
                f"{'OK  ' if ok else 'FAIL'} loop {style:8} {bpm:3} BPM  {bars} bars  "
                f"{seg.duration_seconds:.6f}s (expect {expected_sec:.6f})  "
                f"frames {frames}/{n}  seam {seam_jump:.0f} peak {peak:.0f}"
            )
            if not len_ok:
                print("   length fail")
            if not seam_ok:
                print("   seam fail", seam_jump, typ, peak)

        # тот же seed -> тот же луп
        a = os.path.join(tmp3, "la.wav")
        b = os.path.join(tmp3, "lb.wav")
        generate_loop("house", 124, a, seed=4242)
        generate_loop("house", 124, b, seed=4242)
        same = _corr(AudioSegment.from_wav(a), AudioSegment.from_wav(b))
        print(f"same seed loop correlation: {same:.4f}")
        if same < 0.999:
            failed += 1
            print("FAIL same seed loop should be identical")

    print("Все проверки пройдены" if not failed else f"Ошибок: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
