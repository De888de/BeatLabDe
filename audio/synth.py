from pydub import AudioSegment
from pydub.generators import Sine

SAMPLE_RATE = 44100

def generate_kick(duration_ms=200):
    kick = Sine(60).to_audio_segment(duration=duration_ms)
    return kick.fade_out(duration_ms // 2)

def generate_hihat(duration_ms=50):
    hihat = Sine(8000).to_audio_segment(duration=duration_ms)
    return (hihat.fade_out(duration_ms // 2)) - 20

def generate_snare(duration_ms=150):
    tone1 = Sine(200).to_audio_segment(duration=duration_ms)
    tone2 = Sine(400).to_audio_segment(duration=duration_ms)
    snare = tone1.overlay(tone2)
    return snare.fade_out(duration_ms // 2)

def generate_bass_note(freq=80, duration_ms=300):
    bass = Sine(freq).to_audio_segment(duration=duration_ms)
    return bass.fade_out(50)

def generate_beat(style: str, bpm: int, output_path: str):
    beat_ms = int(60000 / bpm)
    bar_ms = beat_ms * 4
    bar = AudioSegment.silent(duration=bar_ms, frame_rate=SAMPLE_RATE)

    kick = generate_kick()
    hihat = generate_hihat()
    snare = generate_snare()

    if style == "techno":
        for i in range(4):
            bar = bar.overlay(kick, position=i * beat_ms)
        for i in range(8):
            bar = bar.overlay(hihat, position=i * (beat_ms // 2))
        for i in [0, 2]:
            bar = bar.overlay(generate_bass_note(80, beat_ms // 2), position=i * beat_ms)
    elif style == "hip-hop":
        bar = bar.overlay(kick, position=0)
        bar = bar.overlay(kick, position=int(beat_ms * 2.5))
        bar = bar.overlay(snare, position=beat_ms)
        bar = bar.overlay(snare, position=beat_ms * 3)
        for i in range(8):
            bar = bar.overlay(hihat, position=i * (beat_ms // 2))
    elif style == "house":
        for i in range(4):
            bar = bar.overlay(kick, position=i * beat_ms)
        for i in range(4):
            bar = bar.overlay(hihat, position=i * beat_ms + beat_ms // 2)
        bar = bar.overlay(snare, position=beat_ms)
        bar = bar.overlay(snare, position=beat_ms * 3)

    track = bar * 4
    track = track.fade_in(100).fade_out(500)
    track.export(output_path, format="wav")
    return output_path
