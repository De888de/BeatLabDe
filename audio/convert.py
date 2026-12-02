from pydub import AudioSegment

# Путь к ffmpeg (папка называется ffmpeg-9.1-essentials_build)
AudioSegment.converter = r"D:\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe"
AudioSegment.ffprobe = r"D:\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffprobe.exe"

def wav_to_ogg(wav_path: str, ogg_path: str):
    audio = AudioSegment.from_wav(wav_path)
    audio.export(ogg_path, format="ogg", codec="libvorbis", bitrate="128k")
    return ogg_path
