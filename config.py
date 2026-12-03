import os
from dotenv import load_dotenv

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")

FREE_DAILY_LIMIT = 3

# ID админов без лимита (можно переопределить в .env: ADMIN_IDS=111,222)
ADMIN_IDS = {int(x) for x in os.getenv("ADMIN_IDS", "428792661").replace(" ", "").split(",") if x}
PASS_PRICE_STARS = 250
PASS_DURATION_DAYS = 30

VALID_STYLES = ["techno", "hip-hop", "house"]
BPM_MIN = 60
BPM_MAX = 200

# Обложка для кнопки «📤 Отправить» (миниатюра аудио). Можно заменить в .env: COVER_PATH=путь/к/картинке.jpg
# Относительный путь считается от папки проекта. При отправке картинка уменьшается до ≤320 px и <200 КБ.
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_cover = os.getenv("COVER_PATH", "assets/cover.jpg")
COVER_PATH = _cover if os.path.isabs(_cover) else os.path.join(_BASE_DIR, _cover)
BOT_URL = os.getenv("BOT_URL", "https://t.me/BeatLabDe_bot")
