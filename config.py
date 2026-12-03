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
