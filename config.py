import os
from dotenv import load_dotenv

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")

FREE_DAILY_LIMIT = 3
PASS_PRICE_STARS = 250
PASS_DURATION_DAYS = 30

VALID_STYLES = ["techno", "hip-hop", "house"]
BPM_MIN = 60
BPM_MAX = 200
