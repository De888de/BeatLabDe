from aiogram import Bot
from aiogram.types import Message
from neonpay import create_neonpay, PaymentStage
from config import PASS_PRICE_STARS
from db import activate_subscription

neonpay = None

def setup_payments(bot: Bot, dp):
    global neonpay
    neonpay = create_neonpay(bot_instance=bot, dispatcher=dp)

    stage = PaymentStage(
        title="Beat Lab De Pass",
        description="30 дней безлимитных генераций + эксклюзивные инструменты",
        price=PASS_PRICE_STARS,
        label="Beat Lab De Pass",
    )
    neonpay.create_payment_stage("beat_lab_pass", stage)

    @neonpay.on_payment
    async def handle_payment(result):
        if result.status.value == "completed":
            await activate_subscription(result.user_id)
            await bot.send_message(
                result.user_id,
                "✅ **Beat Lab De Pass** активирован на 30 дней!\n"
                "Теперь у вас безлимитные генерации.",
                parse_mode="Markdown"
            )

    return neonpay
