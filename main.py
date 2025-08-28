import logging
import cv2
import numpy as np
import aiohttp
import os
from aiogram import Bot, Dispatcher, types, executor
from gfpgan import GFPGANer
from realesrgan import RealESRGANer

API_TOKEN = os.getenv("API_TOKEN")  # Railway env में set करना होगा

logging.basicConfig(level=logging.INFO)

bot = Bot(token=API_TOKEN)
dp = Dispatcher(bot)

# Load models (first time slow, then cached)
gfpgan = GFPGANer(model_path=None, upscale=2, arch='clean', channel_multiplier=2)
realesrgan = RealESRGANer(scale=2, model_path=None, model='RealESRGAN_x2plus')

@dp.message_handler(commands=['start'])
async def send_welcome(message: types.Message):
    await message.reply("👋 Hi! Send me a photo and I will enhance + retouch it like Remini ✨")

@dp.message_handler(content_types=["photo"])
async def handle_photo(message: types.Message):
    await message.reply("🔄 Processing your photo, please wait...")

    # Download image from Telegram
    photo = message.photo[-1]
    file = await bot.get_file(photo.file_id)
    file_path = file.file_path
    file_url = f"https://api.telegram.org/file/bot{API_TOKEN}/{file_path}"

    async with aiohttp.ClientSession() as session:
        async with session.get(file_url) as resp:
            img_bytes = await resp.read()

    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Step 1: Face Retouch using GFPGAN
    _, _, enhanced = gfpgan.enhance(img, has_aligned=False, only_center_face=False, paste_back=True)

    # Step 2: Upscale using RealESRGAN
    enhanced, _ = realesrgan.enhance(enhanced, outscale=2)

    # Save output
    out_path = "enhanced.png"
    cv2.imwrite(out_path, enhanced)

    # Send back result
    await message.reply_photo(open(out_path, "rb"), caption="✨ Enhanced & Retouched")

if __name__ == "__main__":
    executor.start_polling(dp, skip_updates=True)
