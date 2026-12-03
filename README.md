# Telegram OCR Bot (Toza Matn O'quvchi)

Ushbu loyiha rasmlardagi so'zlarni yuqori aniqlikda aniqlab, faqatgina toza matn (plain text) ko'rinishida foydalanuvchiga qaytaradigan Telegram bot hisoblanadi. Tizim **CRNN (CNN + LSTM)** neyron tarmog'i va **CTC Loss** algoritmi yordamida yaratilgan.

## Loyiha tarkibi
* `ocr_bot.py` - Telegram botning asosiy kodi.
* `ocr_word_model.keras` - Rasmdagi to'liq so'zlarni aniqlashga mo'ljallangan neyron tarmoq modeli.
* `requirements.txt` - Loyiha uchun zarur bo'lgan Python kutubxonalari.
* `.gitignore` - GitHub-ga yuklanmaydigan fayllar ro'yxati.

## Ishga tushirish va o'rnatish

1. Ushbu loyihani local kompyuteringizga yuklab oling:
   ```bash
   git clone <Sizning-GitHub-Loyiha-Manzili>
   cd <Loyiha-Papka-Nomi>
   ```

2. Zarur kutubxonalarni o'rnating:
   ```bash
   pip install -r requirements.txt
   ```

3. `ocr_bot.py` fayli ichidagi `API_TOKEN` o'zgaruvchisiga o'zingizning Telegram Bot tokeningizni joylashtiring.

4. Botni ishga tushiring:
   ```bash
   python ocr_bot.py
   ```

## Muallif
[Sizning Ismingiz](https://github.com/SizningUsername)