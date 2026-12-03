
import telebot
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
from PIL import Image
import io

@tf.keras.utils.register_keras_serializable()
class CTCLayer(layers.Layer):
    def __init__(self, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.loss_fn = keras.backend.ctc_batch_cost
    def call(self, y_true, y_pred):
        batch_len = tf.cast(tf.shape(y_true)[0], dtype="int64")
        input_length = tf.cast(tf.shape(y_pred)[1], dtype="int64")
        label_length = tf.cast(tf.shape(y_true)[1], dtype="int64")
        input_length = input_length * tf.ones(shape=(batch_len, 1), dtype="int64")
        label_length = label_length * tf.ones(shape=(batch_len, 1), dtype="int64")
        loss = self.loss_fn(y_true, y_pred, input_length, label_length)
        self.add_loss(loss)
        return y_pred

# Modelni yuklash
model_path = 'ocr_word_model.keras'
full_model = tf.keras.models.load_model(model_path, custom_objects={'CTCLayer': CTCLayer}, compile=False)
prediction_model = keras.models.Model(
    inputs=full_model.inputs[0],
    outputs=full_model.get_layer(name='dense2').output
)

# Belgilar lug'ati
characters = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z']
char_to_num = layers.StringLookup(vocabulary=characters, mask_token=None)
num_to_char = layers.StringLookup(vocabulary=char_to_num.get_vocabulary(), mask_token=None, invert=True)

API_TOKEN = '9196142845:AAElieonv9NNqJZJafE7wJpq8beNcGex7_g'
bot = telebot.TeleBot(API_TOKEN)

def decode_batch_predictions(pred):
    input_len = np.ones(pred.shape[0]) * pred.shape[1]
    results = keras.backend.ctc_decode(pred, input_length=input_len, greedy=True)[0][0]
    output_text = []
    for res in results:
        res = tf.strings.reduce_join(num_to_char(res)).numpy().decode('utf-8')
        # Faqat toza matn qolishi uchun [UNK] va boshqa yordamchi belgilarni tozalaymiz
        clean_res = res.replace('[UNK]', '').replace('[blank]', '').strip()
        output_text.append(clean_res)
    return output_text

@bot.message_handler(commands=['start', 'help'])
def send_welcome(message):
    bot.reply_to(message, "Assalomu alaykum! Menga rasm yuboring, men undagi matnni oddiy tekst shaklida o'qib beraman.")

@bot.message_handler(content_types=['photo'])
def handle_photo(message):
    try:
        file_info = bot.get_file(message.photo[-1].file_id)
        downloaded_file = bot.download_file(file_info.file_path)

        # Rasmni modelga mos ravishda to'g'rilash (128x32, grayscale)
        image = Image.open(io.BytesIO(downloaded_file)).convert('L')
        image = image.resize((128, 32))
        img_array = np.array(image).T / 255.0
        img_array = np.expand_dims(img_array, axis=-1)
        img_array = np.expand_dims(img_array, axis=0)

        # Bashorat qilish
        preds = prediction_model.predict(img_array, verbose=0)
        decoded_text = decode_batch_predictions(preds)[0]

        # Agar matn topilmasa yoki bo'sh bo'lsa
        if not decoded_text:
            decoded_text = "Rasmdan hech qanday matnni aniqlab bo'lmadi."

        # Foydalanuvchiga faqat toza tekst ko'rinishida yuborish
        bot.send_message(message.chat.id, decoded_text)
    except Exception as e:
        bot.send_message(message.chat.id, f"Xato yuz berdi: {str(e)}")

bot.infinity_polling()
