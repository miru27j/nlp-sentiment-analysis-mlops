from fastapi import FastAPI
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = FastAPI()

model = tf.keras.models.load_model("sentiment_model.h5")
tokenizer = Tokenizer()
tokenizer.fit_on_texts(["good", "bad", "average"])

@app.post("/predict")
def predict(text: str):
    seq = tokenizer.texts_to_sequences([text])
    pad = pad_sequences(seq, maxlen=20)
    result = model.predict(pad)
    label = int(result.argmax())
    return {"sentiment": label}
