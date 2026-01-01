import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

model = tf.keras.models.load_model("sentiment_model.h5")

def predict_sentiment(tokenizer, text):
    seq = tokenizer.texts_to_sequences([text])
    pad = pad_sequences(seq, maxlen=20)
    pred = model.predict(pad)
    return pred.argmax()
