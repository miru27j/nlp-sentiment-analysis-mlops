import pandas as pd
from preprocessing import preprocess
from model import build_model

data = pd.read_csv("data/sample_text.csv")

X, tokenizer = preprocess(data["text"])
y = data["label"]

model = build_model()
model.fit(X, y, epochs=5)

model.save("sentiment_model.h5")
print("Model trained and saved")
