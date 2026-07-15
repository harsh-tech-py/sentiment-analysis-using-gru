from flask import Flask, render_template, request
import tensorflow as tf
import pickle
import re
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# ==========================
# Load Model
# ==========================
model = tf.keras.models.load_model("model/gru_model.keras")

with open("model/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

MAX_SEQUENCE_LENGTH = 100


# ==========================
# Text Cleaning
# ==========================
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z ]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ==========================
# Prediction Function
# ==========================
def predict_sentiment(text):
    text = clean_text(text)

    sequence = tokenizer.texts_to_sequences([text])

    padded = pad_sequences(
        sequence,
        maxlen=MAX_SEQUENCE_LENGTH
    )

    prediction = model.predict(padded, verbose=0)[0][0]

    if prediction >= 0.5:
        sentiment = "Positive 😊"
        confidence = prediction * 100
    else:
        sentiment = "Negative 😞"
        confidence = (1 - prediction) * 100

    return sentiment, round(confidence, 2)


# ==========================
# Routes
# ==========================
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    text = request.form["text"]

    sentiment, confidence = predict_sentiment(text)

    return render_template(
        "index.html",
        text=text,
        sentiment=sentiment,
        confidence=confidence
    )


# ==========================
# Run
# ==========================
if __name__ == "__main__":
    app.run(debug=True)