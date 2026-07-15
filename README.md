# Sentiment Analysis using GRU

A Flask web application that predicts the sentiment of user text using a trained GRU (Gated Recurrent Unit) deep learning model built with TensorFlow/Keras.

## Features

- Binary Sentiment Classification
- GRU Neural Network
- Flask Backend
- Clean UI
- Confidence Score
- Fast Prediction

## Tech Stack

- Python
- Flask
- TensorFlow
- Keras
- HTML
- CSS

## Project Structure

```
Sentimental_analysis_using_rnn/
│
├── app.py
├── requirements.txt
├── README.md
│
├── model/
│   ├── gru_model.keras
│   └── tokenizer.pkl
│
├── templates/
│   └── index.html
│
└── static/
    └── style.css
```

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

Open:

```
http://127.0.0.1:5000
```

## Author

Harsh Vardhan