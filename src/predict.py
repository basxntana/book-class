import joblib
from tensorflow.keras.models import load_model

from src import config
from src.preprocess import clean_texts, texts_to_padded_sequences


def load_artifacts():
    model = load_model(config.MODEL_PATH)
    tokenizer = joblib.load(config.TOKENIZER_PATH)
    label_encoder = joblib.load(config.LABEL_ENCODER_PATH)
    return model, tokenizer, label_encoder


def predict_genre(text, top_k=3):
    model, tokenizer, label_encoder = load_artifacts()
    cleaned = clean_texts([text])
    sequence = texts_to_padded_sequences(cleaned, tokenizer)
    probabilities = model.predict(sequence, verbose=0)[0]

    top_indices = probabilities.argsort()[::-1][:top_k]
    return [
        {
            "genre": label_encoder.inverse_transform([index])[0],
            "probability": float(probabilities[index]),
        }
        for index in top_indices
    ]
