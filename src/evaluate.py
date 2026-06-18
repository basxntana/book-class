import argparse

import joblib
from tensorflow.keras.models import load_model

from src import config
from src.data_loader import load_book_genre_dataset
from src.metrics import compute_weighted_metrics, save_metrics
from src.train import save_evaluation_artifacts
from src.preprocess import clean_texts, texts_to_padded_sequences


def evaluate(data_path):
    model = load_model(config.MODEL_PATH)
    tokenizer = joblib.load(config.TOKENIZER_PATH)
    label_encoder = joblib.load(config.LABEL_ENCODER_PATH)

    df = load_book_genre_dataset(data_path)
    texts = clean_texts(df["text"].tolist())
    X = texts_to_padded_sequences(texts, tokenizer)
    y_true = label_encoder.transform(df["genre"].tolist())

    y_prob = model.predict(X)
    y_pred = y_prob.argmax(axis=1)

    metrics = compute_weighted_metrics(y_true, y_pred)
    save_metrics("LSTM", metrics, "lstm_evaluation_metrics.csv")
    save_evaluation_artifacts(y_true, y_pred, label_encoder, prefix="lstm_evaluation")
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate saved LSTM model.")
    parser.add_argument("--data-path", default=config.DEFAULT_DATA_PATH, help="Path ke CSV dataset.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = evaluate(args.data_path)
    for name, value in result.items():
        print(f"{name}: {value:.4f}")
