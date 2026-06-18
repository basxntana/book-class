import argparse

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Bidirectional, Dense, Dropout, Embedding, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)

from src import config
from src.dataset_split import load_and_split_dataset
from src.metrics import compute_weighted_metrics, save_metrics
from src.preprocess import (
    build_tokenizer,
    texts_to_padded_sequences,
)


def ensure_writable_output_dirs():
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)

    probe_path = config.MODEL_DIR / "write_test.tmp"
    try:
        probe_path.write_text("ok", encoding="utf-8")
        probe_path.unlink()
    except OSError as exc:
        raise OSError(
            f"Folder output model tidak bisa ditulis: {config.MODEL_DIR}. "
            "Pastikan folder ini ada dan tidak sedang dikunci aplikasi lain."
        ) from exc


def build_lstm_model(num_classes, vocab_size):
    model = Sequential(
        [
            Embedding(
                input_dim=vocab_size,
                output_dim=config.EMBEDDING_DIM,
                input_length=config.MAX_SEQUENCE_LENGTH,
            ),
            Bidirectional(LSTM(config.LSTM_UNITS, return_sequences=False)),
            Dropout(0.4),
            Dense(128, activation="relu"),
            Dropout(0.3),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_training_history(history, prefix="lstm"):
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="train")
    plt.plot(history.history["val_accuracy"], label="validation")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="validation")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(config.REPORT_DIR / f"{prefix}_training_history.png", dpi=160)
    plt.close()


def save_evaluation_artifacts(y_true, y_pred, label_encoder, prefix="lstm"):
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    labels = label_encoder.classes_

    report = classification_report(
        y_true,
        y_pred,
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(
        config.REPORT_DIR / f"{prefix}_classification_report.csv"
    )

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(max(8, len(labels) * 0.75), max(6, len(labels) * 0.65)))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Genre")
    plt.ylabel("Actual Genre")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(config.REPORT_DIR / f"{prefix}_confusion_matrix.png", dpi=160)
    plt.close()


def train(data_path, epochs, batch_size):
    ensure_writable_output_dirs()

    X_train_texts, X_test_texts, y_train, y_test, label_encoder = load_and_split_dataset(
        data_path
    )

    tokenizer = build_tokenizer(X_train_texts)
    X_train = texts_to_padded_sequences(X_train_texts, tokenizer)
    X_test = texts_to_padded_sequences(X_test_texts, tokenizer)

    vocab_size = min(config.MAX_WORDS, len(tokenizer.word_index) + 1)
    num_classes = len(label_encoder.classes_)
    model = build_lstm_model(num_classes=num_classes, vocab_size=vocab_size)

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    ensure_writable_output_dirs()
    model.save(str(config.MODEL_PATH))
    joblib.dump(tokenizer, str(config.TOKENIZER_PATH))
    joblib.dump(label_encoder, str(config.LABEL_ENCODER_PATH))
    joblib.dump(
        {
            "max_words": config.MAX_WORDS,
            "max_sequence_length": config.MAX_SEQUENCE_LENGTH,
            "classes": label_encoder.classes_.tolist(),
            "data_path": str(data_path),
        },
        str(config.METADATA_PATH),
    )

    y_prob = model.predict(X_test)
    y_pred = y_prob.argmax(axis=1)

    metrics = compute_weighted_metrics(y_test, y_pred)
    save_metrics("LSTM", metrics, "lstm_metrics.csv")
    save_evaluation_artifacts(y_test, y_pred, label_encoder, prefix="lstm")
    save_training_history(history, prefix="lstm")

    print("Training selesai.")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision_weighted']:.4f}")
    print(f"Recall   : {metrics['recall_weighted']:.4f}")
    print(f"F1-score : {metrics['f1_weighted']:.4f}")
    print(f"Model disimpan di: {config.MODEL_PATH}")
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Train LSTM model for book genre classification.")
    parser.add_argument("--data-path", default=config.DEFAULT_DATA_PATH, help="Path ke CSV dataset.")
    parser.add_argument("--epochs", type=int, default=10, help="Jumlah epoch training.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size training.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args.data_path, args.epochs, args.batch_size)
