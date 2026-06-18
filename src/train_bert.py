import argparse
import os

import joblib
import numpy as np

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import tensorflow as tf
from transformers import AutoTokenizer, TFAutoModelForSequenceClassification

from src import config
from src.dataset_split import load_and_split_dataset
from src.metrics import compute_weighted_metrics, save_metrics
from src.train import save_evaluation_artifacts


def encode_for_bert(tokenizer, texts, max_length):
    return tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="tf",
    )


def build_tf_dataset(encodings, labels, batch_size, shuffle=False):
    dataset = tf.data.Dataset.from_tensor_slices((dict(encodings), labels))
    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(labels), seed=config.RANDOM_STATE)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def train_bert(data_path, epochs, batch_size, bert_model_name):
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)

    X_train_texts, X_test_texts, y_train, y_test, label_encoder = load_and_split_dataset(
        data_path
    )
    num_classes = len(label_encoder.classes_)

    tokenizer = AutoTokenizer.from_pretrained(bert_model_name)
    model = TFAutoModelForSequenceClassification.from_pretrained(
        bert_model_name,
        num_labels=num_classes,
    )

    train_encodings = encode_for_bert(
        tokenizer,
        X_train_texts,
        max_length=config.BERT_MAX_SEQUENCE_LENGTH,
    )
    test_encodings = encode_for_bert(
        tokenizer,
        X_test_texts,
        max_length=config.BERT_MAX_SEQUENCE_LENGTH,
    )

    train_dataset = build_tf_dataset(train_encodings, y_train, batch_size, shuffle=True)
    test_dataset = build_tf_dataset(test_encodings, y_test, batch_size)

    optimizer = tf.keras.optimizers.Adam(learning_rate=2e-5)
    loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])

    model.fit(
        train_dataset,
        validation_data=test_dataset,
        epochs=epochs,
        verbose=1,
    )

    logits = model.predict(test_dataset).logits
    y_pred = np.argmax(logits, axis=1)

    metrics = compute_weighted_metrics(y_test, y_pred)
    save_metrics("BERT", metrics, "bert_metrics.csv")
    save_evaluation_artifacts(y_test, y_pred, label_encoder, prefix="bert")

    model.save_pretrained(config.BERT_MODEL_DIR)
    tokenizer.save_pretrained(config.BERT_MODEL_DIR)
    joblib.dump(label_encoder, config.BERT_LABEL_ENCODER_PATH)

    print("Training BERT selesai.")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision_weighted']:.4f}")
    print(f"Recall   : {metrics['recall_weighted']:.4f}")
    print(f"F1-score : {metrics['f1_weighted']:.4f}")
    print(f"Model BERT disimpan di: {config.BERT_MODEL_DIR}")
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Train BERT model for book genre classification.")
    parser.add_argument("--data-path", default=config.DEFAULT_DATA_PATH, help="Path ke CSV dataset.")
    parser.add_argument("--epochs", type=int, default=3, help="Jumlah epoch fine-tuning BERT.")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size BERT.")
    parser.add_argument(
        "--bert-model-name",
        default=config.BERT_MODEL_NAME,
        help="Model Hugging Face yang digunakan.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_bert(args.data_path, args.epochs, args.batch_size, args.bert_model_name)
