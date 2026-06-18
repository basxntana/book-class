import argparse

from src import config
from src.metrics import save_model_comparison
from src.train import train
from src.train_bert import train_bert


def compare_models(data_path, lstm_epochs, lstm_batch_size, bert_epochs, bert_batch_size):
    lstm_metrics = train(data_path, epochs=lstm_epochs, batch_size=lstm_batch_size)
    bert_metrics = train_bert(
        data_path,
        epochs=bert_epochs,
        batch_size=bert_batch_size,
        bert_model_name=config.BERT_MODEL_NAME,
    )

    comparison = save_model_comparison(
        [
            {"model": "LSTM", **lstm_metrics},
            {"model": "BERT", **bert_metrics},
        ]
    )
    print("\nPerbandingan model:")
    print(comparison.to_string(index=False))
    print(f"\nPerbandingan disimpan di: {config.REPORT_DIR / 'model_comparison.csv'}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train and compare LSTM vs BERT.")
    parser.add_argument("--data-path", default=config.DEFAULT_DATA_PATH, help="Path ke CSV dataset.")
    parser.add_argument("--lstm-epochs", type=int, default=10, help="Epoch untuk LSTM.")
    parser.add_argument("--lstm-batch-size", type=int, default=64, help="Batch size LSTM.")
    parser.add_argument("--bert-epochs", type=int, default=3, help="Epoch untuk BERT.")
    parser.add_argument("--bert-batch-size", type=int, default=16, help="Batch size BERT.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    compare_models(
        data_path=args.data_path,
        lstm_epochs=args.lstm_epochs,
        lstm_batch_size=args.lstm_batch_size,
        bert_epochs=args.bert_epochs,
        bert_batch_size=args.bert_batch_size,
    )
