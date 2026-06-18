# Book Genre Classification: LSTM vs BERT

Project deep learning NLP untuk klasifikasi genre buku menggunakan dataset Kaggle Book Genre Prediction.

Model yang tersedia:

- LSTM dengan TensorFlow/Keras.
- BERT/DistilBERT dengan Hugging Face Transformers sebagai pembanding.

## Struktur Project

```text
book-genre-classification/
|-- data/
|   `-- book_genre.csv
|-- notebooks/
|   `-- 01_book_genre_lstm.ipynb
|-- src/
|   |-- compare_models.py
|   |-- config.py
|   |-- data_loader.py
|   |-- dataset_split.py
|   |-- evaluate.py
|   |-- metrics.py
|   |-- predict.py
|   |-- preprocess.py
|   |-- train.py
|   `-- train_bert.py
|-- app.py
|-- requirements.txt
|-- models/
`-- reports/
```

## Persiapan

1. Letakkan dataset Kaggle di folder `data/`.

```text
data/book_genre.csv
```

2. Install dependency.

```bash
pip install -r requirements.txt
```

## Training LSTM

```bash
python -m src.train --data-path data/book_genre.csv --epochs 10 --batch-size 64
```

Output LSTM:

```text
models/book_genre_lstm.keras
models/tokenizer.joblib
models/label_encoder.joblib
reports/lstm_metrics.csv
reports/lstm_classification_report.csv
reports/lstm_confusion_matrix.png
reports/lstm_training_history.png
```

## Training BERT

Default model Hugging Face yang dipakai adalah `bert-base-uncased`.

```bash
python -m src.train_bert --data-path data/book_genre.csv --epochs 3 --batch-size 16
```

Jika komputer terasa berat, gunakan DistilBERT yang lebih ringan:

```bash
python -m src.train_bert --data-path data/book_genre.csv --epochs 3 --batch-size 16 --bert-model-name distilbert-base-uncased
```

Output BERT:

```text
models/book_genre_bert/
models/bert_label_encoder.joblib
reports/bert_metrics.csv
reports/bert_classification_report.csv
reports/bert_confusion_matrix.png
```

## Perbandingan LSTM vs BERT

Command ini memakai train/test split yang sama untuk kedua model:

```bash
python -m src.compare_models --data-path data/book_genre.csv --lstm-epochs 10 --bert-epochs 3
```

Hasil perbandingan disimpan di:

```text
reports/model_comparison.csv
```

Kolom perbandingan:

- `accuracy`
- `precision_weighted`
- `recall_weighted`
- `f1_weighted`

## Evaluasi Ulang LSTM

```bash
python -m src.evaluate --data-path data/book_genre.csv
```

## Aplikasi Prediksi

```bash
streamlit run app.py
```

Masukkan sinopsis/deskripsi buku, lalu aplikasi akan menampilkan genre prediksi dari model LSTM yang sudah dilatih.
