from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

DEFAULT_DATA_PATH = DATA_DIR / "book_genre.csv"
MODEL_PATH = MODEL_DIR / "book_genre_lstm.keras"
BERT_MODEL_DIR = MODEL_DIR / "book_genre_bert"
TOKENIZER_PATH = MODEL_DIR / "tokenizer.joblib"
LABEL_ENCODER_PATH = MODEL_DIR / "label_encoder.joblib"
BERT_LABEL_ENCODER_PATH = MODEL_DIR / "bert_label_encoder.joblib"
METADATA_PATH = MODEL_DIR / "metadata.joblib"

MAX_WORDS = 20000
MAX_SEQUENCE_LENGTH = 250
EMBEDDING_DIM = 128
LSTM_UNITS = 128
BERT_MODEL_NAME = "bert-base-uncased"
BERT_MAX_SEQUENCE_LENGTH = 256
TEST_SIZE = 0.2
RANDOM_STATE = 42
