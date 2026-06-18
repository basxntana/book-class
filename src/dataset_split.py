from sklearn.model_selection import train_test_split

from src import config
from src.data_loader import load_book_genre_dataset
from src.preprocess import clean_texts, encode_labels


def load_and_split_dataset(data_path):
    """Load dataset once and return the shared train/test split for all models."""
    df = load_book_genre_dataset(data_path)
    texts = clean_texts(df["text"].tolist())
    labels, label_encoder = encode_labels(df["genre"].tolist())

    X_train_texts, X_test_texts, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=labels,
    )
    return X_train_texts, X_test_texts, y_train, y_test, label_encoder
