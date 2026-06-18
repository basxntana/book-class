import re
import string

import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from sklearn.preprocessing import LabelEncoder

from src import config


def clean_text(text: str) -> str:
    """Normalize book summaries into cleaner lowercase text."""
    text = "" if text is None else str(text)
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_texts(texts):
    return [clean_text(text) for text in texts]


def build_tokenizer(texts, max_words=config.MAX_WORDS):
    tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)
    return tokenizer


def texts_to_padded_sequences(texts, tokenizer, max_length=config.MAX_SEQUENCE_LENGTH):
    sequences = tokenizer.texts_to_sequences(texts)
    return pad_sequences(
        sequences,
        maxlen=max_length,
        padding="post",
        truncating="post",
    )


def encode_labels(labels):
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(labels)
    return encoded.astype(np.int32), encoder
