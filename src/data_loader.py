from pathlib import Path

import pandas as pd


TEXT_COLUMN_CANDIDATES = (
    "summary",
    "description",
    "book_description",
    "plot",
    "synopsis",
    "text",
)
TITLE_COLUMN_CANDIDATES = ("title", "book_title", "name")
GENRE_COLUMN_CANDIDATES = ("genre", "genres", "category", "label")


def _find_column(columns, candidates):
    normalized = {column.lower().strip(): column for column in columns}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None


def load_book_genre_dataset(data_path):
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {data_path}. "
            "Letakkan CSV Kaggle di folder data/ atau kirim --data-path."
        )

    df = pd.read_csv(data_path)
    df.columns = [column.strip() for column in df.columns]

    genre_col = _find_column(df.columns, GENRE_COLUMN_CANDIDATES)
    text_col = _find_column(df.columns, TEXT_COLUMN_CANDIDATES)
    title_col = _find_column(df.columns, TITLE_COLUMN_CANDIDATES)

    if genre_col is None:
        raise ValueError(
            "Kolom genre tidak ditemukan. Gunakan salah satu nama kolom: "
            f"{', '.join(GENRE_COLUMN_CANDIDATES)}."
        )

    if text_col is None and title_col is None:
        raise ValueError(
            "Kolom teks tidak ditemukan. Dataset perlu memiliki kolom summary, "
            "description, plot, synopsis, text, atau title."
        )

    text_parts = []
    if title_col is not None:
        text_parts.append(df[title_col].fillna("").astype(str))
    if text_col is not None:
        text_parts.append(df[text_col].fillna("").astype(str))

    text = text_parts[0]
    for part in text_parts[1:]:
        text = text + " " + part

    prepared = pd.DataFrame(
        {
            "text": text,
            "genre": df[genre_col].fillna("").astype(str).str.strip(),
        }
    )
    prepared = prepared.replace({"": pd.NA}).dropna(subset=["text", "genre"])
    prepared = prepared.drop_duplicates()
    return prepared.reset_index(drop=True)
