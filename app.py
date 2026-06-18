import streamlit as st

from src import config
from src.predict import predict_genre


st.set_page_config(page_title="Book Genre Classifier", page_icon="B", layout="centered")

st.title("Book Genre Classifier")
st.caption("Prediksi genre buku dari sinopsis menggunakan model LSTM.")

model_ready = (
    config.MODEL_PATH.exists()
    and config.TOKENIZER_PATH.exists()
    and config.LABEL_ENCODER_PATH.exists()
)

if not model_ready:
    st.warning(
        "Model belum tersedia. Jalankan training terlebih dahulu: "
        "`python -m src.train --data-path data/book_genre.csv`"
    )

book_text = st.text_area(
    "Sinopsis atau deskripsi buku",
    height=220,
    placeholder="Masukkan ringkasan cerita buku di sini...",
)

top_k = st.slider("Jumlah prediksi teratas", min_value=1, max_value=5, value=3)

if st.button("Prediksi Genre", type="primary", disabled=not model_ready):
    if not book_text.strip():
        st.error("Masukkan sinopsis buku terlebih dahulu.")
    else:
        predictions = predict_genre(book_text, top_k=top_k)
        st.subheader("Hasil Prediksi")
        for item in predictions:
            st.metric(item["genre"], f"{item['probability']:.2%}")
