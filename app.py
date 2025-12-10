import joblib
import streamlit as st

model = joblib.load("model/model_logistic_regression.pkl")
tfidf = joblib.load("model/tfidf_vectorizer.pkl")

st.title("Aplikasi Klasifikasi Komentar Publik")
st.write("Aplikasi ini dibuat menggunakan teknologi NLP dengan emanfaatkan model Machine Learning Logistic Regression")
input = st.text_input("Masukan Komentar Anda!")
if st.button("Kirim"):
    if input.strip() == "":
        st.warning("Komentar tidak boleh kosong")
    else:
        vector = tfidf.transform([input])
        prediksi = model.predict(vector) [0]

        label_map = {
            0: "negatif",
            1: "positif"
        }
        st.subheader("Hasil analisis komentar")
        st.write("**Komentar:**", label_map.get(prediksi, prediksi))

    
