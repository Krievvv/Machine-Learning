import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Fungsi untuk melatih model
@st.cache_resource
def train_model(df):
    # Fitur (X) adalah kolom 'A' sampai 'M'
    # Target (y) adalah kolom 'N'
    X = df.iloc[:, 0:13].values
    y = df.iloc[:, 13].values

    # 2. Splitting Data (80% training, 20% testing)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

    # 3. Pemodelan Decision Tree
    decision_tree = DecisionTreeClassifier(random_state=0)
    decision_tree.fit(X_train, y_train)

    # 4. Prediksi dan Evaluasi
    y_pred = decision_tree.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=['Negative', 'Positive'])
    cm = confusion_matrix(y_test, y_pred)

    return decision_tree, accuracy, report, cm, X_test, y_test

# ---- Konfigurasi Halaman Web ----
st.set_page_config(
    page_title="Prediksi Penyakit | Decision Tree",
    page_icon="🌳",
    layout="wide"
)

st.title("🌳 Aplikasi Prediksi Penyakit Menggunakan Decision Tree")
st.write("Aplikasi ini menggunakan model Machine Learning untuk memprediksi status pasien (Positif/Negatif) berdasarkan data input.")

try:
    dataframe = pd.read_csv('BlaBla.csv')
    if 'UMUR_TAHUN' in dataframe.columns:
        dataframe = dataframe.drop('UMUR_TAHUN', axis=1)

    # Melatih model menggunakan data yang dimuat
    model, accuracy, report, cm, X_test, y_test = train_model(dataframe)

    # ---- Antarmuka Pengguna (UI/UX) di Sidebar ----
    st.sidebar.header("📝 Input Data Pasien")

    # Input Umur
    umur = st.sidebar.number_input("Umur Pasien (Tahun)", min_value=1, max_value=100, value=30)

    # Input Jenis Kelamin
    jenis_kelamin = st.sidebar.radio("Jenis Kelamin Pasien", ('Laki-Laki', 'Perempuan'))

    # Input Gejala (C-M)
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Apakah pasien mengalami gejala berikut?**")
    
    # Membuat dictionary untuk menampung input gejala
    gejala_inputs = {}
    gejala_labels = {
        'C': 'Gejala C', 'D': 'Gejala D', 'E': 'Gejala E', 'F': 'Gejala F',
        'G': 'Gejala G', 'H': 'Gejala H', 'I': 'Gejala I', 'J': 'Gejala J',
        'K': 'Gejala K', 'L': 'Gejala L', 'M': 'Gejala M'
    }

    # Loop untuk membuat radio button untuk setiap gejala
    for key, label in gejala_labels.items():
        gejala_inputs[key] = st.sidebar.radio(f"{label}?", ('Tidak', 'Ya'), key=key)

    # Tombol Prediksi
    predict_button = st.sidebar.button("SUBMIT PREDIKSI", use_container_width=True)

    # ---- Logika Prediksi dan Tampilan Hasil ----
    if predict_button:
        # 1. Preprocessing Input Pengguna
        # Konversi Umur ke kategori A_k
        a_k = 0
        if umur < 21: a_k = 1
        elif 21 <= umur < 31: a_k = 2
        elif 31 <= umur < 41: a_k = 3
        elif 41 <= umur < 51: a_k = 4
        else: a_k = 5

        # Konversi Jenis Kelamin ke B_k
        b_k = 0 if jenis_kelamin == 'Laki-Laki' else 1

        # Konversi jawaban gejala (Ya/Tidak) ke biner (1/0)
        c = 1 if gejala_inputs['C'] == 'Ya' else 0
        d = 1 if gejala_inputs['D'] == 'Ya' else 0
        e = 1 if gejala_inputs['E'] == 'Ya' else 0
        f = 1 if gejala_inputs['F'] == 'Ya' else 0
        g = 1 if gejala_inputs['G'] == 'Ya' else 0
        h = 1 if gejala_inputs['H'] == 'Ya' else 0
        i = 1 if gejala_inputs['I'] == 'Ya' else 0
        j = 1 if gejala_inputs['J'] == 'Ya' else 0
        k = 1 if gejala_inputs['K'] == 'Ya' else 0
        l = 1 if gejala_inputs['L'] == 'Ya' else 0
        m = 1 if gejala_inputs['M'] == 'Ya' else 0

        # 2. Menggabungkan semua input menjadi satu array
        user_input = np.array([[a_k, b_k, c, d, e, f, g, h, i, j, k, l, m]])

        # 3. Melakukan Prediksi
        prediction = model.predict(user_input)

        # 4. Menampilkan Hasil Prediksi
        st.subheader("Hasil Prediksi")
        if prediction[0] == 1:
            st.success("Pasien diprediksi **POSITIF**.")
        else:
            st.error("Pasien diprediksi **NEGATIF**.")
        
        # Menampilkan data input yang digunakan untuk prediksi
        st.write("Data yang diinputkan:")
        input_data_display = {
            'Kategori Umur': a_k, 'Kode Jenis Kelamin': b_k, 'C': c, 'D': d, 'E': e, 'F': f,
            'G': g, 'H': h, 'I': i, 'J': j, 'K': k, 'L': l, 'M': m
        }
        st.json(input_data_display)


    # ---- Tampilan Performa Model ----
    st.markdown("---")
    with st.expander("Lihat Performa dan Detail Model"):
        st.subheader("Performa Model Decision Tree")
        
        # Menampilkan akurasi
        st.metric(label="Akurasi Model", value=f"{accuracy*100:.2f}%")
        st.info("Akurasi ini dihitung dari 20% data yang disisihkan untuk pengujian (test set).")

        # Menampilkan Classification Report
        st.subheader("Laporan Klasifikasi")
        st.text(report)

        # Menampilkan Confusion Matrix
        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, xticklabels=['Negative', 'Positive'], yticklabels=['Negative', 'Positive'])
        ax.set_xlabel('Prediksi')
        ax.set_ylabel('Aktual')
        st.pyplot(fig)


except FileNotFoundError:
    st.error("File 'BlaBla.csv' tidak ditemukan. Pastikan file tersebut berada di direktori yang sama dengan skrip aplikasi Anda.")
except Exception as e:
    st.error(f"Terjadi error saat memuat atau memproses data: {e}")