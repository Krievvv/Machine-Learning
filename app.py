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
    X = df.iloc[:, 0:13].values
    y = df.iloc[:, 13].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    decision_tree = DecisionTreeClassifier(random_state=0)
    decision_tree.fit(X_train, y_train)
    
    y_pred = decision_tree.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=['Negatif', 'Positif'])
    cm = confusion_matrix(y_test, y_pred)
    
    return decision_tree, accuracy, report, cm

# ---- Konfigurasi Halaman Web ----
st.set_page_config(
    page_title="Prediksi Penyakit | Decision Tree",
    page_icon="🩺",
    layout="centered", 
    initial_sidebar_state="collapsed"
)

st.title("🩺 Aplikasi Prediksi Penyakit")
st.markdown("Gunakan model Decision Tree untuk memprediksi status penyakit pasien berdasarkan data dan gejala yang dialami. Silakan isi data di bawah ini.")

# ---- Memuat Data dan Melatih Model ----
try:
    dataframe = pd.read_csv('BlaBla.csv')
    if 'UMUR_TAHUN' in dataframe.columns:
        dataframe = dataframe.drop('UMUR_TAHUN', axis=1)
    
    model, accuracy, report, cm = train_model(dataframe)

    # ---- KARTU INPUT PENGGUNA ----
    with st.container(border=True):
        st.subheader("👤 Data Diri Pasien")
        col1, col2 = st.columns(2)
        with col1:
            umur = st.number_input("Umur Pasien (Tahun)", min_value=1, max_value=120, value=30, help="Masukkan umur pasien.")
        with col2:
            jenis_kelamin = st.radio("Jenis Kelamin Pasien", ('Laki-Laki', 'Perempuan'), horizontal=True)

    with st.container(border=True):
        st.subheader("📋 Gejala yang Dialami")
        
        # Daftar semua kemungkinan gejala dengan label yang lebih baik
        gejala_list = [
            'Gejala 1 (C)', 'Gejala 2 (D)', 'Gejala 3 (E)', 'Gejala 4 (F)',
            'Gejala 5 (G)', 'Gejala 6 (H)', 'Gejala 7 (I)', 'Gejala 8 (J)',
            'Gejala 9 (K)', 'Gejala 10 (L)', 'Gejala 11 (M)'
        ]
        
        # Menggunakan multiselect untuk pengalaman pengguna yang lebih baik
        gejala_terpilih = st.multiselect(
            "Pilih semua gejala yang dialami oleh pasien:",
            options=gejala_list,
            help="Anda bisa memilih lebih dari satu gejala."
        )

    # ---- Tombol Prediksi ----
    st.markdown("")
    predict_button = st.button("Cek Prediksi Sekarang", type="primary", use_container_width=True)

    # ---- Logika dan Tampilan Hasil Prediksi ----
    if predict_button:
        # Konversi Umur
        a_k = 1 if umur < 21 else 2 if umur < 31 else 3 if umur < 41 else 4 if umur < 51 else 5
        # Konversi Jenis Kelamin
        b_k = 0 if jenis_kelamin == 'Laki-Laki' else 1
        
        # Konversi gejala dari multiselect
        # Membuat dictionary berisi 0 untuk semua gejala
        gejala_dict = {gejala: 0 for gejala in gejala_list}
        # Mengubah nilai menjadi 1 untuk gejala yang dipilih pengguna
        for gejala in gejala_terpilih:
            gejala_dict[gejala] = 1
            
        c, d, e, f, g, h, i, j, k, l, m = [gejala_dict[g] for g in gejala_list]

        # Menggabungkan semua input menjadi satu array
        user_input = np.array([[a_k, b_k, c, d, e, f, g, h, i, j, k, l, m]])
        
        # Melakukan Prediksi
        prediction = model.predict(user_input)
        
        # Menampilkan Hasil dalam Kartu Khusus
        st.markdown("---")
        st.subheader("📈 Hasil Prediksi")
        with st.container(border=True):
            if prediction[0] == 1:
                st.success("Berdasarkan data yang dimasukkan, pasien diprediksi **POSITIF**.", icon="✅")
            else:
                st.error("Berdasarkan data yang dimasukkan, pasien diprediksi **NEGATIF**.", icon="❌")
            
            st.markdown("Harap diingat bahwa prediksi ini berdasarkan model dan data historis, bukan merupakan diagnosis medis final.")
    
    # ---- Tampilan Performa Model ----
    st.markdown("---")
    with st.expander("Lihat Detail dan Performa Model"):
        st.metric(label="Akurasi Model", value=f"{accuracy*100:.2f}%")
        st.text("Laporan Klasifikasi:")
        st.code(report)
        
        st.text("Confusion Matrix:")
        fig, ax = plt.subplots(figsize=(4, 3))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, xticklabels=['Negatif', 'Positif'], yticklabels=['Negatif', 'Positif'])
        ax.set_xlabel('Prediksi')
        ax.set_ylabel('Aktual')
        st.pyplot(fig)

except FileNotFoundError:
    st.error("File 'BlaBla.xlsx - Sheet1.csv' tidak ditemukan. Pastikan file tersebut berada di direktori yang sama.")
except Exception as e:
    st.error(f"Terjadi error: {e}")