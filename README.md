# Sistem Peringatan Dini Risiko Diabetes (CRISP-DM Fase 6: Deployment)

Aplikasi web interaktif berbasis **Streamlit** hasil implementasi lengkap metodologi **CRISP-DM (Tahap 1–6)** menggunakan dataset Kaggle **Pima Indians Diabetes Database** (`uciml/pima-indians-diabetes-database`).

## Fitur Utama
1. **Testing Prediksi Individu (Real-Time)**: Input 8 parameter klinis pasien untuk melihat status risiko, probabilitas, dan rekomendasi tindakan intervensi medis secara instan.
2. **Batch Testing via Upload CSV**: Skrining massal menggunakan file CSV atau sampel 10 pasien uji bawaan, lengkap dengan tombol unduh template & hasil prediksi.
3. **Ringkasan Evaluasi Pipeline & Class Weight**: Menampilkan CV F1-Score (5-Fold Stratified CV), Test Recall, Test Precision, ROC-AUC, Confusion Matrix, dan Classification Report.

## Arsitektur Model (Bebas Data Leakage)
- `Scikit-Learn Pipeline`: `SimpleImputer(strategy='median')` → `StandardScaler()` → `RandomForestClassifier(class_weight='balanced')`
- Apabila file artefak `best_pipeline_diabetes.joblib` & `model_metrics.json` ikut diunggah ke repository ini, aplikasi akan memuatnya langsung. Jika tidak diunggah (hanya `app_deployment_testing.py` dan `requirements.txt`), aplikasi otomatis melatih *Pipeline* resmi pada saat startup pertama dan menyimpannya di cache Streamlit.

## Cara Deploy ke Streamlit.io (Streamlit Community Cloud)
1. Upload `app_deployment_testing.py` dan `requirements.txt` ke repository GitHub Anda.
2. Login ke [https://share.streamlit.io](https://share.streamlit.io) menggunakan email / akun GitHub.
3. Klik **Create app** → pilih repository GitHub Anda, branch `main`, dan main file path `app_deployment_testing.py`.
4. Klik **Deploy**.
