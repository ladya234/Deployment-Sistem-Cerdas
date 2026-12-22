# ==============================================================================
# APLIKASI WEB STREAMLIT: SISTEM PERINGATAN DINI RISIKO DIABETES
# CRISP-DM FASE 6: DEPLOYMENT & INTERACTIVE TESTING GUI
# Siap di-deploy langsung ke Streamlit Community Cloud (streamlit.io) via GitHub
# ==============================================================================
import json
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Sistem Peringatan Dini Risiko Diabetes",
    page_icon="🩺",
    layout="wide",
)

ZERO_INVALID_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
FEATURE_COLS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
DATASET_URL_PRIMARY = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
DATASET_URL_BACKUP = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
)
LOCAL_CSV_PATH = "diabetes.csv"
MODEL_PATH = "best_pipeline_diabetes.joblib"
METRICS_PATH = "model_metrics.json"


def load_diabetes_dataset() -> pd.DataFrame:
    """Memuat dataset Pima Indians Diabetes (prioritas lokal -> mirror utama -> mirror cadangan)."""
    if os.path.exists(LOCAL_CSV_PATH):
        return pd.read_csv(LOCAL_CSV_PATH)
    try:
        return pd.read_csv(DATASET_URL_PRIMARY)
    except Exception:
        return pd.read_csv(DATASET_URL_BACKUP, names=FEATURE_COLS + ["Outcome"])


def clean_zero_anomalies(df_in: pd.DataFrame) -> pd.DataFrame:
    """Mengubah nilai 0 tidak valid secara biologis menjadi NaN (baris-independen)."""
    df_c = df_in.copy()
    for col in FEATURE_COLS:
        if col in df_c.columns:
            df_c[col] = pd.to_numeric(df_c[col], errors="coerce")
    for col in ZERO_INVALID_COLS:
        if col in df_c.columns:
            df_c[col] = df_c[col].replace(0, np.nan)
    return df_c


def train_official_pipeline():
    """Melatih Pipeline resmi (bebas Data Leakage) langsung jika file .joblib tidak tersedia."""
    df = load_diabetes_dataset()
    df_prepped = clean_zero_anomalies(df)

    X = df_prepped[FEATURE_COLS]
    y = df_prepped["Outcome"].astype(int)

    # Aturan Emas: Train-Test Split 80:20 Stratified SEBELUM Imputasi & Scaling
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[("num", numeric_transformer, FEATURE_COLS)]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=10,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    criterion="entropy",
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=1,
                ),
            ),
        ]
    )

    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_f1_scores = cross_val_score(
        pipeline, X_train, y_train, cv=cv_strategy, scoring="f1", n_jobs=1
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    metrics = {
        "dataset_total": int(len(df)),
        "class_0_total": int((df["Outcome"] == 0).sum()),
        "class_1_total": int((df["Outcome"] == 1).sum()),
        "test_size": int(len(y_test)),
        "cv_f1_mean": round(float(cv_f1_scores.mean()), 4),
        "cv_f1_std": round(float(cv_f1_scores.std()), 4),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_recall_pos": round(float(recall_score(y_test, y_pred, pos_label=1)), 4),
        "test_precision_pos": round(
            float(precision_score(y_test, y_pred, pos_label=1)), 4
        ),
        "test_f1_pos": round(float(f1_score(y_test, y_pred, pos_label=1)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "cm": cm.tolist(),
        "classification_report": classification_report(
            y_test, y_pred, output_dict=True
        ),
        "model_source": "Auto-trained Pipeline resmi (Pima Indians Diabetes Dataset)",
    }
    return pipeline, metrics


@st.cache_resource
def load_artifacts():
    """Memuat artefak dari Colab jika ada & kompatibel; jika tidak, otomatis melatih Pipeline resmi."""
    if os.path.exists(MODEL_PATH) and os.path.exists(METRICS_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                metrics = json.load(f)
            metrics["model_source"] = f"Artefak ekspor Google Colab ({MODEL_PATH})"
            return model, metrics
        except Exception:
            pass
    return train_official_pipeline()


pipeline_model, metrics = load_artifacts()

# ==============================================================================
# HEADER BANNER
# ==============================================================================
st.markdown(
    """
    <div style="background:linear-gradient(90deg,#1e2a78,#3b3f9c);padding:22px 26px;border-radius:14px;color:white;margin-bottom:22px;">
        <div style="font-size:12px;letter-spacing:1px;opacity:0.85;font-weight:600;">
            CRISP-DM FASE 6: DEPLOYMENT &amp; INTERACTIVE TESTING GUI
        </div>
        <h2 style="margin:6px 0 6px 0;color:white;">🩺 Sistem Peringatan Dini Risiko Diabetes</h2>
        <div style="font-size:13.5px;opacity:0.92;">
            Arsitektur Model:
            <code style="background:rgba(255,255,255,0.16);color:#fff;padding:2px 6px;border-radius:5px;">Scikit-Learn Pipeline</code>
            +
            <code style="background:rgba(255,255,255,0.16);color:#fff;padding:2px 6px;border-radius:5px;">RandomForestClassifier(class_weight='balanced')</code>
            &bull; 8 Fitur Klinis Kaggle (Pima Indians Diabetes)
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(
    [
        "🩺 1. Testing Prediksi Individu (Real-Time)",
        "📂 2. Batch Testing via Upload CSV",
        "📊 3. Ringkasan Evaluasi Pipeline & Class Weight",
    ]
)

# ==============================================================================
# TAB 1: TESTING PREDIKSI INDIVIDU (REAL-TIME)
# ==============================================================================
with tab1:
    st.subheader("Simulasi Input Data Pasien Baru (8 Fitur Klinis Kaggle)")
    st.caption(
        "Masukkan profil klinis pasien di bawah ini. Data otomatis melewati "
        "**Pembersihan Anomali 0 → Imputasi Median → StandardScaler → Prediksi Random Forest** di dalam `Pipeline`."
    )

    col_left, col_right = st.columns([1.25, 1], gap="large")

    with col_left:
        with st.container(border=True):
            st.markdown("**1. PROFIL DEMOGRAFI & RIWAYAT (3 FITUR)**")
            c1, c2, c3 = st.columns(3)
            age = c1.number_input("Usia Pasien (Age)", min_value=18, max_value=90, value=45)
            preg = c2.number_input("Kehamilan (Pregnancies)", min_value=0, max_value=17, value=3)
            dpf = c3.number_input(
                "Riwayat Genetik (DPF)",
                min_value=0.05,
                max_value=2.50,
                value=0.627,
                step=0.01,
                format="%.3f",
            )

            st.markdown("**2. INDIKATOR KLINIS UTAMA (3 FITUR)**")
            gluc = st.slider("Kadar Glukosa Plasma 2-Jam (Glucose, mg/dL)", 50, 220, 148)
            bp = st.slider("Tekanan Darah Diastolik (BloodPressure, mmHg)", 40, 130, 78)
            bmi = st.slider("Indeks Massa Tubuh (BMI, kg/m²)", 15.0, 60.0, 33.6, step=0.1)

            st.markdown("**3. PENGUKURAN LABORATORIUM TAMBAHAN (2 FITUR)**")
            c4, c5 = st.columns(2)
            skin = c4.number_input(
                "Ketebalan Kulit Trisep (SkinThickness, 0=belum diukur)",
                min_value=0,
                max_value=99,
                value=30,
            )
            ins = c5.number_input(
                "Insulin Serum 2-Jam (Insulin, 0=belum tes)",
                min_value=0,
                max_value=850,
                value=0,
            )

            st.button(
                "🔍 Jalankan Prediksi Risiko Diabetes (8 Fitur)",
                type="primary",
                use_container_width=True,
            )

    with col_right:
        st.markdown("#### Hasil Inferensi Model Pipeline")
        payload_df = pd.DataFrame(
            [
                {
                    "Pregnancies": preg,
                    "Glucose": gluc,
                    "BloodPressure": bp,
                    "SkinThickness": skin,
                    "Insulin": ins,
                    "BMI": bmi,
                    "DiabetesPedigreeFunction": dpf,
                    "Age": age,
                }
            ]
        )

        prob = float(pipeline_model.predict_proba(clean_zero_anomalies(payload_df))[0, 1])
        pct = prob * 100

        if prob >= 0.50:
            st.error(
                f"⚠️ **STATUS: BERISIKO DIABETES (Outcome = 1)**\n\n"
                f"**Probabilitas Risiko:** `{pct:.1f}%` (Threshold: 50%)"
            )
            st.progress(min(prob, 1.0))
            st.warning(
                "**Rekomendasi Tindakan Intervensi (Business Action):**\n"
                "- Jadwalkan pemeriksaan laboratorium konfirmasi (**HbA1c / Gula Darah Puasa**) minggu ini.\n"
                "- Rujuk pasien ke sesi konsultasi dokter & ahli gizi untuk pengaturan diet rendah glikemik.\n"
                "- Lakukan pemantauan rutin glukosa darah dan program penurunan BMI bertahap."
            )
        else:
            st.success(
                f"✅ **STATUS: AMAN / RISIKO RENDAH (Outcome = 0)**\n\n"
                f"**Probabilitas Risiko:** `{pct:.1f}%` (Threshold: 50%)"
            )
            st.progress(min(prob, 1.0))
            st.info(
                "**Rekomendasi Preventif:**\n"
                "- Pertahankan pola makan seimbang dan aktivitas fisik minimal 150 menit/minggu.\n"
                "- Lakukan skrining ulang kesehatan berkala setiap 6–12 bulan."
            )

        with st.expander("Lihat Payload Input Mentah (8 Fitur) yang Dikirim ke Pipeline"):
            st.dataframe(payload_df, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: BATCH TESTING VIA UPLOAD CSV
# ==============================================================================
with tab2:
    st.subheader("Pengujian Massal (Batch Prediction) untuk Data Banyak Pasien")
    st.caption(
        "Unggah file CSV berisi data pasien baru untuk memprediksi status risiko secara serentak, "
        "atau gunakan sampel 10 pasien uji bawaan di bawah ini."
    )

    sample_batch_df = pd.DataFrame(
        [
            {"Pregnancies": 6, "Glucose": 168, "BloodPressure": 74, "SkinThickness": 35, "Insulin": 0, "BMI": 36.2, "DiabetesPedigreeFunction": 0.72, "Age": 50},
            {"Pregnancies": 1, "Glucose": 92, "BloodPressure": 66, "SkinThickness": 22, "Insulin": 70, "BMI": 23.1, "DiabetesPedigreeFunction": 0.21, "Age": 24},
            {"Pregnancies": 4, "Glucose": 145, "BloodPressure": 82, "SkinThickness": 0, "Insulin": 0, "BMI": 34.5, "DiabetesPedigreeFunction": 0.58, "Age": 42},
            {"Pregnancies": 0, "Glucose": 104, "BloodPressure": 70, "SkinThickness": 24, "Insulin": 85, "BMI": 25.4, "DiabetesPedigreeFunction": 0.30, "Age": 28},
            {"Pregnancies": 5, "Glucose": 179, "BloodPressure": 88, "SkinThickness": 32, "Insulin": 210, "BMI": 38.0, "DiabetesPedigreeFunction": 0.91, "Age": 54},
            {"Pregnancies": 2, "Glucose": 112, "BloodPressure": 72, "SkinThickness": 26, "Insulin": 95, "BMI": 26.8, "DiabetesPedigreeFunction": 0.35, "Age": 31},
            {"Pregnancies": 8, "Glucose": 156, "BloodPressure": 84, "SkinThickness": 29, "Insulin": 160, "BMI": 35.1, "DiabetesPedigreeFunction": 0.64, "Age": 49},
            {"Pregnancies": 1, "Glucose": 88, "BloodPressure": 64, "SkinThickness": 19, "Insulin": 55, "BMI": 21.7, "DiabetesPedigreeFunction": 0.18, "Age": 22},
            {"Pregnancies": 3, "Glucose": 134, "BloodPressure": 78, "SkinThickness": 0, "Insulin": 0, "BMI": 31.9, "DiabetesPedigreeFunction": 0.49, "Age": 39},
            {"Pregnancies": 0, "Glucose": 99, "BloodPressure": 68, "SkinThickness": 20, "Insulin": 65, "BMI": 24.2, "DiabetesPedigreeFunction": 0.25, "Age": 26},
        ]
    )

    c_up, c_dl = st.columns([2, 1])
    uploaded = c_up.file_uploader(
        "Unggah file CSV pasien (memuat 8 kolom fitur Pima Diabetes)", type=["csv"]
    )
    c_dl.download_button(
        label="⬇️ Unduh Contoh Template CSV (10 Pasien)",
        data=sample_batch_df.to_csv(index=False).encode("utf-8"),
        file_name="contoh_pasien_batch.csv",
        mime="text/csv",
        use_container_width=True,
    )

    batch_df = None
    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
        except Exception as err:
            st.error(f"Gagal membaca file CSV: {err}")
    else:
        batch_df = sample_batch_df.copy()

    if batch_df is not None:
        missing_cols = [col for col in FEATURE_COLS if col not in batch_df.columns]
        if missing_cols:
            st.error(f"Kolom berikut tidak ditemukan pada CSV: {missing_cols}")
        else:
            probs = pipeline_model.predict_proba(
                clean_zero_anomalies(batch_df[FEATURE_COLS])
            )[:, 1]
            res_df = batch_df[FEATURE_COLS].copy()
            res_df["Prob_Risiko (%)"] = (probs * 100).round(1)
            res_df["Prediksi_Status"] = np.where(probs >= 0.50, "⚠️ Berisiko", "✅ Aman")
            res_df = res_df.sort_values(by="Prob_Risiko (%)", ascending=False).reset_index(
                drop=True
            )

            total_n = len(res_df)
            risk_n = int((probs >= 0.50).sum())
            safe_n = total_n - risk_n

            k1, k2, k3 = st.columns(3)
            k1.metric("Total Pasien Diuji", f"{total_n} pasien")
            k2.metric("Terdeteksi Berisiko (Prioritas Intervensi)", f"{risk_n} pasien")
            k3.metric("Status Aman", f"{safe_n} pasien")

            st.dataframe(res_df, use_container_width=True, hide_index=True)
            st.download_button(
                label="💾 Unduh Hasil Prediksi Massal (CSV)",
                data=res_df.to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi_diabetes_batch.csv",
                mime="text/csv",
            )

# ==============================================================================
# TAB 3: RINGKASAN EVALUASI PIPELINE & CLASS WEIGHT
# ==============================================================================
with tab3:
    st.subheader("Verifikasi Kualitas Model (`Pipeline + class_weight='balanced'`)")
    st.caption(
        f"Validasi silang internal (**Stratified 5-Fold CV**) & pengujian pada **20% Hold-Out Test Set** "
        f"({metrics['test_size']} pasien). Distribusi Dataset: "
        f"**Aman (0) = {metrics['class_0_total']}** | **Berisiko (1 - Minoritas) = {metrics['class_1_total']}** | "
        f"Sumber model: *{metrics.get('model_source', 'Pipeline Resmi')}*."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "CV F1-Score (Mean ± Std)",
        f"{metrics['cv_f1_mean']:.3f} ± {metrics['cv_f1_std']:.3f}",
    )
    m2.metric("Test Recall (Kelas Berisiko)", f"{metrics['test_recall_pos']:.3f}")
    m3.metric("Test Precision (Kelas Berisiko)", f"{metrics['test_precision_pos']:.3f}")
    m4.metric("Test ROC-AUC Score", f"{metrics['test_roc_auc']:.3f}")

    c_cm, c_rep = st.columns([1, 1.3], gap="large")

    with c_cm:
        st.markdown("#### Confusion Matrix (Hold-Out Test Set)")
        cm = metrics["cm"]
        cm_df = pd.DataFrame(
            [
                [f"{cm[0][0]} (TN)", f"{cm[0][1]} (FP)"],
                [f"{cm[1][0]} (FN)", f"{cm[1][1]} (TP)"],
            ],
            index=["Aktual: Aman (0)", "Aktual: Berisiko (1)"],
            columns=["Prediksi: Aman (0)", "Prediksi: Berisiko (1)"],
        )
        st.table(cm_df)
        st.caption(
            f"Dengan `class_weight='balanced'`, jumlah *False Negative* (pasien diabetes yang lolos skrining) "
            f"tercatat sebanyak **{cm[1][0]} dari {cm[1][0] + cm[1][1]}** pasien berisiko pada data uji."
        )

    with c_rep:
        st.markdown("#### Classification Report Detail")
        rep = metrics.get("classification_report", {})
        report_rows = []
        label_map = [
            ("0", "Aman (Outcome = 0)"),
            ("1", "Berisiko Diabetes (Outcome = 1)"),
            ("macro avg", "macro avg"),
            ("weighted avg", "weighted avg"),
        ]
        for key, display_name in label_map:
            if key in rep and isinstance(rep[key], dict):
                report_rows.append(
                    {
                        "Kelas / Ringkasan": display_name,
                        "Precision": round(rep[key]["precision"], 3),
                        "Recall": round(rep[key]["recall"], 3),
                        "F1-Score": round(rep[key]["f1-score"], 3),
                        "Support": int(rep[key]["support"]),
                    }
                )
        if report_rows:
            st.table(pd.DataFrame(report_rows))
