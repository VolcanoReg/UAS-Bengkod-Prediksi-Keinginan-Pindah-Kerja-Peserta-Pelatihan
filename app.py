import json
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja — UAS Bengkod",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = "model_terbaik_pindah_kerja.joblib"
META_PATH = "model_metadata.json"

@st.cache_resource
def load_model(path: str):
    if os.path.exists(path):
        return joblib.load(path)
    return None

@st.cache_data
def load_metadata(path: str):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

SELECTED_FEATURES = [
    "indeks_pembangunan_kota",
    "skor_kepuasan_kerja",
    "ukuran_perusahaan",
    "persentase_kenaikan_gaji",
    "jurusan",
    "tipe_perusahaan",
    "jeda_pindah_kerja_thn",
    "lama_pengalaman_thn",
    "estimasi_gaji_bulanan_juta",
    "pendidikan",
    "pengalaman_relevan",
    "status_kuliah",
    "jenis_kelamin",
    "skor_tes_awal",
    "jarak_rumah_ke_kantor_km",
]

model = load_model(MODEL_PATH)
metadata = load_metadata(META_PATH)

# --- SIDEBAR ---
with st.sidebar:
    st.title("🎯 UAS Bengkel Koding")
    st.caption("Data Science — Universitas Dian Nuswantoro")
    st.markdown("**Kasus:** Prediksi Keinginan Pindah Kerja Peserta Pelatihan")
    if metadata:
        st.success(f"Model Aktif: **{metadata.get('best_model_name', '-')}**")
        if metadata.get("best_scenario"):
            st.caption(f"Skenario: **{metadata['best_scenario']}**")
        if metadata.get("selection_criterion"):
            st.caption(f"Kriteria: {metadata['selection_criterion']}")

        test_m = metadata.get("test_metrics", metadata.get("metrics", {}))
        cv_m = metadata.get("cv_metrics", {})

        if test_m:
            st.markdown("**Metrik Test Set**")
            c1, c2 = st.columns(2)
            c1.metric("F1-Score", f"{test_m.get('f1_score', 0):.4f}")
            c2.metric("Accuracy", f"{test_m.get('accuracy', 0):.4f}")
            c3, c4 = st.columns(2)
            c3.metric("Precision", f"{test_m.get('precision', 0):.4f}")
            c4.metric("Recall", f"{test_m.get('recall', 0):.4f}")

        if cv_m:
            st.markdown("**Metrik 5-Fold CV (Mean ± Std)**")
            st.caption(
                f"F1: **{cv_m.get('f1_mean', 0):.4f}** ± {cv_m.get('f1_std', 0):.4f}  \n"
                f"Acc: **{cv_m.get('accuracy_mean', 0):.4f}** ± {cv_m.get('accuracy_std', 0):.4f}  \n"
                f"Prec: **{cv_m.get('precision_mean', 0):.4f}** ± {cv_m.get('precision_std', 0):.4f}  \n"
                f"Rec: **{cv_m.get('recall_mean', 0):.4f}** ± {cv_m.get('recall_std', 0):.4f}"
            )
    else:
        st.info("Jalankan `UAS_Bengkod_Prediksi_Pindah_Kerja_Revisi-v3.ipynb` terlebih dahulu untuk menghasilkan `model_terbaik_pindah_kerja.joblib` dan `model_metadata.json`.")

    st.markdown("**Fitur yang Dihapus (Bebas Leakage & Seleksi Top 15):**")
    st.caption("`id_peserta`, `sudah_ajukan_resign`, `akses_lamaran_linkedin`, `jumlah_modul_selesai`, `kode_kota`, `kode_departemen_asal`, `tanggal_daftar`, `kegiatan_ekstrakurikuler`, `sumber_info`, `jam_pelatihan`, `sertifikasi_it`.")

# --- HEADER ---
st.title("Prediksi Keinginan Pindah Kerja Peserta Pelatihan")
st.write(
    "Aplikasi ini memprediksi apakah seorang peserta pelatihan Data Science cenderung **ingin pindah kerja (1)** "
    "atau **tidak ingin pindah kerja (0)** menggunakan *Pipeline* model machine learning terbaik yang telah melalui tahap "
    "pembersihan data, pencegahan *data leakage*, dan *hyperparameter tuning*."
)

tab_pred, tab_info, tab_eval = st.tabs([
    "🔮 Simulasi Prediksi",
    "📘 Penjelasan Fitur",
    "📊 Evaluasi & Feature Importance"
])

# --- TAB 1: PREDIKSI ---
with tab_pred:
    if model is None:
        st.warning(
            f"File model `{MODEL_PATH}` belum ditemukan di direktori aplikasi. "
            "Jalankan seluruh sel pada `UAS_Bengkod_Prediksi_Pindah_Kerja.ipynb` (di Google Colab atau lokal), "
            "lalu simpan `model_terbaik_pindah_kerja.joblib` dan `model_metadata.json` di folder yang sama dengan `app.py`."
        )

    if model is not None:
        expected_features = list(getattr(model, "feature_names_in_", []))
        missing_model_features = [f for f in expected_features if f not in SELECTED_FEATURES]
        if missing_model_features:
            st.info(
                f"Form ini menampilkan **15 fitur terpilih** sesuai grafik *Feature Importance*. "
                f"File model aktif `{MODEL_PATH}` masih mengharapkan kolom tambahan "
                f"({', '.join(f'`{c}`' for c in missing_model_features)}), sehingga saat prediksi "
                f"kolom tersebut otomatis diisi nilai kosong (`NaN`) agar diimputasi oleh pipeline model."
            )

    with st.form("form_prediksi"):
        st.subheader("Profil & Data Peserta Pelatihan (15 Fitur Terpilih)")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Demografi & Pendidikan**")
            jenis_kelamin = st.selectbox("Jenis Kelamin", ["Laki-laki", "Perempuan", "Lainnya"])
            indeks_pembangunan_kota = st.slider(
                "Indeks Pembangunan Kota (0–1)", min_value=0.40, max_value=1.00, value=0.90, step=0.01
            )
            status_kuliah = st.selectbox(
                "Status Kuliah", ["Tidak kuliah", "Kuliah paruh waktu", "Kuliah penuh waktu"]
            )
            pendidikan = st.selectbox("Jenjang Pendidikan", ["SD", "SMA", "S1", "S2", "S3"], index=2)
            jurusan = st.selectbox(
                "Jurusan Pendidikan", ["STEM", "Humaniora", "Bisnis", "Seni", "Lainnya", "Tanpa jurusan"]
            )

        with col2:
            st.markdown("**Pengalaman & Perusahaan Saat Ini**")
            pengalaman_relevan = st.selectbox("Pengalaman Relevan", ["Ada", "Tidak ada"])
            lama_pengalaman_thn = st.slider(
                "Lama Pengalaman Kerja (tahun, 21 = >20 thn)", min_value=0, max_value=21, value=9
            )
            jeda_pindah_kerja_thn = st.slider(
                "Jeda Pindah Kerja Terakhir (0 = Belum pernah, 5 = >4 thn)", min_value=0, max_value=5, value=1
            )
            ukuran_perusahaan = st.selectbox(
                "Ukuran Perusahaan (Jumlah Karyawan)",
                ["<10", "10-49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+"],
                index=2
            )
            tipe_perusahaan = st.selectbox(
                "Tipe Perusahaan",
                ["Swasta (PT)", "Startup berpendanaan", "Sektor publik", "Startup tahap awal", "LSM", "Lainnya"]
            )

        with col3:
            st.markdown("**Kondisi Kerja & Skor Tes**")
            skor_kepuasan_kerja = st.slider(
                "Skor Kepuasan Kerja (30–90)", min_value=30.0, max_value=90.0, value=69.3, step=0.5
            )
            persentase_kenaikan_gaji = st.slider(
                "Persentase Kenaikan Gaji (%)", min_value=0.0, max_value=20.0, value=11.4, step=0.2
            )
            estimasi_gaji_bulanan_juta = st.number_input(
                "Estimasi Gaji Bulanan (Juta Rupiah)", min_value=0.0, max_value=50.0, value=17.9, step=0.5
            )
            skor_tes_awal = st.slider(
                "Skor Tes Awal (0–100)", min_value=0.0, max_value=100.0, value=62.1, step=0.5
            )
            jarak_rumah_ke_kantor_km = st.slider(
                "Jarak Rumah ke Kantor (km)", min_value=1.0, max_value=60.0, value=30.0, step=1.0
            )

        submitted = st.form_submit_button("Prediksi Keinginan Pindah Kerja", type="primary", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([{
            "indeks_pembangunan_kota": float(indeks_pembangunan_kota),
            "skor_kepuasan_kerja": float(skor_kepuasan_kerja),
            "ukuran_perusahaan": ukuran_perusahaan,
            "persentase_kenaikan_gaji": float(persentase_kenaikan_gaji),
            "jurusan": jurusan,
            "tipe_perusahaan": tipe_perusahaan,
            "jeda_pindah_kerja_thn": float(jeda_pindah_kerja_thn),
            "lama_pengalaman_thn": float(lama_pengalaman_thn),
            "estimasi_gaji_bulanan_juta": float(estimasi_gaji_bulanan_juta),
            "pendidikan": pendidikan,
            "pengalaman_relevan": pengalaman_relevan,
            "status_kuliah": status_kuliah,
            "jenis_kelamin": jenis_kelamin,
            "skor_tes_awal": float(skor_tes_awal),
            "jarak_rumah_ke_kantor_km": float(jarak_rumah_ke_kantor_km),
        }])

        if model is None:
            st.error("Model belum tersedia. Silakan hasilkan `model_terbaik_pindah_kerja.joblib` dari notebook terlebih dahulu.")
        else:
            predict_df = input_df.copy()
            expected_features = list(getattr(model, "feature_names_in_", []))
            if expected_features:
                for col in expected_features:
                    if col not in predict_df.columns:
                        predict_df[col] = np.nan
                predict_df = predict_df[expected_features]

            pred = int(model.predict(predict_df)[0])
            proba = float(model.predict_proba(predict_df)[0, 1]) if hasattr(model, "predict_proba") else float(pred)

            st.subheader("Hasil Prediksi")
            res_col1, res_col2 = st.columns([1.2, 1])
            with res_col1:
                if pred == 1:
                    st.error(f"**PREDIKSI: INGIN PINDAH KERJA (Kelas 1)** — Probabilitas: **{proba*100:.1f}%**")
                    st.write(
                        "**Rekomendasi:** Peserta ini berpotensi tinggi mencari pekerjaan baru setelah pelatihan. "
                        "Prioritaskan peserta untuk *pipeline* rekrutmen Data Scientist perusahaan."
                    )
                else:
                    st.success(f"**PREDIKSI: TIDAK INGIN PINDAH KERJA (Kelas 0)** — Probabilitas Pindah: **{proba*100:.1f}%**")
                    st.write(
                        "**Rekomendasi:** Peserta ini cenderung bertahan di pekerjaannya saat ini. "
                        "Fokuskan biaya rekrutmen aktif pada kandidat dengan skor kecenderungan pindah kerja lebih tinggi."
                    )
                st.progress(min(max(proba, 0.0), 1.0))

            with res_col2:
                fig, ax = plt.subplots(figsize=(4.5, 2.2))
                ax.barh(["Tidak Pindah (0)", "Ingin Pindah (1)"], [1 - proba, proba], color=["#2E86AB", "#E94F37"])
                ax.set_xlim(0, 1)
                ax.set_xlabel("Probabilitas")
                for i, v in enumerate([1 - proba, proba]):
                    ax.text(min(v + 0.02, 0.85), i, f"{v*100:.1f}%", va="center", fontweight="bold")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

# --- TAB 2: PENJELASAN FITUR ---
with tab_info:
    st.subheader("Daftar 15 Fitur Model (Top 15 Feature Importance)")
    feature_docs = pd.DataFrame([
        ("indeks_pembangunan_kota", "Numerik (0–1)", "Indeks pembangunan kota asal peserta (nilai >1 sudah dinormalisasi /10)."),
        ("skor_kepuasan_kerja", "Numerik (30–90)", "Skor kepuasan peserta terhadap pekerjaan saat ini."),
        ("ukuran_perusahaan", "Ordinal", "Jumlah karyawan perusahaan (<10 hingga 10000+; bug 'Oct-49' diperbaiki jadi '10-49')."),
        ("persentase_kenaikan_gaji", "Numerik (0–20%)", "Persentase kenaikan gaji terakhir di perusahaan saat ini."),
        ("jurusan", "Nominal", "Bidang jurusan pendidikan peserta."),
        ("tipe_perusahaan", "Nominal", "Jenis organisasi/perusahaan tempat bekerja saat ini."),
        ("jeda_pindah_kerja_thn", "Numerik (0–5)", "Selisih tahun antara pekerjaan sebelumnya dan saat ini."),
        ("lama_pengalaman_thn", "Numerik (0–21)", "Total lama pengalaman kerja dalam tahun (<1 -> 0, >20 -> 21)."),
        ("estimasi_gaji_bulanan_juta", "Numerik (Juta Rp)", "Perkiraan gaji bulanan peserta saat ini."),
        ("pendidikan", "Ordinal", "Jenjang pendidikan: SD < SMA < S1 < S2 < S3."),
        ("pengalaman_relevan", "Nominal", "Kepemilikan pengalaman kerja yang relevan (Ada / Tidak ada)."),
        ("status_kuliah", "Nominal", "Status perkuliahan peserta saat ini."),
        ("jenis_kelamin", "Nominal", "Jenis kelamin peserta (Laki-laki, Perempuan, Lainnya)."),
        ("skor_tes_awal", "Numerik (0–100)", "Skor tes awal pelatihan (placeholder 150/200/999 dibersihkan)."),
        ("jarak_rumah_ke_kantor_km", "Numerik (1–60)", "Jarak tempuh rumah ke kantor dalam kilometer.")
    ], columns=["Fitur", "Tipe", "Keterangan"])
    st.dataframe(feature_docs, use_container_width=True, hide_index=True)

# --- TAB 3: EVALUASI & FEATURE IMPORTANCE ---
with tab_eval:
    st.subheader("Perbandingan Model & Faktor Penentu Utama")
    if metadata:
        st.markdown(
            f"**Model Terbaik:** `{metadata.get('best_model_name', '-')}` | "
            f"**Skenario:** `{metadata.get('best_scenario', '-')}` | "
            f"**Kriteria:** {metadata.get('selection_criterion', '-')}"
        )

        cv_table = metadata.get("cv_comparison_table")
        test_table = metadata.get("test_comparison_table")
        legacy_table = metadata.get("comparison_table")

        if cv_table:
            st.markdown("**Tabel Evaluasi 5-Fold Stratified CV vs Test Set (Skenario 2 & 3 — Bebas Leakage)**")
            st.dataframe(pd.DataFrame(cv_table), use_container_width=True, hide_index=True)

        if test_table:
            st.markdown("**Tabel Perbandingan Lengkap 9 Model pada Test Set (3 Kategori × 3 Skenario)**")
            st.dataframe(pd.DataFrame(test_table), use_container_width=True, hide_index=True)
        elif legacy_table:
            st.markdown("**Tabel Perbandingan 9 Model (3 Kategori × 3 Skenario)**")
            st.dataframe(pd.DataFrame(legacy_table), use_container_width=True, hide_index=True)

        if "top_features" in metadata and len(metadata["top_features"]) > 0:
            st.markdown(
                f"**Top {len(metadata['top_features'])} Feature Importance — "
                f"{metadata.get('best_model_name', 'Model Terbaik')} (Permutation Importance F1-Score)**"
            )
            fi_df = pd.DataFrame(metadata["top_features"])
            fig, ax = plt.subplots(figsize=(8.5, 5.5))
            ax.barh(fi_df["Fitur"][::-1], fi_df["Importance"][::-1], color="#2E86AB")
            ax.set_xlabel("Importance")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        if "versions" in metadata:
            with st.expander("Versi Library Saat Training Model"):
                st.json(metadata["versions"])
    else:
        st.info("Tabel evaluasi model dan grafik *feature importance* akan tampil otomatis setelah `model_metadata.json` dihasilkan dari notebook.")
