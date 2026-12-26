import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PLACEHOLDERS = {'?', '-', 'tidak diisi', 'nan', 'none', ''}
VALID_COMPANY_SIZES = {
    '<10', '10-49', '50-99', '100-500',
    '500-999', '1000-4999', '5000-9999', '10000+'
}

class IQRClipper(BaseEstimator, TransformerMixin):
    """Transformer penanganan outlier menggunakan IQR Clipping (bebas data leakage)."""
    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X_arr, 25, axis=0)
        q3 = np.nanpercentile(X_arr, 75, axis=0)
        iqr = q3 - q1
        self.lower_bounds_ = q1 - self.factor * iqr
        self.upper_bounds_ = q3 + self.factor * iqr
        self.n_features_in_ = X_arr.shape[1]
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=float)
        return np.clip(X_arr, self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.asarray([f'x{i}' for i in range(self.n_features_in_)], dtype=object)
        return np.asarray(input_features, dtype=object)

def _parse_experience(val):
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)
    s = str(val).strip().lower().replace(' tahun', '').strip()
    if s in PLACEHOLDERS:
        return np.nan
    if s == '<1':
        return 0.0
    if s == '>20':
        return 21.0
    try:
        return float(s)
    except ValueError:
        return np.nan

def _parse_job_gap(val):
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)
    s = str(val).strip().lower()
    if s in PLACEHOLDERS:
        return np.nan
    mapping = {
        'belum pernah': 0.0,
        'never': 0.0,
        '0': 0.0,
        '1': 1.0,
        '2': 2.0,
        '3': 3.0,
        '4': 4.0,
        '>4': 5.0
    }
    if s in mapping:
        return mapping[s]
    try:
        return float(s)
    except ValueError:
        return np.nan

def _clean_company_size(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    s_low = s.lower()
    if s_low in PLACEHOLDERS:
        return np.nan
    if s_low == 'oct-49':
        return '10-49'
    return s if s in VALID_COMPANY_SIZES else np.nan

def _clean_certification(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    s_low = s.lower()
    if s_low in PLACEHOLDERS:
        return np.nan
    if s_low == 'tidak ada':
        return 'Tidak Ada'
    if s_low == 'data science bootcamp':
        return 'Data Science Bootcamp'
    return 'Sertifikasi Lain'

def clean_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Pembersihan fitur deterministik & idempoten (aman untuk training & inferensi Streamlit)."""
    d = raw_df.copy()

    # Standardisasi whitespace & placeholder case-insensitive pada kolom objek/string
    obj_cols = d.select_dtypes(include=['object', 'string']).columns.tolist()
    for col in obj_cols:
        s = d[col].astype(str).str.strip()
        d.loc[s.str.lower().isin(PLACEHOLDERS), col] = np.nan
        valid_mask = d[col].notna()
        d.loc[valid_mask, col] = s[valid_mask]

    # Standarisasi penulisan kategori (case-insensitive & idempoten)
    if 'status_kuliah' in d.columns:
        d['status_kuliah'] = d['status_kuliah'].str.lower().map({
            'tidak kuliah': 'Tidak kuliah',
            'kuliah penuh waktu': 'Kuliah penuh waktu',
            'kuliah paruh waktu': 'Kuliah paruh waktu'
        })
    if 'pendidikan' in d.columns:
        d['pendidikan'] = d['pendidikan'].str.lower().map({
            'sd': 'SD', 'sma': 'SMA', 's1': 'S1', 's2': 'S2', 's3': 'S3'
        })
    if 'jurusan' in d.columns:
        d['jurusan'] = d['jurusan'].str.lower().map({
            'stem': 'STEM', 'humaniora': 'Humaniora', 'bisnis': 'Bisnis',
            'seni': 'Seni', 'lainnya': 'Lainnya', 'tanpa jurusan': 'Tanpa jurusan'
        })
    if 'ukuran_perusahaan' in d.columns:
        d['ukuran_perusahaan'] = d['ukuran_perusahaan'].apply(_clean_company_size)
    if 'lama_pengalaman_thn' in d.columns:
        d['lama_pengalaman_thn'] = d['lama_pengalaman_thn'].apply(_parse_experience)
    if 'jeda_pindah_kerja_thn' in d.columns:
        d['jeda_pindah_kerja_thn'] = d['jeda_pindah_kerja_thn'].apply(_parse_job_gap)
    if 'sertifikasi_it' in d.columns:
        d['sertifikasi_it'] = d['sertifikasi_it'].apply(_clean_certification)

    # Perbaikan anomali skala & outlier ekstrem numerik (idempoten)
    if 'indeks_pembangunan_kota' in d.columns:
        ipk = pd.to_numeric(d['indeks_pembangunan_kota'], errors='coerce')
        ipk = np.where((ipk > 1.0) & (ipk <= 10.0), ipk / 10.0, ipk)
        ipk = np.where((ipk > 10.0) & (ipk <= 100.0), ipk / 100.0, ipk)
        ipk = np.where((ipk < 0.0) | (ipk > 1.0), np.nan, ipk)
        d['indeks_pembangunan_kota'] = ipk
    if 'jam_pelatihan' in d.columns:
        jp = pd.to_numeric(d['jam_pelatihan'], errors='coerce')
        d['jam_pelatihan'] = np.where((jp < 0) | (jp > 350), np.nan, jp)
    if 'skor_tes_awal' in d.columns:
        st = pd.to_numeric(d['skor_tes_awal'], errors='coerce')
        d['skor_tes_awal'] = np.where((st < 0) | (st > 100), np.nan, st)

    return d
