# Dashboard Klasifikasi Teks Distribusi Logistik Pilkada 2024

Dashboard Streamlit untuk visualisasi hasil penelitian skripsi:
**"Klasifikasi Teks Distribusi Logistik Pilkada 2024 Menggunakan Support Vector Machine"**

👤 Murni Kassa · 22210059 · Teknik Informatika · Universitas Negeri Manado · 2026

---

## Cara Menjalankan

### 1. Install dependensi
```bash
pip install -r requirements.txt
```

### 2. Jalankan dashboard
```bash
streamlit run dashboard.py
```

### 3. Buka di browser
```
http://localhost:8501
```

---

## Fitur Dashboard

| Halaman | Isi |
|---|---|
| 📊 Ringkasan | Metric utama, pipeline metodologi, distribusi label, identifikasi masalah |
| 📈 Hasil Klasifikasi | Tabel & grafik F1 Macro + CV Mean F1, ranking 16 konfigurasi, filter interaktif |
| 🔬 Analisis Model Terbaik | Confusion matrix, presisi/recall/F1 per kelas (RBF + Class Weight) |
| 🔄 Distribusi Data | Perbandingan Asli vs SMOTE vs ADASYN, rasio imbalance |
| 🧪 Demo Klasifikasi | Coba klasifikasikan teks berita secara langsung (SVM RBF + Class-Weighted dilatih ringan pada contoh ilustratif) |

---

## Teknologi

- **Streamlit** — framework dashboard
- **Plotly** — grafik interaktif
- **Pandas + NumPy** — pengolahan data
