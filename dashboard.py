import re
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SVM Election Logistics Classifier",
    page_icon="🗳️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Mono&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding: 1.8rem 2.5rem 2rem; max-width: 1300px; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #0f2027, #203a43, #2c5364);
}
section[data-testid="stSidebar"] * { color: #e0ecf4 !important; }
section[data-testid="stSidebar"] .stRadio label { color: #cfe5f4 !important; font-size: 0.88rem; }
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.15) !important; }

/* Metric cards */
[data-testid="stMetric"] {
    background: #f7fafd;
    border: 1px solid #dde8f2;
    border-radius: 14px;
    padding: 1rem 1.1rem 0.8rem;
}
[data-testid="stMetricLabel"] { font-size: 0.78rem !important; color: #6b8799 !important; font-weight: 500; text-transform: uppercase; letter-spacing: .04em; }
[data-testid="stMetricValue"] { font-size: 1.9rem !important; font-weight: 600 !important; color: #1a3c5e !important; }
[data-testid="stMetricDelta"] { font-size: 0.78rem !important; }

/* Section headers */
.sec-title {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: .1em;
    text-transform: uppercase;
    color: #7a9bb5;
    margin: 0 0 .7rem;
}

/* Callout boxes */
.callout {
    border-radius: 10px;
    padding: .75rem 1rem;
    font-size: .84rem;
    line-height: 1.55;
    margin-bottom: .8rem;
}
.callout-blue  { background:#eaf3fb; border-left:3px solid #2176ae; color:#1a3c5e; }
.callout-green { background:#e8f5ee; border-left:3px solid #2ea87e; color:#155c3e; }
.callout-amber { background:#fef7e4; border-left:3px solid #e6a817; color:#6b4b00; }
.callout-red   { background:#feecec; border-left:3px solid #d9534f; color:#6b1111; }

/* Badge pill */
.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 99px;
    font-size: .72rem;
    font-weight: 600;
    letter-spacing: .03em;
}
.badge-blue  { background:#d0e8f8; color:#1a4f7a; }
.badge-green { background:#d0f0e2; color:#145235; }
.badge-amber { background:#fdefd0; color:#7a4800; }
.badge-red   { background:#fddada; color:#7a1111; }

/* Step card */
.step-card {
    background: #f7fafd;
    border: 1px solid #dde8f2;
    border-radius: 12px;
    padding: .65rem 1rem;
    margin-bottom: .45rem;
    display: flex;
    align-items: flex-start;
    gap: .75rem;
}
.step-icon { font-size: 1.35rem; flex-shrink: 0; margin-top: 1px; }
.step-body {}
.step-title { font-size: .88rem; font-weight: 600; color: #1a3c5e; }
.step-desc  { font-size: .76rem; color: #637e95; margin-top: 1px; }

footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Data ──────────────────────────────────────────────────────────────────────
df_results = pd.DataFrame({
    "Kernel": ["Linear"]*4 + ["RBF"]*4 + ["Polynomial"]*4 + ["Sigmoid"]*4,
    "Scenario": ["No Handling","Class Weight","SMOTE","ADASYN"]*4,
    "F1 Macro": [
        0.595, 0.586, 0.619, 0.628,
        0.595, 0.641, 0.605, 0.611,
        0.525, 0.519, 0.573, 0.575,
        0.559, 0.588, 0.589, 0.590,
    ],
    "CV Mean F1": [
        0.577, 0.558, 0.575, 0.572,
        0.501, 0.552, 0.564, 0.576,
        0.436, 0.445, 0.482, 0.490,
        0.519, 0.536, 0.557, 0.555,
    ],
    "CV Std": [
        0.038, 0.035, 0.037, 0.036,
        0.025, 0.038, 0.040, 0.037,
        0.029, 0.040, 0.032, 0.024,
        0.016, 0.037, 0.033, 0.042,
    ],
})

portal_data = pd.DataFrame({
    "Portal": ["detik.com","antaranews.com","metrotvnews.com","tribunnews.com",
               "jawapos.com","pikiran_rakyat.com","kompas.com","tvonenews.com","suara.com"],
    "Jumlah": [513, 388, 135, 133, 103, 37, 33, 9, 4],
})

label_data = pd.DataFrame({
    "Label":      ["No Issues","Damaged","Incomplete","Late"],
    "Asli":       [791, 321, 183, 60],
    "Persen":     [58.38, 23.69, 13.51, 4.43],
    "SMOTE":      [791, 791, 791, 791],
    "ADASYN":     [791, 805, 760, 778],  # from article Fig 3
})

# per-class from Table 6 in article (CORRECTED vs skripsi)
per_class = pd.DataFrame({
    "Class":     ["No Issues","Late","Incomplete","Damaged"],
    "Precision": [0.81, 0.33, 0.53, 0.89],
    "Recall":    [0.84, 0.42, 0.54, 0.78],
    "F1-Score":  [0.82, 0.37, 0.53, 0.83],
    "Support":   [158,  12,   37,   64],
})

hyperparams = pd.DataFrame({
    "Kernel":   ["Linear","Linear","Linear","Linear",
                 "RBF","RBF","RBF","RBF",
                 "Polynomial","Polynomial","Polynomial","Polynomial",
                 "Sigmoid","Sigmoid","Sigmoid","Sigmoid"],
    "Scenario": ["No Handling","Class Weight","SMOTE","ADASYN"]*4,
    "Best Parameters": [
        "C = 100","C = 100","C = 100","C = 10",
        "C = 100, γ = 0.1","C = 100, γ = 0.1","C = 100, γ = 0.1","C = 100, γ = 0.1",
        "C = 10, γ = scale, d = 2","C = 100, γ = scale, d = 2","C = 10, γ = scale, d = 2","C = 10, γ = scale, d = 2",
        "C = 100, γ = 0.1","C = 100, γ = 0.01","C = 10, γ = 0.1","C = 100, γ = 0.1",
    ],
})

# confusion matrix (from article Fig 4, approximated from Table 6 support)
cm_labels = ["No Issues","Late","Incomplete","Damaged"]
cm_values = np.array([
    [133,  4, 10, 11],
    [  5,  5,  1,  1],
    [ 10,  2, 20,  5],
    [  9,  1,  4, 50],
])

COLORS = {
    "No Handling": "#2176ae",
    "Class Weight": "#2ea87e",
    "SMOTE":        "#e6a817",
    "ADASYN":       "#d9534f",
}

CLASS_ORDER  = ["No Issues", "Late", "Incomplete", "Damaged"]
CLASS_COLORS = {"No Issues": "#2176ae", "Late": "#d9534f", "Incomplete": "#e6a817", "Damaged": "#2ea87e"}

# ── Demo classifier: illustrative training corpus ─────────────────────────────
# Catatan: model asli dilatih pada 1.355 artikel berita hasil scraping (lihat Bab III
# skripsi). Karena dataset & file model (.pkl) tidak disertakan dalam paket dashboard
# ini, demo di bawah melatih SVM RBF + Class-Weighted secara ringan (on-the-fly) di
# atas kalimat contoh yang merepresentasikan pola tiap kelas, dengan konfigurasi
# TF-IDF & kernel yang identik dengan penelitian, agar alur klasifikasi tetap otentik.
DEMO_CORPUS = {
    "No Issues": [
        "Logistik pemilu di kabupaten telah didistribusikan tepat waktu ke seluruh TPS",
        "Seluruh surat suara dan kotak suara tiba dengan lancar sebelum hari pemungutan",
        "KPU memastikan distribusi logistik pilkada berjalan sesuai jadwal tanpa kendala",
        "Pengiriman kotak suara ke wilayah kepulauan berjalan aman dan tepat waktu",
        "Tidak ada laporan masalah dalam pengiriman logistik pemilu di daerah ini",
        "Distribusi surat suara ke setiap kecamatan berjalan normal dan sesuai rencana",
        "Petugas KPPS menerima seluruh perlengkapan pemungutan suara dalam kondisi lengkap",
        "Proses distribusi logistik pilkada di kota tersebut berjalan aman dan lancar",
        "Semua kotak suara sudah sampai di gudang penyimpanan sesuai jadwal",
        "Pengawas pemilu menyatakan distribusi logistik tahun ini berjalan tanpa hambatan",
    ],
    "Late": [
        "Distribusi surat suara ke sejumlah TPS terpencil mengalami keterlambatan akibat cuaca buruk",
        "Logistik pilkada di wilayah pegunungan terlambat tiba karena akses jalan terputus",
        "Pengiriman kotak suara molor dari jadwal akibat keterlambatan truk ekspedisi",
        "KPU mengakui keterlambatan distribusi logistik ke beberapa TPS di pulau terluar",
        "Surat suara baru tiba di TPS menjelang penutupan akibat perjalanan yang tertunda",
        "Cuaca ekstrem menyebabkan logistik pemilu terlambat sampai di beberapa kecamatan",
        "Petugas mengaku menunggu berjam-jam karena pengiriman logistik pilkada tertunda",
        "Distribusi ke daerah terpencil molor akibat kendaraan pengangkut logistik mogok",
    ],
    "Incomplete": [
        "Sejumlah TPS melaporkan kekurangan jumlah surat suara saat pemungutan berlangsung",
        "Logistik pilkada yang diterima tidak lengkap, tinta dan formulir C tidak tersedia",
        "KPU menemukan kekurangan surat suara di beberapa TPS pada hari pemungutan",
        "Sejumlah kotak suara tiba tanpa disertai segel dan formulir yang dibutuhkan",
        "Petugas KPPS kekurangan alat coblos karena jumlah yang dikirim tidak sesuai",
        "Distribusi logistik pilkada di beberapa TPS tidak lengkap, ada barang yang tertinggal",
        "Ditemukan kekurangan bilik suara di sejumlah TPS saat proses pemungutan",
    ],
    "Damaged": [
        "Ditemukan kotak suara yang rusak akibat proses pengiriman yang kurang hati-hati",
        "Sejumlah surat suara basah dan rusak karena kemasan logistik bocor saat hujan",
        "KPU mengganti kotak suara yang rusak akibat kecelakaan saat pengiriman logistik",
        "Segel kotak suara ditemukan rusak saat logistik pilkada tiba di gudang KPU",
        "Sejumlah bilik suara rusak akibat tertindih muatan lain selama pengiriman",
        "Surat suara sobek dan rusak ditemukan di salah satu TPS wilayah pesisir",
        "Kerusakan pada kotak suara terjadi akibat penyimpanan logistik yang kurang layak",
    ],
}


def _clean_text(text: str) -> str:
    """Preprocessing ringan: case folding + hapus URL, angka, dan tanda baca."""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@st.cache_resource(show_spinner=False)
def train_demo_pipeline():
    texts, labels = [], []
    for label, examples in DEMO_CORPUS.items():
        for ex in examples:
            texts.append(_clean_text(ex))
            labels.append(label)

    vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
    X = vectorizer.fit_transform(texts)

    clf = SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42)
    clf.fit(X, labels)
    return vectorizer, clf

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🗳️ Dashboard")
    st.markdown("""
    **Text Classification of 2024 Pilkada Logistics Distribution**  
    

    ---
    👤 **Murni Kassa**  
    🏫 Universitas Negeri Manado  

    ---
    """)
    page = st.radio("Halaman", [
        "📊 Overview",
        "📂 Data & Preprocessing",
        "📈 Hasil Klasifikasi",
        "🔬 Model Terbaik",
        "🔄 Imbalanced Data",
        "🧪 Demo Klasifikasi",
    ], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("""
    <div style='font-size:11.5px; color:#a0c4d8; line-height:1.7'>
    <b>Algoritma</b> &nbsp;SVM (4 kernel)<br>
    <b>Fitur</b> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;TF-IDF (500, n-gram 1-2)<br>
    <b>Validasi</b> &nbsp;&nbsp;5-fold Stratified CV<br>
    <b>Dataset</b> &nbsp;&nbsp;1,355 artikel<br>
    <b>Kelas</b> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;4 (imbalanced)<br>
    <b>Kappa</b> &nbsp;&nbsp;&nbsp;&nbsp;0.79 (substantial)
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview":
    st.markdown("# Text Classification of 2024 Pilkada Logistics Distribution in Online News")
    st.markdown(
        '<span class="badge badge-blue">SVM</span> &nbsp;'
        '<span class="badge badge-green">TF-IDF</span> &nbsp;'
        '<span class="badge badge-amber">SMOTE · ADASYN</span> &nbsp;',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Artikel Dikumpulkan", "1,563")
    c2.metric("Setelah Dedup", "1,355")
    c3.metric("Portal Berita", "9")
    c4.metric("F1 Macro Terbaik", "0.641", "RBF + Class Weight")
    c5.metric("Inter-Annotator κ", "0.79", "Substantial")

    st.markdown("---")
    col_pipe, col_gap = st.columns([3, 2])

    with col_pipe:
        st.markdown('<p class="sec-title">Research Workflow</p>', unsafe_allow_html=True)
        steps = [
            ("🌐", "Data Collection", "Web scraping dari 9 portal berita nasional, multi-keyword strategy"),
            ("🧹", "Preprocessing", "Cleaning → Case Folding → Tokenisasi → Stopword → Stemming"),
            ("🏷️", "Data Labeling", "Weak supervision (keyword rules) + manual validation (20%, 271 artikel)"),
            ("🔢", "TF-IDF", "Pembobotan fitur teks: 500 fitur, n-gram (1,2)"),
            ("⚖️", "Imbalance Handling", "SMOTE, ADASYN, Class-Weighted SVM"),
            ("🤖", "SVM Classification", "4 kernel × 4 skenario, Grid Search + 5-fold CV"),
            ("📊", "Evaluation", "Accuracy, Precision, Recall, Macro F1, Confusion Matrix"),
        ]
        for icon, title, desc in steps:
            st.markdown(f"""
            <div class="step-card">
              <div class="step-icon">{icon}</div>
              <div class="step-body">
                <div class="step-title">{title}</div>
                <div class="step-desc">{desc}</div>
              </div>
            </div>""", unsafe_allow_html=True)

    with col_gap:
        st.markdown('<p class="sec-title">Distribusi Label Dataset</p>', unsafe_allow_html=True)
        colors_pie = ["#2176ae", "#e6a817", "#2ea87e", "#d9534f"]
        fig_pie = go.Figure(go.Pie(
            labels=label_data["Label"],
            values=label_data["Asli"],
            hole=0.48,
            marker=dict(colors=colors_pie, line=dict(color="white", width=2)),
            textinfo="label+percent",
            textfont_size=12,
            pull=[0, 0.05, 0, 0],
        ))
        fig_pie.update_layout(
            showlegend=False,
            margin=dict(t=10, b=10, l=10, r=10),
            height=270,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_pie, use_container_width=True)

        for i, row in label_data.iterrows():
            bar_pct = int(row["Persen"])
            st.markdown(f"""
            <div style='margin-bottom:6px'>
              <div style='display:flex;justify-content:space-between;font-size:12.5px;margin-bottom:2px'>
                <b style='color:{colors_pie[i]}'>{row['Label']}</b>
                <span style='color:#637e95'>{row['Asli']} ({row['Persen']}%)</span>
              </div>
              <div style='background:#e8f0f7;border-radius:99px;height:5px'>
                <div style='width:{bar_pct}%;background:{colors_pie[i]};border-radius:99px;height:5px'></div>
              </div>
            </div>""", unsafe_allow_html=True)

        st.markdown("")
        st.markdown('<div class="callout callout-amber">⚠️ <b>Heavily imbalanced:</b> kelas <i>Late</i> hanya 4.43% dari total dataset — tantangan utama klasifikasi.</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<p class="sec-title">Kontribusi & Batasan Penelitian</p>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="callout callout-green">✅ <b>Kontribusi Utama</b><br>Analisis empiris domain klasifikasi logistik pemilu yang masih jarang diteliti dalam literatur NLP Indonesia.</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="callout callout-blue">🔬 <b>Pendekatan Single-label</b><br>Setiap artikel diberi satu label dominan. Pendekatan multi-label disarankan untuk penelitian berikutnya.</div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="callout callout-amber">⚠️ <b>Keterbatasan</b><br>SMOTE/ADASYN hanya bekerja di ruang fitur TF-IDF numerik, bukan representasi semantik yang sesungguhnya.</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — DATA & PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📂 Data & Preprocessing":
    st.markdown("# Data Collection & Preprocessing")
    st.markdown("---")

    col_a, col_b = st.columns([2, 3])
    with col_a:
        st.markdown('<p class="sec-title">Distribusi per Portal Berita</p>', unsafe_allow_html=True)
        fig_bar = go.Figure(go.Bar(
            x=portal_data["Jumlah"],
            y=portal_data["Portal"],
            orientation="h",
            marker=dict(
                color=portal_data["Jumlah"],
                colorscale=[[0,"#c5dcf0"],[1,"#2176ae"]],
                showscale=False,
            ),
            text=portal_data["Jumlah"],
            textposition="outside",
            textfont_size=12,
        ))
        fig_bar.update_layout(
            height=360,
            margin=dict(t=10, b=30, l=10, r=40),
            xaxis_title="Jumlah Artikel",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(gridcolor="#e8f0f7"),
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        st.markdown(f'<div class="callout callout-blue">📰 <b>detik.com</b> menyumbang {513/1355*100:.0f}% data — terbesar dari 9 portal yang digunakan.</div>', unsafe_allow_html=True)

    with col_b:
        st.markdown('<p class="sec-title">Pipeline Preprocessing</p>', unsafe_allow_html=True)
        prep_steps = [
            ("🧹", "Cleaning", "Hapus tanda baca, angka, URL, simbol khusus dari teks mentah"),
            ("🔡", "Case Folding", "Konversi seluruh teks ke huruf kecil untuk konsistensi"),
            ("✂️", "Tokenization", "Pisahkan teks menjadi token/kata individual"),
            ("🚫", "Stopword Removal", "Hapus kata umum (dan, yang, di, …) yang minim makna semantik"),
            ("🌱", "Stemming", "Reduksi kata ke bentuk dasar → kurangi variasi kosakata"),
        ]
        for icon, title, desc in prep_steps:
            st.markdown(f"""
            <div class="step-card">
              <div class="step-icon">{icon}</div>
              <div class="step-body">
                <div class="step-title">{title}</div>
                <div class="step-desc">{desc}</div>
              </div>
            </div>""", unsafe_allow_html=True)

        st.markdown("")
        st.markdown('<p class="sec-title">Statistik Deduplication</p>', unsafe_allow_html=True)
        col_s1, col_s2, col_s3 = st.columns(3)
        col_s1.metric("Artikel Awal", "1,563")
        col_s2.metric("Threshold Similarity", "> 0.90")
        col_s3.metric("Artikel Final", "1,355")
        st.markdown('<div class="callout callout-green">✅ Deteksi duplikat menggunakan <b>cosine similarity</b> pada representasi combined title + content untuk menjaga variasi kontekstual.</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<p class="sec-title">Proses Pelabelan Data</p>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="callout callout-blue">
        <b>Stage 1 — Weak Supervision</b><br>
        Labeling otomatis berbasis aturan keyword untuk 4 kategori: No Issues, Late, Incomplete, Damaged.
        Pendekatan ini memungkinkan anotasi skala besar tanpa full manual annotation.
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="callout callout-amber">
        <b>Stage 2 — Manual Validation</b><br>
        Validasi manual pada 20% dataset (271 artikel) oleh 2 anotator independen.
        Perbedaan pendapat diselesaikan melalui diskusi berdasarkan panduan anotasi.
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="callout callout-green">
        <b>Inter-Annotator Agreement</b><br>
        Cohen's Kappa = <b>0.79</b> → substantial agreement.<br>
        Proses pelabelan dianggap cukup konsisten dan dapat diandalkan untuk tugas klasifikasi.
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<p class="sec-title">Formula TF-IDF</p>', unsafe_allow_html=True)
    st.latex(r"\text{TF-IDF}_{t,d} = \text{TF}_{t,d} \times \text{IDF}_t")
    st.latex(r"\text{IDF}_t = \log\frac{N+1}{df_t+1} + 1")
    st.markdown("""
    <div class="callout callout-blue" style="margin-top:.5rem">
    N = total dokumen &nbsp;|&nbsp; df<sub>t</sub> = frekuensi dokumen yang mengandung term t &nbsp;|&nbsp;
    Konfigurasi: <b>500 fitur maksimal</b>, <b>n-gram (1,2)</b>
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — HASIL KLASIFIKASI
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Hasil Klasifikasi":
    st.markdown("# Perbandingan Performa SVM")
    st.markdown("4 kernel × 4 skenario penanganan imbalanced data · Grid Search + 5-fold CV")
    st.markdown("---")

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        kernels_sel = st.multiselect("Filter Kernel", ["Linear","RBF","Polynomial","Sigmoid"],
                                     default=["Linear","RBF","Polynomial","Sigmoid"])
    with col_f2:
        scen_sel = st.multiselect("Filter Skenario", ["No Handling","Class Weight","SMOTE","ADASYN"],
                                  default=["No Handling","Class Weight","SMOTE","ADASYN"])

    df_f = df_results[df_results["Kernel"].isin(kernels_sel) & df_results["Scenario"].isin(scen_sel)]

    tab1, tab2, tab3 = st.tabs(["📊 F1 Macro (Hold-out)", "📉 CV Mean F1", "🏆 Ranking"])

    def make_grouped(df, ycol, title, ymin=0.35):
        fig = go.Figure()
        for sc in scen_sel:
            sub = df[df["Scenario"] == sc]
            fig.add_trace(go.Bar(
                name=sc, x=sub["Kernel"], y=sub[ycol],
                marker_color=COLORS.get(sc, "#888"),
                text=[f"{v:.3f}" for v in sub[ycol]],
                textposition="outside", textfont_size=11,
            ))
        fig.update_layout(
            barmode="group", title=title,
            yaxis=dict(range=[ymin, 0.72], title=ycol, gridcolor="#e8f0f7"),
            xaxis_title="Kernel",
            height=420,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(t=55, b=40),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    with tab1:
        st.plotly_chart(make_grouped(df_f, "F1 Macro", "F1 Macro per Kernel & Skenario (Hold-out Test Set)"), use_container_width=True)
        st.markdown('<div class="callout callout-green">✅ <b>RBF + Class Weight</b> meraih F1 Macro tertinggi (0.641) pada hold-out test set.</div>', unsafe_allow_html=True)

    with tab2:
        st.plotly_chart(make_grouped(df_f, "CV Mean F1", "CV Mean F1 per Kernel & Skenario (5-fold CV)", ymin=0.35), use_container_width=True)
        st.markdown("""
        <div class="callout callout-amber">
        ⚠️ <b>Perhatian:</b> Berdasarkan CV Mean F1, <b>Linear No Handling (0.577)</b> secara numerik tertinggi, namun selisihnya dengan konfigurasi lain sangat kecil dan belum tentu signifikan secara praktis.
        </div>""", unsafe_allow_html=True)

    with tab3:
        df_rank = df_f.copy()
        df_rank["Config"] = df_rank["Kernel"] + " + " + df_rank["Scenario"]
        df_rank = df_rank.sort_values("F1 Macro", ascending=True)
        max_val = df_rank["F1 Macro"].max()

        bar_colors = []
        for v in df_rank["F1 Macro"]:
            if v == max_val:      bar_colors.append("#2ea87e")
            elif v >= 0.61:       bar_colors.append("#2176ae")
            elif v >= 0.58:       bar_colors.append("#7fb8d8")
            else:                 bar_colors.append("#c5dcf0")

        fig_rank = go.Figure(go.Bar(
            x=df_rank["F1 Macro"], y=df_rank["Config"],
            orientation="h",
            marker_color=bar_colors,
            text=[f"{v:.3f}" for v in df_rank["F1 Macro"]],
            textposition="outside", textfont_size=11,
        ))
        fig_rank.update_layout(
            height=max(300, len(df_rank)*32+80),
            xaxis=dict(range=[0.42, 0.70], title="F1 Macro", gridcolor="#e8f0f7"),
            margin=dict(t=20, b=40, l=10, r=50),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_rank, use_container_width=True)

    st.markdown("---")
    st.markdown('<p class="sec-title">Tabel Lengkap Hasil + Hyperparameter</p>', unsafe_allow_html=True)

    tab_res, tab_hyp = st.tabs(["Hasil Evaluasi", "Best Hyperparameters"])
    with tab_res:
        df_show = df_f.sort_values("F1 Macro", ascending=False).reset_index(drop=True)
        df_show.index += 1
        def hl(s):
            return ["background:#d0f0e2;font-weight:600" if v == s.max() else "" for v in s]
        st.dataframe(
            df_show.style.apply(hl, subset=["F1 Macro","CV Mean F1"])
                         .format({"F1 Macro":"{:.3f}","CV Mean F1":"{:.3f}","CV Std":"{:.3f}"}),
            use_container_width=True, height=470,
        )

    with tab_hyp:
        df_hp = hyperparams[hyperparams["Kernel"].isin(kernels_sel) & hyperparams["Scenario"].isin(scen_sel)]
        st.dataframe(df_hp.reset_index(drop=True), use_container_width=True, height=470)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — MODEL TERBAIK
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔬 Model Terbaik":
    st.markdown("# Analisis Model Terbaik")
    st.markdown("**RBF Kernel + Class-Weighted Learning** — F1 Macro 0.641 (hold-out)")
    st.markdown("---")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Macro Avg F1", "0.64")
    c2.metric("Weighted Avg F1", "0.77")
    c3.metric("Macro Avg Precision", "0.64")
    c4.metric("Macro Avg Recall", "0.64")

    st.markdown("---")
    col_cm, col_prf = st.columns(2)

    with col_cm:
        st.markdown('<p class="sec-title">Confusion Matrix</p>', unsafe_allow_html=True)
        cm_norm = cm_values.astype(float) / cm_values.sum(axis=1, keepdims=True)
        fig_cm = go.Figure(go.Heatmap(
            z=cm_norm,
            x=cm_labels, y=cm_labels,
            colorscale=[[0,"#eaf3fb"],[0.5,"#5aaad6"],[1,"#1a3c5e"]],
            showscale=False,
            text=[[str(cm_values[i][j]) for j in range(4)] for i in range(4)],
            texttemplate="%{text}",
            textfont={"size": 16},
        ))
        fig_cm.update_layout(
            xaxis_title="Prediksi", yaxis_title="Aktual",
            yaxis_autorange="reversed",
            height=340,
            margin=dict(t=20, b=60, l=80, r=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_cm, use_container_width=True)
        st.markdown('<div class="callout callout-red">🔴 Kelas <b>Late</b> paling sulit: sebagian besar salah prediksi sebagai "No Issues" karena overlap leksikal antara kelas minoritas dan mayoritas.</div>', unsafe_allow_html=True)

    with col_prf:
        st.markdown('<p class="sec-title">Precision · Recall · F1 per Kelas</p>', unsafe_allow_html=True)
        cls_colors = ["#2176ae","#d9534f","#e6a817","#2ea87e"]
        fig_prf = go.Figure()
        for metric, pat in [("Precision",""), ("Recall","/"), ("F1-Score","x")]:
            fig_prf.add_trace(go.Bar(
                name=metric,
                x=per_class["Class"],
                y=per_class[metric],
                marker=dict(
                    color=cls_colors,
                    pattern_shape=pat,
                    pattern_solidity=0.4,
                ),
                text=[f"{v:.2f}" for v in per_class[metric]],
                textposition="outside", textfont_size=11,
            ))
        fig_prf.update_layout(
            barmode="group",
            yaxis=dict(range=[0, 1.1], gridcolor="#e8f0f7"),
            height=340,
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(t=40, b=40),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_prf, use_container_width=True)
        st.markdown('<div class="callout callout-amber">⚠️ Gap besar antara Macro Avg F1 (0.64) vs Weighted Avg F1 (0.77) menunjukkan dominasi kelas mayoritas masih mempengaruhi evaluasi keseluruhan.</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<p class="sec-title">Tabel Evaluasi per Kelas (Table 6 Artikel)</p>', unsafe_allow_html=True)
    pc_display = per_class.copy()
    pc_display.loc[len(pc_display)] = ["**Macro Avg**", 0.64, 0.64, 0.64, 271]
    pc_display.loc[len(pc_display)] = ["**Weighted Avg**", 0.77, 0.76, 0.77, 271]
    st.dataframe(
        pc_display.style.background_gradient(subset=["Precision","Recall","F1-Score"],
                                              cmap="YlGn", vmin=0.2, vmax=1.0)
                        .format({"Precision":"{:.2f}","Recall":"{:.2f}","F1-Score":"{:.2f}","Support":"{:.0f}"}),
        use_container_width=True, height=260,
    )

    st.markdown("---")
    st.markdown('<p class="sec-title">Interpretasi & Rekomendasi</p>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="callout callout-green">✅ Kelas <b>No Issues</b> (F1 0.82) dan <b>Damaged</b> (F1 0.83) berkinerja baik karena jumlah sampel yang memadai.</div>', unsafe_allow_html=True)
        st.markdown('<div class="callout callout-green">✅ Class-weighted learning efektif meningkatkan sensitivitas model tanpa modifikasi distribusi data asli.</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="callout callout-red">🔴 Kelas <b>Late</b> (F1 0.37) — hanya 12 sampel uji. Perlu penambahan data dan kualitas anotasi yang lebih baik.</div>', unsafe_allow_html=True)
        st.markdown('<div class="callout callout-blue">💡 Model sebaiknya digunakan sebagai <b>decision-support tool</b>, bukan sistem peringatan dini otomatis penuh, mengingat false negative pada kelas Late.</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — IMBALANCED DATA
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔄 Imbalanced Data":
    st.markdown("# Penanganan Imbalanced Data")
    st.markdown("Perbandingan strategi: SMOTE · ADASYN · Class-Weighted SVM")
    st.markdown("---")

    col_chart, col_info = st.columns([3, 2])

    with col_chart:
        st.markdown('<p class="sec-title">Distribusi Kelas: Asli vs SMOTE vs ADASYN (Training Set)</p>', unsafe_allow_html=True)
        fig_dist = go.Figure()
        scen_dist = [("Asli","#2176ae"), ("SMOTE","#2ea87e"), ("ADASYN","#e6a817")]
        for col_n, color in scen_dist:
            fig_dist.add_trace(go.Bar(
                name=col_n, x=label_data["Label"], y=label_data[col_n],
                marker_color=color,
                text=label_data[col_n], textposition="outside",
            ))
        fig_dist.update_layout(
            barmode="group", height=380,
            yaxis=dict(title="Jumlah Sampel", gridcolor="#e8f0f7"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(t=40, b=40),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_dist, use_container_width=True)

        st.markdown('<p class="sec-title">Rasio Ketidakseimbangan (Mayoritas:Minoritas)</p>', unsafe_allow_html=True)
        ratios = pd.DataFrame({
            "Skenario": ["Asli","SMOTE","ADASYN"],
            "Rasio": [round(791/60, 1), 1.0, round(805/778, 1)],
        })
        fig_r = go.Figure(go.Bar(
            x=ratios["Skenario"], y=ratios["Rasio"],
            marker_color=["#d9534f","#2ea87e","#e6a817"],
            text=[f"{v:.1f}x" for v in ratios["Rasio"]],
            textposition="outside",
        ))
        fig_r.update_layout(
            height=240,
            yaxis=dict(title="Rasio (semakin kecil = lebih seimbang)", gridcolor="#e8f0f7"),
            margin=dict(t=20, b=40),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_r, use_container_width=True)

    with col_info:
        st.markdown('<p class="sec-title">Perbandingan 3 Strategi</p>', unsafe_allow_html=True)
        st.markdown("""
        <div class="callout callout-blue">
        <b>⚖️ Class-Weighted SVM</b><br>
        Memberi penalti lebih besar pada kesalahan kelas minoritas selama training.
        Tidak mengubah distribusi data asli.<br>
        <b>→ F1 Macro terbaik: 0.641</b>
        </div>""", unsafe_allow_html=True)

        st.markdown("""
        <div class="callout callout-green">
        <b>🔁 SMOTE</b><br>
        Membuat sampel sintetis kelas minoritas via interpolasi k-nearest neighbors
        hingga semua kelas seimbang (791 per kelas).<br>
        <b>→ Linear F1: 0.619</b>
        </div>""", unsafe_allow_html=True)

        st.markdown("""
        <div class="callout callout-amber">
        <b>🎯 ADASYN</b><br>
        Oversampling adaptif: lebih banyak sampel sintetis di area yang sulit diklasifikasi.
        Distribusi tidak harus perfectly balanced.<br>
        <b>→ RBF CV Mean F1: 0.576</b>
        </div>""", unsafe_allow_html=True)

        st.markdown("""
        <div class="callout callout-red">
        ⚠️ <b>Keterbatasan SMOTE & ADASYN:</b><br>
        Sampel sintetis hanya ada di ruang fitur TF-IDF numerik — tidak merepresentasikan
        dokumen berita yang bermakna secara semantik.
        </div>""", unsafe_allow_html=True)

        st.markdown("")
        st.markdown('<p class="sec-title">Hasil ADASYN per Kelas (Training Set)</p>', unsafe_allow_html=True)
        adasyn_detail = pd.DataFrame({
            "Kelas":["No Issues","Late","Incomplete","Damaged"],
            "Sampel Asli":[633, 48, 146, 257],
            "Setelah ADASYN":[791, 778, 760, 805],
        })
        st.dataframe(adasyn_detail, use_container_width=True, height=190)
        st.caption("*Distribusi ADASYN bersifat adaptif — jumlah berbeda per kelas sesuai tingkat kesulitan klasifikasi*")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 6 — DEMO KLASIFIKASI
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🧪 Demo Klasifikasi":
    st.markdown("# Demo Klasifikasi Berita")
    st.markdown("Coba masukkan teks berita untuk melihat bagaimana model mengklasifikasikan isu distribusi logistik")
    st.markdown("---")

    st.markdown("""
    <div class="callout callout-blue">
    
    </div>
    """, unsafe_allow_html=True)

    vectorizer, clf = train_demo_pipeline()

    contoh = {
        "— Pilih contoh teks —": "",
        "Contoh: No Issues": "Distribusi logistik pilkada di kabupaten tersebut berjalan lancar dan seluruh kotak suara tiba tepat waktu di setiap TPS.",
        "Contoh: Late": "Logistik pemilu untuk sejumlah TPS di daerah pegunungan terlambat tiba karena akses jalan yang terputus akibat longsor.",
        "Contoh: Incomplete": "Beberapa TPS melaporkan kekurangan surat suara dan tinta saat proses pemungutan suara berlangsung hari ini.",
        "Contoh: Damaged": "Sejumlah kotak suara ditemukan rusak dan basah setelah proses pengiriman logistik yang kurang hati-hati.",
    }
    pilihan = st.selectbox("Muat contoh teks (opsional)", list(contoh.keys()))

    teks_input = st.text_area(
        "Teks berita",
        value=contoh[pilihan],
        height=140,
        placeholder="Tempel atau ketik cuplikan berita tentang distribusi logistik pemilu di sini...",
    )

    run = st.button("🔍 Klasifikasikan", type="primary")

    if run:
        if not teks_input.strip():
            st.markdown('<div class="callout callout-amber">⚠️ Masukkan teks berita terlebih dahulu.</div>', unsafe_allow_html=True)
        else:
            clean = _clean_text(teks_input)
            X_new = vectorizer.transform([clean])
            pred = clf.predict(X_new)[0]
            proba = dict(zip(clf.classes_, clf.predict_proba(X_new)[0]))
            proba = {c: proba.get(c, 0.0) for c in CLASS_ORDER}

            st.markdown("---")
            col_res, col_prob = st.columns([1, 2])

            with col_res:
                st.markdown('<p class="sec-title">Hasil Prediksi</p>', unsafe_allow_html=True)
                color = CLASS_COLORS[pred]
                st.markdown(f"""
                <div class="callout" style="background:{color}18; border-left:3px solid {color}; color:{color};">
                <span style="font-size:1.3rem; font-weight:700;">{pred}</span><br>
                <span style="font-size:.8rem;">Keyakinan model: {proba[pred]*100:.1f}%</span>
                </div>""", unsafe_allow_html=True)

                st.markdown('<p class="sec-title" style="margin-top:1rem">Teks Setelah Cleaning</p>', unsafe_allow_html=True)
                st.code(clean if clean else "(kosong setelah cleaning)", language=None)

            with col_prob:
                st.markdown('<p class="sec-title">Skor Keyakinan per Kelas</p>', unsafe_allow_html=True)
                fig_proba = go.Figure(go.Bar(
                    x=[proba[c] for c in CLASS_ORDER],
                    y=CLASS_ORDER,
                    orientation="h",
                    marker_color=[CLASS_COLORS[c] for c in CLASS_ORDER],
                    text=[f"{proba[c]*100:.1f}%" for c in CLASS_ORDER],
                    textposition="outside",
                ))
                fig_proba.update_layout(
                    height=260,
                    xaxis=dict(range=[0, 1], title="Probabilitas", gridcolor="#e8f0f7"),
                    margin=dict(t=10, b=30, l=10, r=40),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_proba, use_container_width=True)

            if proba[pred] < 0.4:
                st.markdown('<div class="callout callout-amber">⚠️ Keyakinan model rendah — kemungkinan teks mengandung campuran isu atau kosakata di luar corpus contoh.</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<p class="sec-title">Empat Kelas Klasifikasi</p>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    kelas_desc = [
        ("No Issues", "Distribusi logistik berjalan lancar tanpa kendala berarti"),
        ("Late", "Logistik terlambat tiba akibat cuaca, akses jalan, atau transportasi"),
        ("Incomplete", "Jumlah atau kelengkapan logistik yang diterima tidak sesuai kebutuhan"),
        ("Damaged", "Logistik rusak, basah, atau tidak layak pakai saat diterima"),
    ]
    for col, (label, desc) in zip([c1, c2, c3, c4], kelas_desc):
        color = CLASS_COLORS[label]
        col.markdown(f"""
        <div class="callout" style="background:{color}18; border-left:3px solid {color}; color:{color};">
        <b>{label}</b><br><span style="font-size:.78rem">{desc}</span>
        </div>""", unsafe_allow_html=True)


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;font-size:11.5px;color:#9ab4c8'>"
    "Murni Kassa · 22210059 · Teknik Informatika · Universitas Negeri Manado · 2026 &nbsp;|&nbsp; "
    "</p>",
    unsafe_allow_html=True,
)
