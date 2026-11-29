import html
import sys

# Workaround: di environment ini pyarrow 21 membuat segfault saat Keras/TensorFlow
# di-import (lewat pandas). Aplikasi ini tidak memakai pyarrow, jadi import-nya
# kita blokir lebih awal agar pandas memakai fallback tanpa pyarrow.
sys.modules["pyarrow"] = None

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

# =====================================================================
# 0. KONFIGURASI HALAMAN & STYLE
# =====================================================================
st.set_page_config(
    page_title="CowScan — Deteksi Penyakit Kulit Sapi",
    page_icon="🐄",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --ink: #18362b;
    --muted: #6b7d73;
    --green: #2f8f5b;
    --green-dark: #1e6d45;
    --mint: #e8f5ec;
    --cream: #f7f5ef;
    --line: #dfe9e1;
    --red: #c95d4e;
}

html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif !important; }
.stApp {
    background: linear-gradient(180deg, #fbfaf6 0%, #f4f8f3 55%, #eef4ee 100%);
}
.block-container {
    max-width: 1140px !important;
    padding-top: 2rem !important;
    padding-bottom: 3rem !important;
}
h1, h2, h3, h4 { color: var(--ink) !important; letter-spacing: -.02em; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #f1f7f1 0%, #fbfaf6 100%) !important;
    border-right: 1px solid var(--line);
}
.side-brand { display: flex; align-items: center; gap: .7rem; padding: .4rem 0 .2rem; }
.side-logo {
    width: 44px; height: 44px; border-radius: 14px;
    background: linear-gradient(135deg, #247a4d, #4db47b);
    display: grid; place-items: center; font-size: 1.4rem;
    box-shadow: 0 8px 18px rgba(47, 143, 91, .25);
}
.side-brand b { display: block; color: var(--ink); font-size: 1.05rem; font-weight: 800; }
.side-brand span { display: block; color: var(--muted); font-size: .72rem; }
.side-title {
    font-size: .68rem; font-weight: 800; letter-spacing: .14em;
    color: var(--green-dark); text-transform: uppercase; margin: 1.2rem 0 .5rem;
}
.side-text { color: var(--muted); font-size: .82rem; line-height: 1.65; margin: 0; }
.side-list { margin: 0; padding-left: 1.1rem; color: var(--muted); font-size: .82rem; line-height: 1.9; }
.side-note {
    background: #fff; border: 1px solid var(--line); border-radius: 14px;
    padding: .8rem .9rem; color: var(--muted); font-size: .76rem; line-height: 1.6;
}

/* ---------- Hero ---------- */
.hero {
    position: relative; overflow: hidden;
    display: grid; grid-template-columns: 1.45fr .55fr; gap: 2rem; align-items: center;
    padding: 2.5rem 2.8rem; border-radius: 28px; color: #fff;
    background: linear-gradient(135deg, #154b34 0%, #247a4d 55%, #3ea36a 100%);
    box-shadow: 0 24px 55px rgba(24, 76, 51, .22);
}
.hero::after {
    content: ""; position: absolute; width: 360px; height: 360px;
    right: -120px; top: -170px; border-radius: 50%; background: rgba(255,255,255,.07);
}
.hero h1 { color: #fff !important; font-size: clamp(2rem, 3.4vw, 3rem); line-height: 1.12; margin: .8rem 0 .9rem; font-weight: 800; }
.hero h1 em { font-style: normal; color: #c9f2d8; }
.hero p { color: rgba(255,255,255,.82); max-width: 530px; line-height: 1.7; margin: 0; font-size: .95rem; }
.eyebrow {
    display: inline-block; padding: .35rem .8rem; border-radius: 99px;
    background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.2);
    font-size: .7rem; font-weight: 700; letter-spacing: .08em;
}
.hero-tags { display: flex; gap: .5rem; flex-wrap: wrap; margin-top: 1.4rem; }
.hero-tags span {
    background: rgba(255,255,255,.12); border-radius: 8px; padding: .35rem .65rem;
    font-size: .73rem; font-weight: 600; color: rgba(255,255,255,.92);
}
.hero-art { position: relative; display: grid; place-items: center; min-height: 190px; }
.cow-orb {
    width: 168px; height: 168px; border-radius: 50%; display: grid; place-items: center;
    font-size: 5rem; background: rgba(255,255,255,.14);
    box-shadow: inset 0 0 0 1px rgba(255,255,255,.22), 0 18px 40px rgba(0,0,0,.12);
}
.float-chip {
    position: absolute; background: #fff; color: var(--ink); border-radius: 10px;
    padding: .4rem .7rem; font-size: .72rem; font-weight: 700;
    box-shadow: 0 10px 24px rgba(0,0,0,.14);
}
.float-chip.one { top: 8%; right: -4%; }
.float-chip.two { bottom: 12%; left: -2%; }

/* ---------- Section heading ---------- */
.section-head { display: flex; align-items: center; gap: .8rem; margin: 2.2rem 0 1rem; }
.section-num {
    width: 34px; height: 34px; flex: 0 0 34px; border-radius: 11px;
    background: var(--mint); color: var(--green-dark); display: grid; place-items: center;
    font-size: .78rem; font-weight: 800;
}
.section-head h2 { margin: 0; font-size: 1.15rem; font-weight: 800; }
.section-head p { margin: .12rem 0 0; color: var(--muted); font-size: .82rem; }

/* ---------- Step cards ---------- */
.step-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; }
.step-card {
    background: #fff; border: 1px solid var(--line); border-radius: 18px;
    padding: 1.15rem 1.25rem; box-shadow: 0 8px 24px rgba(31,80,55,.05);
}
.step-card .ico {
    width: 36px; height: 36px; border-radius: 10px; background: var(--mint);
    display: grid; place-items: center; font-size: 1.1rem; margin-bottom: .7rem;
}
.step-card b { display: block; font-size: .92rem; color: var(--ink); }
.step-card span { display: block; margin-top: .25rem; font-size: .78rem; color: var(--muted); line-height: 1.5; }

/* ---------- Panel & uploader ---------- */
.panel {
    background: #fff; border: 1px solid var(--line); border-radius: 22px;
    padding: 1.5rem 1.6rem; box-shadow: 0 12px 30px rgba(31,80,55,.06);
}
.panel-head { display: flex; gap: .85rem; align-items: flex-start; margin-bottom: 1rem; }
.panel-head h3 { margin: 0; font-size: 1.02rem; font-weight: 800; }
.panel-head p { margin: .2rem 0 0; color: var(--muted); font-size: .82rem; }
[data-testid="stFileUploader"] {
    background: #f8fbf8; border: 1.5px dashed #a9cdb5;
    border-radius: 16px; padding: .35rem;
}
[data-testid="stFileUploader"] section { background: transparent !important; border: 0 !important; padding: .7rem !important; }

/* ---------- Preview & actions ---------- */
.preview-wrap {
    background: #f3f6f2; border: 1px solid var(--line); border-radius: 18px;
    padding: .6rem; overflow: hidden;
}
.preview-wrap [data-testid="stImage"] img { border-radius: 12px; }
.ready-card {
    background: var(--mint); border: 1px solid #cde7d5; border-radius: 16px;
    padding: 1rem 1.1rem; margin-bottom: .9rem;
}
.ready-card b { color: var(--green-dark); font-size: .92rem; }
.ready-card p { color: #577563; font-size: .8rem; line-height: 1.55; margin: .35rem 0 0; }
button[kind="primary"], [data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #247a4d, #3ea36a) !important;
    color: #fff !important; border: 0 !important; border-radius: 12px !important;
    font-weight: 700 !important; padding: .6rem 1rem !important;
    box-shadow: 0 8px 18px rgba(47,143,91,.25) !important;
}
button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
    filter: brightness(1.06); color: #fff !important;
}
button[kind="secondary"], [data-testid="stBaseButton-secondary"] {
    border: 1px solid var(--line) !important; border-radius: 12px !important;
    background: #fff !important; color: var(--ink) !important; font-weight: 600 !important;
}

/* ---------- Result ---------- */
.result-card {
    display: grid; grid-template-columns: auto 1fr auto; gap: 1.2rem; align-items: center;
    padding: 1.5rem; border-radius: 22px; border: 1px solid var(--line);
    background: linear-gradient(135deg, #fff, #f3f9f5);
    box-shadow: 0 14px 32px rgba(31,80,55,.08);
}
.result-card.sick { background: linear-gradient(135deg, #fff, #fff4ef); border-color: #f0cdbf; }
.result-icon {
    width: 56px; height: 56px; border-radius: 16px; display: grid; place-items: center;
    font-size: 1.7rem; background: var(--mint);
}
.result-card.sick .result-icon { background: #fbe3d9; }
.result-kicker { font-size: .66rem; letter-spacing: .14em; font-weight: 800; color: var(--green); }
.result-card.sick .result-kicker { color: var(--red); }
.result-title { font-size: 1.3rem; font-weight: 800; color: var(--ink); margin: .25rem 0 .35rem; }
.result-title strong { color: var(--green); }
.result-card.sick .result-title strong { color: var(--red); }
.result-card p { margin: 0; color: var(--muted); font-size: .84rem; line-height: 1.6; }
.gauge { text-align: right; padding-left: 1.2rem; border-left: 1px solid var(--line); }
.gauge-value { font-size: 2.2rem; font-weight: 800; color: var(--ink); line-height: 1; }
.gauge-value span { font-size: 1rem; color: var(--muted); margin-left: .1rem; }
.gauge-label { font-size: .72rem; color: var(--muted); margin-top: .35rem; }

.prob-card {
    background: #fff; border: 1px solid var(--line); border-radius: 18px;
    padding: 1.1rem 1.3rem; margin-top: 1rem;
}
.prob-card .prob-head { font-size: .78rem; font-weight: 700; color: var(--muted); margin-bottom: .7rem; }
.prob-row { display: flex; align-items: center; gap: .8rem; margin: .55rem 0; }
.prob-name { width: 52px; font-size: .8rem; font-weight: 700; color: var(--ink); }
.prob-track { flex: 1; height: 9px; border-radius: 99px; background: #edf1ed; overflow: hidden; }
.prob-fill { height: 100%; border-radius: 99px; background: linear-gradient(90deg, #2f8f5b, #66c48d); }
.prob-fill.sick { background: linear-gradient(90deg, #c95d4e, #e59a6f); }
.prob-val { width: 46px; text-align: right; font-size: .78rem; color: var(--muted); font-variant-numeric: tabular-nums; }

.disclaimer {
    margin-top: 1rem; padding: .8rem 1rem; border-radius: 14px;
    background: #fff8ed; border: 1px solid #f2dfc2;
    color: #8a6a3c; font-size: .78rem; line-height: 1.6;
}
.footer {
    text-align: center; color: #93a49a; font-size: .75rem;
    margin-top: 3rem; padding-top: 1.2rem; border-top: 1px solid var(--line);
}

@media (max-width: 760px) {
    .hero { grid-template-columns: 1fr; padding: 2rem; }
    .hero-art { display: none; }
    .step-grid { grid-template-columns: 1fr; }
    .result-card { grid-template-columns: auto 1fr; }
    .gauge { grid-column: 1 / -1; border-left: 0; border-top: 1px solid var(--line); padding: .9rem 0 0; text-align: left; }
}
"""

st.markdown(f"<style>{CUSTOM_CSS}</style>", unsafe_allow_html=True)

# =====================================================================
# 1. LOAD MODEL
# =====================================================================
@st.cache_resource  # biar model tidak di-load ulang setiap refresh
def load_my_model():
    path = "model_sapi_cnn.h5"
    try:
        return tf.keras.models.load_model(path)
    except TypeError as error:
        # Keras lama menolak `quantization_config` pada layer Dense yang
        # disimpan oleh Keras versi baru. Buang kunci tersebut saat load.
        if "quantization_config" not in str(error):
            raise
        original_from_config = tf.keras.layers.Dense.from_config.__func__

        def from_config(cls, config):
            config.pop("quantization_config", None)
            return original_from_config(cls, config)

        tf.keras.layers.Dense.from_config = classmethod(from_config)
        try:
            return tf.keras.models.load_model(path)
        finally:
            tf.keras.layers.Dense.from_config = classmethod(original_from_config)


model = load_my_model()
CLASS_NAMES = ["Sakit", "Sehat"]
UKURAN_INPUT = (150, 150)

# =====================================================================
# 2. SIDEBAR
# =====================================================================
with st.sidebar:
    st.markdown(
        """
        <div class="side-brand">
            <div class="side-logo">🐄</div>
            <div><b>CowScan</b><span>Deteksi Dermatophilosis</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown('<div class="side-title">Tentang aplikasi</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="side-text">Aplikasi ini mengklasifikasikan foto kulit sapi menjadi '
        "<b>Sakit</b> atau <b>Sehat</b> menggunakan Convolutional Neural Network (CNN).</p>",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-title">Alur kerja</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <ol class="side-list">
            <li>Unggah foto kulit sapi</li>
            <li>Gambar diubah ke 150×150 piksel</li>
            <li>Model CNN memprediksi kelas</li>
            <li>Hasil + tingkat keyakinan muncul</li>
        </ol>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-title">Info model</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="side-note">
            CNN 3 blok konvolusi · input 150×150 · 1.127 gambar.
            Akurasi validasi terbaik: 85,3%.
        </div>
        """,
        unsafe_allow_html=True,
    )

# =====================================================================
# 3. HALAMAN UTAMA
# =====================================================================
st.markdown(
    """
    <div class="hero">
        <div class="hero-copy">
            <span class="eyebrow">🐄 KLASIFIKASI CNN • DERMATOPHILOSIS</span>
            <h1>Deteksi gangguan kulit sapi<br><em>dari satu foto.</em></h1>
            <p>Unggah foto gejala kulit sapi, lalu biarkan model membaca polanya.
               Hasilnya langsung ditampilkan bersama tingkat keyakinan model.</p>
            <div class="hero-tags">
                <span>⚡ Instan</span><span>🧠 CNN 150×150</span><span>🐄 2 kelas: Sakit / Sehat</span>
            </div>
        </div>
        <div class="hero-art">
            <div class="cow-orb">🐄</div>
            <div class="float-chip one">✓ Sehat</div>
            <div class="float-chip two">⚠ Sakit</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="section-head">
        <div class="section-num">01</div>
        <div><h2>Cara pakai</h2><p>Tiga langkah singkat sebelum melihat hasil.</p></div>
    </div>
    <div class="step-grid">
        <div class="step-card"><div class="ico">📷</div><b>Ambil foto</b><span>Foto area kulit yang bermasalah dengan cahaya cukup.</span></div>
        <div class="step-card"><div class="ico">⬆️</div><b>Unggah gambar</b><span>Format JPG atau PNG, maksimal 200 MB.</span></div>
        <div class="step-card"><div class="ico">🔍</div><b>Jalankan deteksi</b><span>Klik tombol analisis dan tunggu beberapa detik.</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="section-head">
        <div class="section-num">02</div>
        <div><h2>Unggah foto sapi</h2><p>Gambar hanya diproses untuk keperluan prediksi.</p></div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="panel">', unsafe_allow_html=True)
st.markdown(
    """
    <div class="panel-head">
        <div class="section-num">📁</div>
        <div><h3>Pilih gambar</h3><p>Drag & drop atau klik tombol di bawah untuk memilih file.</p></div>
    </div>
    """,
    unsafe_allow_html=True,
)
file_diupload = st.file_uploader(
    "Unggah foto kulit sapi",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed",
)
st.markdown("</div>", unsafe_allow_html=True)

if "hasil" not in st.session_state:
    st.session_state.hasil = None
    st.session_state.upload_id = None

if file_diupload is None:
    st.markdown(
        """
        <div class="disclaimer">
            💡 <b>Tips:</b> gunakan foto yang fokus pada kulit, tidak blur, dan tidak terlalu gelap
            agar model bisa membaca gejala dengan lebih baik.
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    # Reset hasil lama kalau user mengganti file
    upload_id = getattr(file_diupload, "file_id", None) or file_diupload.name
    if st.session_state.upload_id != upload_id:
        st.session_state.upload_id = upload_id
        st.session_state.hasil = None

    gambar = Image.open(file_diupload).convert("RGB")  # aman untuk PNG transparan
    gambar_resize = ImageOps.fit(gambar, UKURAN_INPUT, Image.Resampling.LANCZOS)
    img_array = np.asarray(gambar_resize, dtype=np.float32) / 255.0
    img_reshape = np.expand_dims(img_array, axis=0)

    col_gambar, col_aksi = st.columns([1.15, 0.85], gap="large")

    with col_gambar:
        st.markdown('<div class="preview-wrap">', unsafe_allow_html=True)
        st.image(gambar, caption=html.escape(file_diupload.name), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_aksi:
        st.markdown(
            """
            <div class="ready-card">
                <b>✓ Gambar siap dianalisis</b>
                <p>Ukuran asli akan disesuaikan ke 150×150 piksel dan dinormalisasi
                   sebelum masuk ke model CNN.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🔍 Mulai deteksi", type="primary", use_container_width=True):
            with st.spinner("🔄 Sedang menganalisis gambar, mohon tunggu..."):
                prediksi = model.predict(img_reshape, verbose=0)
                probabilitas = [float(p) for p in np.asarray(prediksi)[0]]
                indeks_tertinggi = int(np.argmax(probabilitas))
                st.session_state.hasil = {
                    "label": CLASS_NAMES[indeks_tertinggi],
                    "keyakinan": probabilitas[indeks_tertinggi] * 100,
                    "probabilitas": probabilitas,
                }

        if st.session_state.hasil is not None:
            if st.button("↻ Analisis ulang", type="secondary", use_container_width=True):
                st.session_state.hasil = None
                st.rerun()

    hasil = st.session_state.hasil
    if hasil is not None:
        sakit = hasil["label"] == "Sakit"
        saran = (
            "Model melihat pola yang mirip dengan gejala Dermatophilosis. "
            "Sebaiknya lakukan pemeriksaan lanjutan ke dokter hewan."
            if sakit
            else "Model tidak menemukan pola gejala yang khas pada gambar ini. "
            "Tetap pantau kondisi kulit dan kebersihan kandang."
        )
        icon = "⚠️" if sakit else "✅"
        kelas_sakit = "sick" if sakit else ""

        st.markdown(
            f"""
            <div class="section-head">
                <div class="section-num">03</div>
                <div><h2>Hasil analisis</h2><p>Prediksi model beserta tingkat keyakinannya.</p></div>
            </div>
            <div class="result-card {kelas_sakit}">
                <div class="result-icon">{icon}</div>
                <div>
                    <div class="result-kicker">HASIL PREDIKSI</div>
                    <div class="result-title">Sapi terdeteksi <strong>{html.escape(hasil['label'])}</strong></div>
                    <p>{saran}</p>
                </div>
                <div class="gauge">
                    <div class="gauge-value">{hasil['keyakinan']:.1f}<span>%</span></div>
                    <div class="gauge-label">tingkat keyakinan model</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        baris = ""
        for nama, nilai in zip(CLASS_NAMES, hasil["probabilitas"]):
            kelas_bar = "sick" if nama == "Sakit" else ""
            baris += (
                f'<div class="prob-row">'
                f'<div class="prob-name">{html.escape(nama)}</div>'
                f'<div class="prob-track"><div class="prob-fill {kelas_bar}" '
                f'style="width:{max(0.0, min(100.0, nilai * 100)):.1f}%"></div></div>'
                f'<div class="prob-val">{nilai * 100:.1f}%</div>'
                f"</div>"
            )
        st.markdown(
            f'<div class="prob-card"><div class="prob-head">PROBABILITAS SETIAP KELAS</div>{baris}</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="disclaimer">
                ⚕️ <b>Catatan penting:</b> hasil ini adalah prediksi model berdasarkan satu gambar
                dan <b>bukan pengganti diagnosis dokter hewan</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown(
    '<div class="footer">CowScan · Project Klasifikasi Penyakit Hewan (Dermatophilosis) · Dibuat dengan Streamlit + TensorFlow</div>',
    unsafe_allow_html=True,
)
