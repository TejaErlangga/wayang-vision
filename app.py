
import streamlit as st
import pandas as pd
import json

from ultralytics import YOLO
from pathlib import Path
from PIL import Image
from io import BytesIO

# ==========================================
# KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best.pt"
DATABASE_PATH = BASE_DIR / "data" / "characters.json"

CONFIDENCE_THRESHOLD = 0.25

st.set_page_config(
    page_title="WAYANG VISION",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

.stApp {
    background: #F5F1E9;
    color: #292820;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stSidebar"] {
    background: #292820;
    border-right: 1px solid #494638;
}

[data-testid="stSidebar"] * {
    color: #F5F1E9;
}

[data-testid="stSidebar"] .stFileUploader {
    background: #37352C;
    border: 1px dashed #A99B7C;
    border-radius: 12px;
    padding: 12px;
}

.main .block-container {
    max-width: 1250px;
    padding-top: 2.5rem;
    padding-bottom: 4rem;
}

.hero {
    background: #292820;
    padding: 36px 40px;
    border-radius: 18px;
    margin-bottom: 30px;
    border-left: 5px solid #B66A4B;
}

.hero-kicker {
    color: #D5AD8C;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-bottom: 12px;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    color: #F5F1E9;
    font-size: 42px;
    font-weight: 600;
    margin: 0;
}

.hero-desc {
    color: #D0C9B9;
    font-size: 14px;
    margin-top: 12px;
    line-height: 1.7;
    max-width: 650px;
}

.section-title {
    font-family: 'Playfair Display', serif;
    font-size: 25px;
    font-weight: 600;
    color: #292820;
    margin-top: 18px;
    margin-bottom: 5px;
}

.section-caption {
    color: #777363;
    font-size: 13px;
    margin-bottom: 18px;
}

div[data-testid="stMetric"] {
    background: #FFFDF8;
    border: 1px solid #E5DECF;
    border-radius: 13px;
    padding: 18px 20px;
}

div[data-testid="stMetricLabel"] {
    color: #777363;
    font-size: 12px;
}

div[data-testid="stMetricValue"] {
    color: #292820;
    font-weight: 700;
}

.stButton > button {
    background: #A85F43;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 22px;
    font-weight: 600;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #874B35;
    color: white;
    border: none;
}

div[data-testid="stExpander"] {
    background: #FFFDF8;
    border: 1px solid #E5DECF;
    border-radius: 12px;
    margin-bottom: 10px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #E5DECF;
    border-radius: 10px;
    overflow: hidden;
}

hr {
    border-color: #DED7C8;
}

.profile-label {
    color: #A85F43;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

.empty-state {
    background: #FFFDF8;
    border: 1px dashed #CFC5B2;
    border-radius: 16px;
    padding: 45px 25px;
    text-align: center;
    color: #777363;
}

.footer {
    text-align: center;
    color: #938B7B;
    font-size: 11px;
    padding-top: 25px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL & DATABASE
# ==========================================

@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


@st.cache_data
def load_characters():
    with open(DATABASE_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    st.markdown("""
    <div style="padding: 12px 0 25px 0;">
        <div style="font-size: 11px; letter-spacing: 3px; color: #D5AD8C;">
            DIGITAL HERITAGE
        </div>
        <div style="font-family: 'Playfair Display', serif;
                    font-size: 27px; font-weight: 700; color: #F5F1E9;">
            WAYANG VISION
        </div>
        <div style="font-size: 12px; color: #BDB5A5;">
            Balinese Wayang Recognition System
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### Unggah Gambar")

    uploaded_file = st.file_uploader(
        "Pilih gambar wayang",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("WAYANG VISION")
    st.caption("Pengenalan karakter wayang berbasis YOLO26n")


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <div class="hero-kicker">Warisan Budaya · Teknologi Digital</div>
    <h1 class="hero-title">Mengenal Tokoh Wayang Bali</h1>
    <div class="hero-desc">
        Eksplorasi karakter wayang melalui teknologi deteksi citra.
        Unggah gambar untuk mengenali tokoh dan mempelajari informasi
        mengenai karakter yang ditemukan.
    </div>
</div>
""", unsafe_allow_html=True)


# ==========================================
# VALIDASI FILE
# ==========================================

if not MODEL_PATH.exists():
    st.error("Model best.pt tidak ditemukan di folder models.")
    st.stop()

if not DATABASE_PATH.exists():
    st.error("Database characters.json tidak ditemukan di folder data.")
    st.stop()

characters = load_characters()


# ==========================================
# AREA UTAMA
# ==========================================

st.markdown(
    '<div class="section-title">Analisis Gambar</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-caption">Unggah gambar melalui panel di sebelah kiri untuk memulai analisis.</div>',
    unsafe_allow_html=True
)

if uploaded_file is None:

    st.markdown("""
    <div class="empty-state">
        <div style="font-size: 42px; margin-bottom: 12px;">◈</div>
        <div style="font-size: 18px; font-weight: 600; color: #494638;">
            Belum ada gambar dipilih
        </div>
        <div style="font-size: 13px; margin-top: 8px;">
            Silakan unggah gambar wayang melalui panel di sebelah kiri.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.session_state.pop("analysis", None)

else:

    image_bytes = uploaded_file.getvalue()
    image = Image.open(BytesIO(image_bytes)).convert("RGB")

    previous = st.session_state.get("analysis")

    if previous and previous["image_bytes"] != image_bytes:
        st.session_state.pop("analysis", None)

    col_image, col_action = st.columns([1.5, 1])

    with col_image:
        st.markdown("**Gambar yang diunggah**")
        st.image(image, width="stretch")

    with col_action:
        st.markdown("**Detail berkas**")
        st.write(f"Nama: `{uploaded_file.name}`")
        st.write(f"Format: `{uploaded_file.type}`")
        st.write(f"Ukuran: `{len(image_bytes) / 1024:.1f} KB`")

        st.markdown("<br>", unsafe_allow_html=True)

        if st.button(
            "Mulai Analisis",
            type="primary",
            use_container_width=True
        ):
            try:
                with st.spinner("Menganalisis gambar..."):

                    model = load_model()

                    results = model.predict(
                        source=image,
                        conf=CONFIDENCE_THRESHOLD,
                        imgsz=640,
                        verbose=False
                    )

                    result = results[0]

                    detections = []

                    if result.boxes is not None:
                        for box in result.boxes:

                            class_id = int(box.cls[0])
                            confidence = float(box.conf[0])

                            detections.append({
                                "Karakter": result.names[class_id],
                                "Confidence": confidence
                            })

                    st.session_state["analysis"] = {
                        "image_bytes": image_bytes,
                        "annotated": result.plot(),
                        "detections": detections
                    }

            except Exception as error:
                st.error(f"Terjadi kesalahan: {error}")

    # ======================================
    # HASIL DETEKSI
    # ======================================

    analysis = st.session_state.get("analysis")

    if analysis and analysis["image_bytes"] == image_bytes:

        st.divider()

        st.markdown(
            '<div class="section-title">Hasil Deteksi</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-caption">Ringkasan karakter yang berhasil dikenali oleh model.</div>',
            unsafe_allow_html=True
        )

        detections = analysis["detections"]

        if detections:

            total = len(detections)

            average = sum(
                item["Confidence"] for item in detections
            ) / total

            unique_count = len(set(
                item["Karakter"] for item in detections
            ))

            metric1, metric2, metric3 = st.columns(3)

            with metric1:
                st.metric("Objek Terdeteksi", total)

            with metric2:
                st.metric("Rata-rata Confidence", f"{average:.2%}")

            with metric3:
                st.metric("Jenis Karakter", unique_count)

            st.markdown("#### Visualisasi Deteksi")

            st.image(
                analysis["annotated"],
                channels="BGR",
                width="stretch"
            )

            st.markdown("#### Daftar Karakter")

            df = pd.DataFrame([
                {
                    "Karakter": item["Karakter"],
                    "Confidence": f'{item["Confidence"]:.2%}'
                }
                for item in detections
            ])

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

            # ==================================
            # INFORMASI KARAKTER
            # ==================================

            st.divider()

            st.markdown(
                '<div class="section-title">Ensiklopedia Karakter</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="section-caption">Pelajari tokoh-tokoh yang ditemukan dalam gambar.</div>',
                unsafe_allow_html=True
            )

            detected_characters = list(dict.fromkeys(
                item["Karakter"] for item in detections
            ))

            for character_name in detected_characters:

                info = characters.get(character_name)

                with st.expander(character_name, expanded=False):

                    if not info:
                        st.warning(
                            f"Informasi {character_name} belum tersedia."
                        )
                        continue

                    st.markdown(
                        f"### {info.get('nama', character_name)}"
                    )

                    col_group, col_origin = st.columns(2)

                    with col_group:
                        st.markdown(
                            '<div class="profile-label">Kelompok</div>',
                            unsafe_allow_html=True
                        )
                        st.write(
                            info.get("kelompok", "Belum tersedia")
                        )

                    with col_origin:
                        st.markdown(
                            '<div class="profile-label">Asal Kisah</div>',
                            unsafe_allow_html=True
                        )
                        st.write(
                            info.get("asal_kisah", "Belum tersedia")
                        )

                    st.divider()

                    st.markdown("**Deskripsi**")
                    st.write(
                        info.get(
                            "deskripsi",
                            "Deskripsi belum tersedia."
                        )
                    )

                    st.markdown("**Karakteristik**")

                    traits = info.get("karakteristik", [])

                    if traits:
                        for trait in traits:
                            st.markdown(f"- {trait}")
                    else:
                        st.write(
                            "Belum ada informasi karakteristik."
                        )

                    st.markdown("**Peran dalam Kisah**")
                    st.write(
                        info.get(
                            "peran",
                            "Informasi peran belum tersedia."
                        )
                    )

                    source = info.get("sumber", "")

                    if source:
                        st.caption(f"Sumber: {source}")

        else:
            st.warning(
                "Tidak ada karakter yang berhasil dideteksi. "
                "Coba gunakan gambar lain."
            )


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    WAYANG VISION · Sistem Pengenalan Karakter Wayang Bali<br>
    Menggabungkan teknologi visi komputer dengan pelestarian budaya.
</div>
""", unsafe_allow_html=True)
