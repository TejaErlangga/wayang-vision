import html
import json
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO


# KONFIGURASI
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best.pt"
DATABASE_PATH = BASE_DIR / "data" / "characters.json"
CSS_PATH = BASE_DIR / "style.css"
CONFIDENCE_THRESHOLD = 0.25

st.set_page_config(
    page_title="WAYANG PARWA VISION",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# HELPER

def load_css():
    if not CSS_PATH.is_file():
        st.warning("File style.css tidak ditemukan.")
        return
    st.markdown(
        f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


@st.cache_data
def load_characters():
    with DATABASE_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def render_section(title, description=None):
    section_html = (
        f'<div class="section-title">{html.escape(title)}</div>'
        if description is None
        else (
            f'<div class="section-title">{html.escape(title)}</div>'
            f'<div class="section-caption">{html.escape(description)}</div>'
        )
    )
    st.markdown(section_html, unsafe_allow_html=True)


def render_sources(source_data):
    """Render sumber sebagai judul yang dapat diklik, bukan URL panjang."""
    if not source_data:
        return

    entries = source_data if isinstance(source_data, list) else str(source_data).split(";")
    source_items = []

    for entry in entries:
        entry = str(entry).strip()
        if not entry:
            continue

        title, separator, url = entry.rpartition(": ")
        url = url.strip()

        if separator and url.startswith(("https://", "http://")):
            source_items.append(
                '<li><a href="{}" target="_blank" rel="noopener noreferrer">{}</a></li>'.format(
                    html.escape(url, quote=True),
                    html.escape(title.strip()),
                )
            )
        else:
            source_items.append(f"<li>{html.escape(entry)}</li>")

    if source_items:
        st.markdown(
            '<div class="source-section">'
            '<div class="source-heading">Sumber Referensi</div>'
            f'<ul class="source-list">{"".join(source_items)}</ul>'
            '</div>',
            unsafe_allow_html=True,
        )


load_css()

if not MODEL_PATH.is_file():
    st.error("Model best.pt tidak ditemukan di folder models.")
    st.stop()

if not DATABASE_PATH.is_file():
    st.error("Database characters.json tidak ditemukan di folder data.")
    st.stop()

characters = load_characters()


# SIDEBAR
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-kicker">DIGITAL HERITAGE</div>
            <div class="sidebar-title">WAYANG PARWA VISION</div>
            <div class="sidebar-subtitle">Balinese Wayang Parwa Recognition System</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown("### Unggah Gambar")
    uploaded_file = st.file_uploader(
        "Pilih gambar wayang",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )
    st.markdown(
        """
        <div class="sidebar-footer">
            <div class="sidebar-footer-title">WAYANG VISION</div>
            <div class="sidebar-footer-desc">
                Pengenalan karakter wayang parwa (mahabarata) berbasis YOLO26n
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# HERO DAN AREA UTAMA
st.markdown(
    '<div class="hero">'
    '<div class="hero-kicker">Warisan Budaya · Teknologi Digital</div>'
    '<h1 class="hero-title">Mengenal Tokoh Wayang Parwa Bali</h1>'
    '<div class="hero-desc">'
    'Eksplorasi karakter wayang parwa (mahabarata) melalui teknologi deteksi citra. '
    'Unggah gambar untuk mengenali tokoh dan mempelajari informasi '
    'mengenai karakter yang ditemukan.'
    '</div></div>',
    unsafe_allow_html=True,
)
render_section(
    "Analisis Gambar",
    "Unggah gambar melalui panel di sebelah kiri untuk memulai analisis.",
)


# UPLOAD DAN ANALISIS
if uploaded_file is None:
    st.markdown(
        '<div class="empty-state">'
        '<div class="empty-icon">◈</div>'
        '<div class="empty-title">Belum ada gambar dipilih</div>'
        '<div class="empty-description">'
        'Silakan unggah gambar wayang melalui panel di sebelah kiri.'
        '</div></div>',
        unsafe_allow_html=True,
    )
    st.session_state.pop("analysis", None)
else:
    image_bytes = uploaded_file.getvalue()
    image = Image.open(BytesIO(image_bytes)).convert("RGB")

    previous_analysis = st.session_state.get("analysis")
    if previous_analysis and previous_analysis.get("image_bytes") != image_bytes:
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

        if st.button("Mulai Analisis", type="primary", use_container_width=True):
            try:
                with st.spinner("Menganalisis gambar..."):
                    result = load_model().predict(
                        source=image,
                        conf=CONFIDENCE_THRESHOLD,
                        imgsz=640,
                        verbose=False,
                    )[0]

                    detections = []
                    if result.boxes is not None:
                        for box in result.boxes:
                            class_id = int(box.cls[0])
                            detections.append(
                                {
                                    "Karakter": result.names[class_id],
                                    "Confidence": float(box.conf[0]),
                                }
                            )

                    st.session_state["analysis"] = {
                        "image_bytes": image_bytes,
                        "annotated": result.plot(),
                        "detections": detections,
                    }
            except Exception as error:
                st.error(f"Terjadi kesalahan: {error}")

    # HASIL DETEKSI
    analysis = st.session_state.get("analysis")
    if analysis and analysis.get("image_bytes") == image_bytes:
        st.divider()
        render_section(
            "Hasil Deteksi",
            "Ringkasan karakter yang berhasil dikenali oleh model.",
        )
        detections = analysis["detections"]

        if not detections:
            st.warning(
                "Tidak ada karakter yang berhasil dideteksi. "
                "Coba gunakan gambar lain."
            )
        else:
            total = len(detections)
            average = sum(item["Confidence"] for item in detections) / total
            unique_count = len({item["Karakter"] for item in detections})

            metrics = (
                ("Objek Terdeteksi", str(total)),
                ("Rata-rata Confidence", f"{average:.2%}"),
                ("Jenis Karakter", str(unique_count)),
            )
            metric_html = '<div class="metric-grid">' + "".join(
                '<div class="metric-card">'
                f'<div class="metric-label">{html.escape(label)}</div>'
                f'<div class="metric-value">{html.escape(value)}</div>'
                '</div>'
                for label, value in metrics
            ) + '</div>'
            st.markdown(metric_html, unsafe_allow_html=True)

            st.markdown("#### Visualisasi Deteksi")
            st.image(analysis["annotated"], channels="BGR", width="stretch")

            st.markdown("#### Daftar Karakter")
            dataframe = pd.DataFrame(
                [
                    {
                        "Karakter": item["Karakter"],
                        "Confidence": f'{item["Confidence"]:.2%}',
                    }
                    for item in detections
                ]
            )
            st.dataframe(
                dataframe,
                use_container_width=True,
                hide_index=True,
            )

            st.divider()
            render_section(
                "Ensiklopedia Karakter",
                "Pelajari tokoh-tokoh yang ditemukan dalam gambar.",
            )

            detected_characters = dict.fromkeys(
                item["Karakter"] for item in detections
            )
            for character_name in detected_characters:
                info = characters.get(character_name)

                with st.expander(character_name, expanded=False):
                    if not info:
                        st.warning(
                            f"Informasi {character_name} belum tersedia."
                        )
                        continue

                    st.markdown(f"### {info.get('nama', character_name)}")
                    col_group, col_origin = st.columns(2)

                    with col_group:
                        st.markdown(
                            '<div class="profile-label">Kelompok</div>',
                            unsafe_allow_html=True,
                        )
                        st.write(info.get("kelompok", "Belum tersedia"))

                    with col_origin:
                        st.markdown(
                            '<div class="profile-label">Asal Kisah</div>',
                            unsafe_allow_html=True,
                        )
                        st.write(info.get("asal_kisah", "Belum tersedia"))

                    st.divider()
                    st.markdown("**Deskripsi**")
                    st.write(info.get("deskripsi", "Deskripsi belum tersedia."))

                    st.markdown("**Karakteristik**")
                    traits = info.get("karakteristik", [])
                    if isinstance(traits, list) and traits:
                        for trait in traits:
                            st.markdown(f"- {trait}")
                    elif traits:
                        st.write(traits)
                    else:
                        st.write("Belum ada informasi karakteristik.")

                    st.markdown("**Peran dalam Kisah**")
                    st.write(info.get("peran", "Informasi peran belum tersedia."))
                    render_sources(info.get("sumber"))


# FOOTER
st.markdown(
    '<div class="footer">WAYANG PARWA VISION <span>·</span> '
    'Preserving Culture Through Technology</div>',
    unsafe_allow_html=True,
)