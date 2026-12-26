import io
import json
import time

import keras
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

from config import IMAGE_SIZE, MODEL_DIR
from preprocessing import load_image
from result_view import show_panel
from ui import card

EXIF_ORIENTATION = 0x0112
DEFAULT_THRESHOLD = 0.9


@st.cache_resource(show_spinner="Memuat model...")
def load_model(name):
    model = keras.models.load_model(MODEL_DIR / f"{name}.keras")
    model(np.zeros((1, *IMAGE_SIZE, 3)), training=False)  # pemanasan
    return model


def load_threshold(name):
    path = MODEL_DIR / "threshold.json"
    if not path.exists():
        return DEFAULT_THRESHOLD
    return json.loads(path.read_text()).get(name, DEFAULT_THRESHOLD)


def fix_orientation(image_bytes):
    """Foto HP sering disimpan miring dengan petunjuk rotasi di metadata EXIF."""
    with Image.open(io.BytesIO(image_bytes)) as image:
        if image.getexif().get(EXIF_ORIENTATION, 1) == 1:
            return image_bytes
        buffer = io.BytesIO()
        ImageOps.exif_transpose(image).convert("RGB").save(buffer, format="PNG")
        return buffer.getvalue()


def show_result(model_name, image_bytes, class_names):
    model = load_model(model_name)
    image = tf.expand_dims(load_image(image_bytes), 0)
    start = time.perf_counter()
    probabilities = model(image, training=False).numpy()[0]
    duration = (time.perf_counter() - start) * 1000

    show_panel(probabilities, class_names, load_threshold(model_name), duration)


def show_classifier(model_name, model_label, class_names):
    input_column, result_column = st.columns(2, gap="medium")

    with input_column, card("input"):
        st.subheader("Foto sampah")
        source = st.segmented_control(
            "Sumber gambar", ["Unggah foto", "Kamera"],
            default="Unggah foto", label_visibility="collapsed",
        )
        if source == "Kamera":
            photo = st.camera_input("Ambil foto", label_visibility="collapsed")
        else:
            photo = st.file_uploader(
                "Pilih foto", type=["jpg", "jpeg", "png"], label_visibility="collapsed"
            )
        image_bytes = None
        if photo:
            try:
                image_bytes = fix_orientation(photo.getvalue())
            except OSError:
                st.error("File tidak bisa dibaca. Gunakan foto JPG atau PNG.")
        if image_bytes and source != "Kamera":
            st.image(image_bytes, width="stretch")
        if st.button("🔍 Mulai Scan", type="primary", width="stretch",
                     disabled=image_bytes is None):
            st.session_state.scanned = image_bytes

    with result_column, card("result"):
        st.subheader("Hasil klasifikasi")
        st.caption(f"Model: {model_label}")
        if image_bytes is None or st.session_state.get("scanned") != image_bytes:
            st.write("Unggah atau ambil foto satu benda, lalu tekan **Mulai Scan**.")
            return
        try:
            show_result(model_name, image_bytes, class_names)
        except tf.errors.InvalidArgumentError:
            st.error("Format foto tidak didukung. Gunakan JPG atau PNG.")
