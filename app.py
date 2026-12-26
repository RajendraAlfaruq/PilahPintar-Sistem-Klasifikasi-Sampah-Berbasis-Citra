import json
import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).parent / "src"))

from classifier_page import show_classifier  # noqa: E402
from config import MODEL_DIR  # noqa: E402
from dashboard import MODEL_LABELS, show_comparison  # noqa: E402
from ui import CSS  # noqa: E402

st.set_page_config(page_title="PilahPintar", page_icon="♻️", layout="wide")


def main():
    st.html(CSS)
    class_names = json.loads((MODEL_DIR / "class_names.json").read_text())

    brand, model_column, page_column = st.columns(
        [2, 1.3, 1.6], vertical_alignment="center")
    brand.html('<div class="brand">♻️ PilahPintar</div>'
               '<div class="muted">Sistem klasifikasi sampah berbasis citra</div>')
    model_name = model_column.segmented_control(
        "Model", list(MODEL_LABELS), format_func=MODEL_LABELS.get,
        default="mobilenetv2") or "mobilenetv2"
    page = page_column.segmented_control(
        "Halaman", ["Scan sampah", "Perbandingan model"], default="Scan sampah")
    st.divider()

    if page == "Perbandingan model":
        show_comparison(class_names)
    else:
        show_classifier(model_name, MODEL_LABELS[model_name], class_names)


main()
