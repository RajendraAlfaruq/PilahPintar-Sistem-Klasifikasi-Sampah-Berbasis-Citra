"""Halaman perbandingan model. Semua angka dibaca dari hasil training."""
import altair as alt
import pandas as pd
import streamlit as st

from config import HEAD_EPOCHS, REPORT_DIR
from ui import card

MODEL_LABELS = {"mobilenetv2": "MobileNetV2", "cnn": "CNN"}
COLORS = alt.Scale(domain=["MobileNetV2", "CNN", "Latih", "Validasi"],
                   range=["#34D399", "#38BDF8", "#34D399", "#FBBF24"])


def read_f1(name, class_names):
    report = (REPORT_DIR / f"{name}_classification_report.txt").read_text()
    rows = [line.split() for line in report.splitlines()]
    return [
        {"Kelas": row[0], "F1": float(row[3]), "Model": MODEL_LABELS[name]}
        for row in rows if row and row[0] in class_names
    ]


def history_chart(history, metric, title, fine_tune_start):
    table = pd.DataFrame({
        "Epoch": range(1, len(history) + 1),
        "Latih": history[metric],
        "Validasi": history[f"val_{metric}"],
    }).melt("Epoch", var_name="Data", value_name=title)
    chart = alt.Chart(table).mark_line(point=True).encode(
        x="Epoch:Q",
        y=alt.Y(f"{title}:Q", scale=alt.Scale(zero=False)),
        color=alt.Color("Data:N", scale=COLORS, legend=alt.Legend(orient="bottom")),
    )
    if fine_tune_start:
        rule = alt.Chart(pd.DataFrame({"Epoch": [fine_tune_start]})).mark_rule(
            strokeDash=[4, 4], color="#93A4BF").encode(x="Epoch:Q")
        chart = chart + rule
    return chart.properties(height=260)


def show_comparison(class_names):
    path = REPORT_DIR / "perbandingan.csv"
    if not path.exists():
        st.info("Hasil evaluasi belum ada. Jalankan src/evaluate.py dulu.")
        return
    comparison = pd.read_csv(path).set_index("model")

    for column, name in zip(st.columns(2), MODEL_LABELS):
        row = comparison.loc[name]
        with column, card(name):
            st.subheader(MODEL_LABELS[name])
            left, right = st.columns(2)
            left.metric("Akurasi uji", f"{row['test_accuracy']:.1%}")
            right.metric("Macro F1 uji", f"{row['test_macro_f1']:.3f}")

    best, base = comparison.loc["mobilenetv2"], comparison.loc["cnn"]
    st.success(
        f"MobileNetV2 unggul {(best.test_accuracy - base.test_accuracy) * 100:.1f} poin "
        f"akurasi uji dan {best.test_macro_f1 - base.test_macro_f1:.3f} macro F1.")

    with card("table"):
        st.subheader("Ringkasan metrik")
        st.dataframe(comparison.rename(index=MODEL_LABELS).T)

    with card("f1"):
        st.subheader("F1-score per kelas")
        scores = pd.DataFrame(
            read_f1("mobilenetv2", class_names) + read_f1("cnn", class_names))
        st.altair_chart(
            alt.Chart(scores).mark_bar().encode(
                y=alt.Y("Kelas:N", title=None),
                yOffset="Model:N",
                x=alt.X("F1:Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("Model:N", scale=COLORS,
                                legend=alt.Legend(orient="top")),
                tooltip=["Kelas", "Model", "F1"],
            ).properties(height=520),
            width="stretch",
        )

    with card("detail"):
        st.subheader("Detail training")
        name = st.selectbox("Model", list(MODEL_LABELS), format_func=MODEL_LABELS.get)
        history = pd.read_csv(REPORT_DIR / f"{name}_history.csv")
        start = None
        if name == "mobilenetv2" and len(history) > HEAD_EPOCHS:
            start = HEAD_EPOCHS + 1
        for column, metric, title in zip(
                st.columns(2), ("accuracy", "loss"), ("Akurasi", "Loss")):
            column.altair_chart(
                history_chart(history, metric, title, start), width="stretch")
        st.image(str(REPORT_DIR / f"{name}_confusion_matrix.png"),
                 caption="Confusion matrix data uji", width="stretch")
