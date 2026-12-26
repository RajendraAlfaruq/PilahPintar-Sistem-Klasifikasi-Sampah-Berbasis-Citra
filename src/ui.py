import streamlit as st

CSS = """
<style>
.block-container {max-width: 1150px; padding: 3.5rem 1.5rem 3rem;}
[class*="st-key-card"] {background: #141D31; border-radius: 16px;}
.brand {font-size: 1.6rem; font-weight: 800;}
.muted {color: #93A4BF; font-size: .9rem;}
.result {border-left: 6px solid var(--tone); background: #0F1729;
         border-radius: 12px; padding: 1rem 1.2rem; margin-bottom: .8rem;}
.result h2 {margin: 0; padding: 0; font-size: 1.9rem;}
.tag {color: var(--tone); font-weight: 700;}
@media (max-width: 640px) {
  .block-container {padding: 3.2rem .8rem 2rem;}
  .result h2 {font-size: 1.5rem;}
}
</style>
"""

CATEGORY_COLORS = {
    "B3 (berbahaya)": "#F87171",
    "Organik": "#A3E635",
    "Anorganik, daur ulang": "#38BDF8",
    "Guna ulang": "#C4B5FD",
    "Residu": "#CBD5E1",
}


def card(key):
    return st.container(border=True, key=f"card_{key}")


def result_header(name, category):
    tone = CATEGORY_COLORS.get(category, "#34D399")
    st.html(
        f'<div class="result" style="--tone:{tone}">'
        f'<span class="tag">{category}</span><h2>{name}</h2></div>'
    )
