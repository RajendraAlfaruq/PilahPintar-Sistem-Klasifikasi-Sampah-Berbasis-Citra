"""Panel hasil klasifikasi."""
import streamlit as st

from ui import CATEGORY_COLORS
from waste_info import WASTE_INFO

STYLE = """
<style>
.hasil {display: flex; flex-direction: column; gap: 14px;}
.baris {display: flex; justify-content: space-between; align-items: center;
        flex-wrap: wrap; gap: 8px;}
.kotak {background: #0F1729; border: 1px solid #26334D; border-radius: 14px;
        padding: 16px 18px;}
.kecil {color: #93A4BF; font-size: .82rem;}
.pil {border: 1px solid var(--warna); color: var(--warna); border-radius: 999px;
      padding: 3px 14px; font-weight: 700;}
.chip {border: 1px solid #26334D; border-radius: 8px; padding: 4px 12px;
       font-weight: 700; margin-left: 8px;}
.jalur {background: #1E2940; border-radius: 99px; height: 14px; margin: 12px 0 8px;}
.isi {background: var(--warna); border-radius: 99px; height: 100%;}
.peringatan {background: #2C2A2B; border: 1px solid #FBBF24; border-radius: 14px;
             padding: 16px 18px; color: #FDE68A;}
.hasil ul {margin: 8px 0 0; padding-left: 20px;}
</style>
"""

TIPS = [
    "Pastikan cahaya cukup terang dan merata.",
    "Gunakan latar polos agar benda mudah dibedakan.",
    "Foto satu benda saja.",
    "Tahan kamera agar foto tidak buram.",
]


def show_panel(probabilities, class_names, threshold, duration):
    ranking = probabilities.argsort()[::-1]
    confidence = float(probabilities[ranking[0]])
    margin = confidence - float(probabilities[ranking[1]])
    sure = confidence >= threshold

    name, category, advice = WASTE_INFO[class_names[ranking[0]]]
    second_name = WASTE_INFO[class_names[ranking[1]]][0]
    category_color = CATEGORY_COLORS.get(category, "#34D399")
    status_color = "#34D399" if sure else "#FBBF24"
    status = "Yakin" if sure else "Ragu-ragu"

    warning = ""
    if not sure:
        tips = "".join(f"<li>{tip}</li>" for tip in TIPS)
        warning = (
            '<div class="peringatan"><b>⚠️ Keyakinan rendah, foto ulang</b><br>'
            f'Model belum cukup yakin dengan tebakan ini.<ul>{tips}</ul></div>'
        )
    title = "Panduan pemilahan" if sure else "Panduan jika tebakan ini benar"
    steps = "".join(
        f"<li>{step.strip().rstrip('.')}.</li>"
        for step in advice.split(". ") if step.strip()
    )

    st.html(f"""{STYLE}
<div class="hasil">
  <div class="baris">
    <div><div class="kecil">Kategori terdeteksi</div>
      <span class="pil" style="--warna:{category_color}">{category}</span>
      <span class="chip">{name}</span></div>
    <div><div class="kecil">Waktu prediksi</div><b>{duration:.0f} ms</b></div>
  </div>
  <div class="kotak" style="--warna:{status_color}">
    <div class="baris"><b>Tingkat keyakinan</b>
      <span><span class="pil">{status}</span> <b>{confidence:.1%}</b></span></div>
    <div class="jalur"><div class="isi" style="width:{confidence:.1%}"></div></div>
    <div class="kecil">Batas {threshold:.0%}. Selisih {margin:.1%} di atas
      kemungkinan kedua ({second_name}).</div>
  </div>
  {warning}
  <div class="kotak"><b>✅ {title}</b><ul>{steps}</ul></div>
</div>""")

    with st.expander("Kemungkinan lain (4 teratas)"):
        for index in ranking[:4]:
            value = float(probabilities[index])
            st.progress(value, text=f"{WASTE_INFO[class_names[index]][0]}: {value:.1%}")
