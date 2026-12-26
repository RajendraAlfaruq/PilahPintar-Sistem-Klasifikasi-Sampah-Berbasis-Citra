# ♻️ PilahPintar

### Klasifikasi 12 Jenis Sampah Berbasis Citra dengan Deep Learning

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pilahpintar-sistem-klasifikasi-sampah-berbasis-citra.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-API-red?logo=keras&logoColor=white)](https://keras.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Garbage%20Classification-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)

![Akurasi uji](https://img.shields.io/badge/Test%20Accuracy-94.8%25-brightgreen)
![Model](https://img.shields.io/badge/Models-2-blue)
![Kelas](https://img.shields.io/badge/Classes-12-purple)
![Dataset](https://img.shields.io/badge/Dataset-15%2C515%20Images-8B5CF6)

### Foto sampahnya, kenali jenisnya, buang dengan benar.

Foto · Kenali · Pilah

---

## 📋 Daftar Isi

- [Ringkasan](#-ringkasan)
- [Dataset](#-dataset)
- [Preprocessing Data](#-preprocessing-data)
- [Arsitektur Model](#-arsitektur-model)
- [Perbandingan Performa](#-perbandingan-performa)
- [Performa per Kelas](#-performa-per-kelas)
- [Analisis Kesalahan](#-analisis-kesalahan)
- [Perbandingan Menyeluruh](#-perbandingan-menyeluruh)
- [Fitur Utama](#-fitur-utama)
- [Instalasi](#-instalasi)
- [Cara Penggunaan](#-cara-penggunaan)
- [Demo Langsung](#-demo-langsung)
- [Struktur Proyek](#-struktur-proyek)
- [Teknologi](#-teknologi)
- [Referensi](#-referensi)
- [Kontributor](#-kontributor)
- [Lisensi](#-lisensi)
- [Ucapan Terima Kasih](#-ucapan-terima-kasih)
- [Kontak](#-kontak)
- [Statistik Singkat](#-statistik-singkat)

---

## 🎯 Ringkasan

Banyak orang belum yakin cara memilah sampah. PilahPintar mengenali jenis sampah dari foto dan memberi saran penanganannya. Proyek ini membandingkan CNN yang dilatih dari nol dengan MobileNetV2 (*transfer learning*).


### 🎓 Konteks Akademik
- **Nama:** Muhammad Rajendra Alfaruq
- **NIM:** 202510370110314
- **Mata kuliah:** Pembelajaran Mesin (Ujian Akhir)
- **Kampus:** Universitas Muhammadiyah Malang
- **Jenis data:** Gambar

### 🌟 Sorotan Proyek
- Dua model: CNN dari nol dan MobileNetV2.
- 12 kelas sampah, dengan penyeimbangan hanya pada data latih.
- Akurasi uji terbaik **94,8%** (MobileNetV2).
- Web Streamlit dengan kamera, saran pembuangan, dan perbandingan model.

---

## 📊 Dataset

Sumber: [Garbage Classification (Kaggle)](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)

**Kelas:** battery, biological, brown-glass, cardboard, clothes, green-glass, metal, paper, plastic, shoes, trash, white-glass.

| Tahap | Jumlah gambar |
|---|---|
| Dataset asli | 15.515 |
| Setelah membuang 6 konflik label dan 16 duplikat | 15.493 |
| Data latih (70%) setelah diseimbangkan, 700 per kelas | 8.400 |
| Validasi (15%) | 2.324 |
| Uji (15%) | 2.324 |

![Distribusi dataset](outputs/distribusi_dataset.png)
![Penyeimbangan data latih](outputs/distribusi_penyeimbangan.png)

---

## 🔧 Preprocessing Data

```
Dataset → Cek gambar rusak dan duplikat → Split stratified 70/15/15
        → Seimbangkan data latih saja → Resize 224×224
        → Training (augmentasi di dalam model) → Evaluasi → Web
```

Data dibagi **sebelum** penyeimbangan agar tidak terjadi *data leakage*. Seed yang dipakai 42.

| Model | Penskalaan piksel | Augmentasi saat training |
|---|---|---|
| CNN | [0, 1] | Flip, rotasi, zoom, kontras |
| MobileNetV2 | [-1, 1] | Flip, rotasi, zoom, kontras |

---

## 🧠 Arsitektur Model

**CNN (baseline)**
```
Augmentasi → Rescaling 1/255
→ 4 blok [2× (Conv2D, BatchNorm, ReLU) → MaxPool], filter 32-64-128-256
→ GlobalAveragePooling → Dropout 0.3 → Softmax 12
```

**MobileNetV2**
```
Augmentasi → Rescaling [-1, 1] → MobileNetV2 (ImageNet)
→ GlobalAveragePooling → Dropout 0.3 → Softmax 12
```

MobileNetV2 dilatih dua tahap: *head* (learning rate 0,001), lalu *fine-tuning* 30 layer teratas (0,00001). Keduanya memakai *early stopping* dan menyimpan model terbaik. MobileNetV2 dilatih di laptop (CPU), CNN versi akhir di Google Colab (GPU) dengan pembagian data yang sama.

| Konfigurasi | CNN | MobileNetV2 |
|---|---|---|
| Optimizer | Adam 0,001 | Adam 0,001 lalu 0,00001 |
| Epoch maksimum | 40 | 10 + 15 |
| Batch | 32 | 32 |
| Loss | Sparse categorical crossentropy | Sama |

---

## 📈 Perbandingan Performa

| Model | Macro F1 validasi | Akurasi uji | Macro F1 uji | Parameter | Ukuran | Salah (dari 2.324) |
|---|---|---|---|---|---|---|
| CNN | 0,767 | 79,7% | 0,763 | 1,18 juta | 14,3 MB | 472 |
| **MobileNetV2** | **0,924** | **94,8%** | **0,925** | 2,27 juta | 22,1 MB | **121** |

### Eksperimen CNN
peningkatan CNN

| Percobaan | Perubahan | Akurasi uji | Macro F1 uji |
|---|---|---|---|
| Awal | Satu konvolusi per blok | 69,7% | 0,646 |
| 1 | Penurunan learning rate diperlambat, *patience* ditambah | 78,0% | 0,740 |
| 2 | Ditambah dua konvolusi per blok | 79,7% | 0,763 |

### Kurva Akurasi dan Loss
<details open>
<summary>MobileNetV2</summary>

![MobileNetV2](outputs/reports/mobilenetv2_history.png)
</details>

<details open>
<summary>CNN</summary>

![CNN](outputs/reports/cnn_history.png)
</details>

---

## 🎯 Performa per Kelas

Hasil MobileNetV2 pada data uji:

| Kelas | Precision | Recall | F1 | Jumlah |
|---|---|---|---|---|
| battery | 0,977 | 0,901 | 0,938 | 142 |
| biological | 0,974 | 0,993 | 0,983 | 148 |
| brown-glass | 0,951 | 0,857 | 0,902 | 91 |
| cardboard | 0,925 | 0,925 | 0,925 | 133 |
| clothes | 0,990 | 0,990 | 0,990 | 798 |
| green-glass | 0,926 | 0,946 | 0,936 | 92 |
| metal | 0,741 | 0,922 | 0,822 | 115 |
| paper | 0,926 | 0,943 | 0,934 | 158 |
| plastic | 0,862 | 0,815 | 0,838 | 130 |
| shoes | 0,980 | 0,973 | 0,976 | 297 |
| trash | 1,000 | 0,942 | 0,970 | 104 |
| white-glass | 0,887 | 0,879 | 0,883 | 116 |

Laporan lengkap: [MobileNetV2](outputs/reports/mobilenetv2_classification_report.txt) · [CNN](outputs/reports/cnn_classification_report.txt)

---

## 🔍 Analisis Kesalahan

| Model | Benar | Salah |
|---|---|---|
| CNN | 1.852 | 472 |
| MobileNetV2 | 2.203 | 121 |

### MobileNetV2, model terbaik
![CM MobileNetV2](outputs/reports/mobilenetv2_confusion_matrix.png)

### CNN
![CM CNN](outputs/reports/cnn_confusion_matrix.png)

### Cara membaca
Baris adalah label asli, kolom adalah prediksi. Diagonal berarti benar, di luar diagonal berarti tertukar.

### Batasan evaluasi
Data uji berasal dari dataset yang sama dengan data latih, sehingga akurasi pada foto kamera bisa lebih rendah.
- MobileNetV2 unggul 15,1 poin akurasi karena memakai fitur visual yang sudah dipelajari dari ImageNet.
- Ada *overfitting* ringan pada MobileNetV2 (akurasi latih 98,3%, validasi 94,6%).
- `metal` memiliki *precision* terendah (0,74): 37 gambar kelas lain ditebak sebagai logam.
- `plastic` paling sering tertukar dengan `white-glass` dan `metal`.
- CNN awal *underfitting*. Perbaikan jadwal learning rate memberi kenaikan terbesar.

---

## ⚖ Perbandingan Menyeluruh

| Model | Kelebihan | Kekurangan | Cocok untuk |
|---|---|---|---|
| CNN | Kecil (14,3 MB), tanpa bobot pretrained | Akurasi lebih rendah | Baseline |
| MobileNetV2 | Akurasi 94,8% | Lebih besar (22,1 MB) | Model utama |

**Model default:** MobileNetV2, karena macro F1 validasinya tertinggi.

---

## 🎨 Fitur Utama

### 📸 Scan Sampah
Unggah foto atau pakai kamera, pilih model, lalu tekan **Mulai Scan**. Hasil menampilkan kategori, status keyakinan, saran pembuangan, dan empat kemungkinan teratas.

### 📊 Perbandingan Model
Metrik ringkas, F1 per kelas, kurva training, dan confusion matrix.

---

## 🚀 Instalasi

Kebutuhan: Python 3.13, PDM, dan Git.

```bash
git clone https://github.com/RajendraAlfaruq/PilahPintar-Sistem-Klasifikasi-Sampah-Berbasis-Citra.git
cd PilahPintar-Sistem-Klasifikasi-Sampah-Berbasis-Citra
pdm install
pdm run streamlit run app.py
```

Melatih ulang (dataset diekstrak ke `data/garbage_classification/`):

```bash
pdm run python src/prepare_data.py
pdm run python src/train.py mobilenetv2
pdm run python src/train.py cnn
pdm run python src/evaluate.py
pdm run python src/choose_threshold.py
```

---

## 💻 Cara Penggunaan

1. Buka aplikasi dan pilih model.
2. Unggah foto satu benda, atau ambil lewat kamera.
3. Tekan **Mulai Scan**.

### Contoh prediksi dengan Python
Jalankan dari folder utama proyek:

```python
import json, sys
import keras
import tensorflow as tf

sys.path.append("src")
from preprocessing import load_image

model = keras.models.load_model("outputs/models/mobilenetv2.keras")
classes = json.load(open("outputs/models/class_names.json"))
image = load_image(tf.io.read_file("foto.jpg"))
probabilities = model(tf.expand_dims(image, 0), training=False).numpy()[0]
print(classes[probabilities.argmax()], f"{probabilities.max():.1%}")
```

---

## 🌐 Demo Langsung

[![Buka Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pilahpintar-sistem-klasifikasi-sampah-berbasis-citra.streamlit.app)

https://pilahpintar-sistem-klasifikasi-sampah-berbasis-citra.streamlit.app

---

## 📁 Struktur Proyek

```
PilahPintar/
│
├── .streamlit/
│   └── config.toml                              # Tema aplikasi
│
├── outputs/
│   ├── models/
│   │   ├── class_names.json                     # Urutan 12 kelas
│   │   ├── cnn.keras                            # Model CNN
│   │   ├── mobilenetv2.keras                    # Model MobileNetV2
│   │   └── threshold.json                       # Batas keyakinan
│   ├── reports/
│   │   ├── cnn_classification_report.txt
│   │   ├── cnn_confusion_matrix.png
│   │   ├── cnn_history.csv
│   │   ├── cnn_history.png
│   │   ├── mobilenetv2_classification_report.txt
│   │   ├── mobilenetv2_confusion_matrix.png
│   │   ├── mobilenetv2_history.csv
│   │   ├── mobilenetv2_history.png
│   │   └── perbandingan.csv                     # Ringkasan kedua model
│   ├── class_names.json
│   ├── distribusi_dataset.png
│   └── distribusi_penyeimbangan.png
│
├── src/
│   ├── choose_threshold.py                      # Menentukan batas keyakinan
│   ├── classifier_page.py                       # Halaman scan
│   ├── config.py                                # Konfigurasi
│   ├── dashboard.py                             # Halaman perbandingan
│   ├── dataset.py                               # Pipeline tf.data
│   ├── evaluate.py                              # Evaluasi model
│   ├── models.py                                # Arsitektur model
│   ├── prepare_data.py                          # Pembersihan dan split data
│   ├── preprocessing.py                         # Decode dan resize gambar
│   ├── result_view.py                           # Panel hasil
│   ├── train.py                                 # Training
│   ├── ui.py                                    # Gaya tampilan
│   └── waste_info.py                            # Saran pembuangan
│
├── .gitignore
├── README.md
├── app.py                                       # Aplikasi web
├── pdm.lock
├── pyproject.toml
└── requirements.txt                             # Dependensi deploy
```

---

## 🔨 Teknologi

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-orange?logo=tensorflow&logoColor=white) ![Keras](https://img.shields.io/badge/Keras-red?logo=keras&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white) ![Colab](https://img.shields.io/badge/Colab-F9AB00?logo=googlecolab&logoColor=white)

---

## 📚 Referensi

- [Garbage Classification, Kaggle](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)
- Sandler dkk. (2018), [MobileNetV2](https://arxiv.org/abs/1801.04381)
- [Keras](https://keras.io/) · [Streamlit](https://docs.streamlit.io/)

---

## 👤 Kontributor

**Muhammad Rajendra Alfaruq** · [@RajendraAlfaruq](https://github.com/RajendraAlfaruq)

---

## 📝 Lisensi

Proyek untuk keperluan akademik. Dataset mengikuti lisensi yang tercantum di halaman Kaggle.

---

## 🙏 Ucapan Terima Kasih

Penyedia dataset di Kaggle, TensorFlow, Keras, Streamlit, dan Laboratorium Informatika UMM.

---

## 📞 Kontak

- [Repositori](https://github.com/RajendraAlfaruq/PilahPintar-Sistem-Klasifikasi-Sampah-Berbasis-Citra)
- [Demo](https://pilahpintar-sistem-klasifikasi-sampah-berbasis-citra.streamlit.app)
- [Dataset](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)

---

## 📌 Statistik Singkat

| Metrik | Nilai |
|---|---|
| Akurasi uji terbaik | 94,8% |
| Macro F1 uji terbaik | 0,925 |
| Jumlah model | 2 |
| Jumlah kelas | 12 |
| Gambar bersih | 15.493 |
| Data uji | 2.324 |
