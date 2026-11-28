# 🐄 SapiSehat — Deteksi Penyakit Kulit Sapi

Aplikasi web berbasis **Streamlit** untuk mengklasifikasikan foto kulit sapi ke dalam dua kelas: **Sakit** atau **Sehat**, menggunakan model **Convolutional Neural Network (CNN)** yang dilatih untuk mendeteksi gejala **Dermatophilosis**.

> Stack: Streamlit · TensorFlow / Keras · CNN · Python

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.51-FF4B4B?logo=streamlit&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

---

## 🔍 Ringkasan

Peternakan bisa mengalami kerugian besar kalau penyakit kulit terdeteksi terlambat. Project ini mencoba mempermudah deteksi awal: pengguna cukup mengunggah satu foto kulit sapi, lalu model memberi prediksi beserta tingkat keyakinannya.

| Informasi | Nilai |
| --- | --- |
| Jenis masalah | Klasifikasi gambar biner |
| Kelas | `Sakit`, `Sehat` |
| Input model | Gambar RGB 150 × 150 piksel |
| Jumlah data | 1.127 gambar (902 train / 225 validasi) |
| Arsitektur | CNN 3 blok konvolusi + Dense + Dropout |
| Status | ✅ Berjalan lokal, ⚠️ model masih perlu perbaikan |

---

## ✨ Fitur

- Upload drag & drop gambar `.jpg`, `.jpeg`, atau `.png`
- Preview gambar yang diunggah
- Tombol deteksi dengan loading indicator
- Hasil prediksi + angka **tingkat keyakinan model**
- Bar probabilitas untuk masing-masing kelas (Sakit / Sehat)
- Tampilan responsif di desktop maupun ponsel
- Disclaimer bahwa hasil **bukan pengganti diagnosis dokter hewan**

### Tampilan aplikasi

![Tampilan aplikasi SapiSehat](docs/app-preview.png)

---

## 🧠 Metodologi

### Dataset

- Total **1.127 gambar**, terbagi menjadi 2 kelas: `Sakit` dan `Sehat`.
- Split validation `0.2` dengan `seed=123` → **902 gambar training** dan **225 gambar validasi**.
- Dataset **tidak disertakan** di repository ini. Letakkan folder dataset sendiri dan sesuaikan `DATA_DIR` di notebook training.
- Struktur folder yang diharapkan:

```text
dataset/
├── Sakit/
└── Sehat/
```

### Preprocessing

- Gambar di-resize ke **150 × 150** dengan `ImageOps.fit(..., LANCZOS)`.
- Gambar dikonversi ke RGB terlebih dahulu agar PNG transparan tidak error.
- Nilai piksel dinormalisasi dengan faktor `1/255`.
- Ditambahkan dimensi batch sebelum masuk ke model: `(1, 150, 150, 3)`.

### Arsitektur model

| Layer | Konfigurasi |
| --- | --- |
| Rescaling | `1./255`, input `(150, 150, 3)` |
| Blok CNN 1 | `Conv2D(32, 3×3, relu)` → `MaxPooling2D(2×2)` |
| Blok CNN 2 | `Conv2D(64, 3×3, relu)` → `MaxPooling2D(2×2)` |
| Blok CNN 3 | `Conv2D(124, 3×3, relu)` → `MaxPooling2D(2×2)` |
| Classifier | `Flatten` → `Dense(124, relu)` → `Dropout(0.5)` |
| Output | `Dense(2, softmax)` |

### Training

- Optimizer: `adam`
- Loss: `sparse_categorical_crossentropy`
- Metrik: `accuracy`
- Epoch: `25`, batch size `32`

### Hasil yang tercatat di notebook

| Metrik | Epoch terbaik (ke-11) | Epoch terakhir (ke-25) |
| --- | ---: | ---: |
| Training accuracy | 93,35% | 99,45% |
| Validation accuracy | **85,33%** | 82,22% |
| Validation loss | 0,5782 | 0,9525 |

> ⚠️ Training accuracy terus naik sementara validation loss ikut naik — ini indikasi **overfitting**. Angka di atas ditampilkan apa adanya, bukan klaim akurasi final.

---

## 🚀 Cara menjalankan

### Prasyarat

- Python 3.10+ (project ini diuji dengan **Python 3.13.9 / Anaconda, macOS arm64**)
- Paket yang dibutuhkan: `streamlit`, `tensorflow`, `numpy`, `pillow`

Versi yang digunakan saat pengembangan:

```text
streamlit   1.51.0
tensorflow  2.21.0
keras       3.13.2
numpy       2.3.5
pillow      12.0.0
```

### Langkah

```bash
# 1. Clone repository dan masuk ke folder project
git clone https://github.com/suciasmeiranda/Cowscan.git
cd Cowscan

# 2. (Opsional tapi disarankan) buat virtual environment
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows

# 3. Install dependency
pip install -r requirements.txt

# 4. Jalankan aplikasi
streamlit run app.py
```

Lalu buka di browser:

```text
http://localhost:8501
```

> ❗ Buka lewat URL di atas, **bukan** dengan membuka file `app.py` langsung di browser.

---

## 🛠️ Troubleshooting

### Streamlit crash dengan `Segmentation fault` saat import TensorFlow

Pada environment tertentu, `keras` meng-import `pandas` → `pyarrow`, dan kombinasinya bisa menyebabkan segfault. `app.py` sudah berisi workaround berikut sebelum import TensorFlow:

```python
import sys
sys.modules["pyarrow"] = None
```

Pastikan kamu menjalankan `app.py` versi terbaru.

### Warning protobuf

Jika muncul warna `protobuf` tidak sesuai (`streamlit` meminta `<7`), jalankan:

```bash
pip install "protobuf<7"
```

Ini tidak mengubah logika aplikasi, hanya menyamakan versi dependency.

---

## 📁 Struktur project

```text
.
├── app.py               # Aplikasi Streamlit (UI + inference)
├── model_sapi_cnn.h5     # Model CNN hasil training (~52 MB)
├── train_model.ipynb     # Notebook training + grafik akurasi
├── requirements.txt      # Dependency yang sudah diuji
├── .gitignore            # File yang tidak ikut di-commit
├── docs/
│   └── app-preview.png   # Screenshot tampilan aplikasi
└── README.md             # Dokumentasi ini
```

---

## ⚠️ Batasan

- Model masih **overfit** dan belum dioptimalkan untuk produksi.
- Prediksi hanya berdasarkan **satu gambar**, tanpa riwayat hewan atau gejala lain.
- Dataset tidak ikut di-upload ke repository.
- Path dataset di notebook masih menggunakan path absolut Windows (`C:\Users\User\...`) dan perlu disesuaikan.
- File model berukuran **~52 MB**, di atas batas peringatan 50 MB GitHub.
- Hasil aplikasi **bukan pengganti pemeriksaan dan diagnosis dokter hewan**.

---

## 🔧 Rencana perbaikan

- [x] Pisahkan dependency ke `requirements.txt` dan tambahkan `.gitignore`
- [x] Rename file menjadi `app.py` dan `train_model.ipynb`
- [ ] Simpan model memakai **Git LFS** atau host eksternal (GitHub Release / Drive / Hugging Face)
- [ ] Bersihkan output notebook, ganti path dataset ke path relatif
- [ ] Tambah data augmentation, early stopping, dan/atau transfer learning untuk mengurangi overfitting
- [x] Tambah screenshot UI
- [ ] Deploy ke Streamlit Community Cloud (opsional)
- [ ] Tambah contoh gambar uji untuk memudahkan orang mencoba aplikasi

---

## 📝 Catatan untuk GitHub

Karena `model_sapi_cnn.h5` berukuran ~52 MB, GitHub akan memberi peringatan saat push. Disarankan memakai Git LFS:

```bash
git lfs install
git lfs track "*.h5"
git add .gitattributes
```

Setelah itu, sesuaikan `load_my_model()` di `app.py` jika model akhirnya disimpan di luar repository.

> ⏸️ Untuk saat ini penanganan Git LFS / host eksternal **ditunda** dan file model tetap disertakan apa adanya.

---

## 📄 Lisensi

Project ini menggunakan lisensi **MIT**. Detailnya ada di file [LICENSE](LICENSE) © 2026 Suci.

---

## ⚖️ Disclaimer

Aplikasi ini dibuat sebagai project pembelajaran keras dan computer vision. Prediksi yang ditampilkan bersifat eksperimental dan **tidak boleh dijadikan satu-satunya dasar keputusan medis atau penanganan penyakit hewan**. Selalu konsultasikan ke dokter hewan untuk diagnosis dan penanganan yang tepat.

---

## 🙋 Kontak

Untuk pertanyaan atau saran, silakan hubungi pembuat project melalui LinkedIn Suci Asmeiranda dan Team.

> 📩 **Catatan:** untuk detail proses, dataset, dan **hasil training machine learning**, silakan menghubungi pembuat project melalui **LinkedIn** ([Suci Asmeiranda](https://id.linkedin.com/in/suci-asmeiranda) dan tim).
