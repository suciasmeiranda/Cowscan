# 🐄 CowScan — Deteksi Penyakit Kulit Sapi

Aplikasi web berbasis **Streamlit** yang mengklasifikasikan foto kulit sapi menjadi **Sakit** atau **Sehat** menggunakan **Convolutional Neural Network (CNN)** untuk mengenali gejala **Dermatophilosis**.

## 🎬 Demo

**1. Unggah foto kulit sapi**

![Tampilan awal CowScan](docs/demo-1-upload.png)

**2. Lihat hasil prediksi**

![Hasil deteksi CowScan](docs/demo-2-hasil.png)

Contoh gambar yang diunggah: [Dermatophilosis-steer.jpg](https://commons.wikimedia.org/wiki/File:Dermatophilosis-steer.jpg) © Alan R Walker, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).

---

## ✨ Fitur

- Unggah gambar `.jpg`, `.jpeg`, atau `.png` dengan drag & drop
- Pratinjau gambar dan penyesuaian ukuran otomatis ke 150 × 150 piksel
- Prediksi kelas beserta tingkat keyakinan model
- Bar probabilitas untuk kedua kelas (Sakit / Sehat)
- Tampilan responsif di desktop dan ponsel

---

## 🧠 Metodologi

| Aspek | Detail |
| --- | --- |
| Jenis masalah | Klasifikasi gambar biner |
| Kelas | `Sakit`, `Sehat` |
| Dataset | 1.127 gambar (902 training / 225 validasi, split 0.2, `seed=123`) |
| Input | Gambar RGB 150 × 150, piksel dinormalisasi dengan `1/255` |
| Arsitektur | 3 blok `Conv2D` + `MaxPooling2D` → `Flatten` → `Dense(124)` → `Dropout(0.5)` → `Dense(2, softmax)` |
| Training | `adam`, `sparse_categorical_crossentropy`, 25 epoch, batch 32 |
| Akurasi validasi terbaik | **85,3%** (epoch ke-11) |

Dataset tidak disertakan dalam repository. Untuk melatih ulang model, letakkan gambar di `dataset/Sakit` dan `dataset/Sehat`, lalu jalankan `train_model.ipynb`.

---

## 🚀 Cara menjalankan

```bash
git clone https://github.com/suciasmeiranda/Cowscan.git
cd Cowscan

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Buka `http://localhost:8501` di browser.

---

## 📄 Lisensi

MIT — detailnya ada di [LICENSE](LICENSE) © 2026 Suci Asmeiranda.

## 🙋 Kontak

[Suci Asmeiranda](https://id.linkedin.com/in/suci-asmeiranda)

---

## ⚕️ Disclaimer

Aplikasi ini dibuat sebagai project pembelajaran computer vision. Prediksinya bersifat eksperimental dan **bukan pengganti diagnosis dokter hewan**. Selalu konsultasikan ke dokter hewan untuk pemeriksaan dan penanganan yang tepat.
