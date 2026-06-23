# 🌿 Monitoring Padang Lamun — Streamlit App

Aplikasi web untuk segmentasi dan deteksi perubahan padang lamun menggunakan model **U-Net + ResNet-34** pada citra satelit **Sentinel-2** (5 band multispektral).

> Penelitian: *Monitoring Perubahan dan Kerusakan Padang Lamun Menggunakan Algoritma U-Net Berbasis Citra Satelit Sentinel-2 di Beberapa Perairan Sulawesi Tenggara*  
> Tim: Asraf Falaj Buntala (E1E124030) · Putri Fadhilah Zuhairah (E1E124076)  
> Universitas Halu Oleo — Mata Kuliah Machine Learning

---

## 🚀 Deploy di Streamlit Cloud

### Langkah-langkah

1. **Fork / upload repo ini ke GitHub**
2. Buka [share.streamlit.io](https://share.streamlit.io) → **New app**
3. Pilih repo ini, branch `main`, file `app.py`
4. Klik **Deploy!**

---

## 🖥️ Jalankan Lokal

```bash
# 1. Clone repo
git clone https://github.com/<username>/seagrass-app.git
cd seagrass-app

# 2. Buat virtual environment (opsional tapi disarankan)
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Jalankan app
streamlit run app.py
```

---

## 📁 Struktur File

```
seagrass-app/
├── app.py                  ← aplikasi utama Streamlit
├── requirements.txt        ← dependencies Python
├── README.md
└── .streamlit/
    └── config.toml         ← tema & konfigurasi server
```

> **Model tidak diikutkan di repo** (ukurannya besar).  
> Upload `best_unet_seagrass.pth` langsung di sidebar aplikasi.

---

## 🔍 Cara Pakai

### Mode 1 — Segmentasi Tunggal
1. Upload `best_unet_seagrass.pth` di sidebar
2. Upload citra Sentinel-2 GeoTIFF 5-band
3. Hasil segmentasi & statistik luas langsung tampil
4. Bisa download GeoTIFF hasil + gambar PNG

### Mode 2 — Change Detection (2 Waktu)
1. Upload model `.pth` di sidebar
2. Upload **dua** citra GeoTIFF (misal 2019 & 2020)
3. App otomatis prediksi keduanya dan buat **peta perubahan lamun**
4. Statistik: lamun tetap, lamun hilang/rusak, lamun baru muncul

---

## 🗂️ Format Input Citra

| Properti     | Nilai                                    |
|--------------|------------------------------------------|
| Format       | GeoTIFF (`.tif`)                         |
| Jumlah band  | 5 (B2, B3, B4, B5/RedEdge, B8/NIR)      |
| Resolusi     | 10 m/piksel (Sentinel-2)                 |
| CRS          | Bebas (EPSG:4326, UTM, dsb.)             |
| Ukuran       | Bebas (sliding window 256×256, stride 128)|

---

## 🏷️ Kelas Output

| Nilai Piksel | Kelas             | Warna      |
|:------------:|-------------------|------------|
| 0            | Background        | ⬛ Hitam   |
| 1            | Coral / Algae     | 🟠 Oranye  |
| 2            | Seagrass (Lamun)  | 🟢 Hijau   |
| 3            | Microalgal Mats   | 🔵 Biru    |

---

## 📦 Dependencies Utama

- `streamlit` — antarmuka web
- `torch` + `segmentation-models-pytorch` — model U-Net
- `rasterio` — baca/tulis GeoTIFF
- `numpy`, `matplotlib`, `Pillow` — visualisasi

---

## ⚠️ Catatan

- Streamlit Cloud punya RAM terbatas (~1 GB). Untuk citra sangat besar (>500 MB), jalankan secara lokal.
- Model bekerja paling baik pada citra perairan Sulawesi Tenggara sesuai data training.
- Output GeoTIFF bisa dibuka di **QGIS** untuk analisis spasial lanjutan.
