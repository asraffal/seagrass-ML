"""
app.py — Streamlit App untuk Monitoring Padang Lamun
Menggunakan model U-Net + ResNet-34 pada citra Sentinel-2

Cara pakai:
  streamlit run app.py
"""

import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import segmentation_models_pytorch as smp
import rasterio
from rasterio.io import MemoryFile
import io
import os
import gdown
from PIL import Image

# ─── Konfigurasi halaman ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Monitoring Padang Lamun",
    page_icon="🌿",
    layout="wide",
)

# ─── Konstanta ───────────────────────────────────────────────────────────────
N_CLASSES   = 4
PATCH_SIZE  = 256
STRIDE_INF  = 128
INFER_BATCH = 4

CLASS_NAMES = ["Background", "Coral/Algae", "Seagrass (Lamun)", "Microalgal Mats"]
CLASS_COLORS = np.array([
    [0,   0,   0  ],   # 0 Background  → hitam
    [255, 127, 0  ],   # 1 Coral       → oranye
    [0,   200, 80 ],   # 2 Lamun       → hijau
    [0,   120, 255],   # 3 Microalgal  → biru
], dtype=np.uint8)

CHANGE_COLORS = np.array([
    [50,  50,  50 ],   # 0 Non-lamun
    [0,   200, 80 ],   # 1 Tetap lamun
    [220, 50,  50 ],   # 2 Hilang/rusak
    [0,   150, 255],   # 3 Baru muncul
], dtype=np.uint8)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Fungsi utilitas ─────────────────────────────────────────────────────────
def normalize_image(img: np.ndarray) -> np.ndarray:
    """Normalisasi per-band ke [0,1] pakai percentile 2-98. NaN-safe."""
    result = np.zeros_like(img, dtype=np.float32)
    for b in range(img.shape[0]):
        band = img[b]
        if np.isnan(band).all():
            result[b] = 0.0
            continue
        p2, p98 = np.nanpercentile(band, [2, 98])
        norm_band = (band - p2) / (p98 - p2 + 1e-9)
        norm_band = np.clip(norm_band, 0, 1)
        result[b] = np.nan_to_num(norm_band, nan=0.0, posinf=1.0, neginf=0.0)
    return result


MODEL_PATH    = "best_unet_seagrass.pth"
GDRIVE_FILE_ID = "1fJPcedjNSkTxQYar7HVPlJm6UdQEe7Su"
GDRIVE_URL     = f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}"

@st.cache_resource(show_spinner="Mengunduh & memuat model U-Net…")
def load_model():
    """Download model dari Google Drive (sekali saja), lalu load ke memori."""
    if not os.path.exists(MODEL_PATH):
        with st.spinner("⬇️ Mengunduh model dari Google Drive (~60 MB)…"):
            gdown.download(GDRIVE_URL, MODEL_PATH, quiet=False)

    model = smp.Unet(
        encoder_name    = "resnet34",
        encoder_weights = None,
        in_channels     = 5,
        classes         = N_CLASSES,
        activation      = None,
    )
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


def predict_full_image(model, tif_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    """
    Prediksi citra GeoTIFF penuh dengan sliding window.
    Mengembalikan (pred_cls, img_norm) dalam numpy array.
    """
    with MemoryFile(tif_bytes) as memfile:
        with memfile.open() as src:
            img_full = src.read().astype(np.float64)   # (bands, H, W)
            H, W = src.height, src.width

    img_norm = normalize_image(img_full)               # float32 [0,1]
    img_norm = np.nan_to_num(img_norm, nan=0.0, posinf=1.0, neginf=0.0)

    pred_map  = np.zeros((N_CLASSES, H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.float32)

    # Buat daftar patch (sliding window)
    patches_hw = []
    for r in range(0, H, STRIDE_INF):
        for c in range(0, W, STRIDE_INF):
            r_end   = min(r + PATCH_SIZE, H)
            c_end   = min(c + PATCH_SIZE, W)
            r_start = max(0, r_end - PATCH_SIZE)
            c_start = max(0, c_end - PATCH_SIZE)
            patches_hw.append((r_start, c_start, r_end, c_end))

    # Inferensi per batch
    progress = st.progress(0, text="Memproses patch…")
    total_batches = (len(patches_hw) + INFER_BATCH - 1) // INFER_BATCH

    with torch.no_grad():
        for batch_i, i in enumerate(range(0, len(patches_hw), INFER_BATCH)):
            batch_patches = patches_hw[i : i + INFER_BATCH]
            batch_imgs = []
            for (r0, c0, r1, c1) in batch_patches:
                patch = img_norm[:, r0:r1, c0:c1]
                if patch.shape[1] < PATCH_SIZE or patch.shape[2] < PATCH_SIZE:
                    pad = np.zeros((img_norm.shape[0], PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
                    pad[:, : patch.shape[1], : patch.shape[2]] = patch
                    patch = pad
                batch_imgs.append(patch)

            batch_tensor = torch.tensor(np.stack(batch_imgs)).to(DEVICE)
            probs = torch.softmax(model(batch_tensor), dim=1).cpu().numpy()

            for j, (r0, c0, r1, c1) in enumerate(batch_patches):
                ph, pw = r1 - r0, c1 - c0
                pred_map[:, r0:r1, c0:c1] += probs[j, :, :ph, :pw]
                count_map[r0:r1, c0:c1]   += 1

            progress.progress(
                (batch_i + 1) / total_batches,
                text=f"Memproses patch… {batch_i+1}/{total_batches}",
            )

    progress.empty()
    count_map  = np.maximum(count_map, 1)
    pred_cls   = np.argmax(pred_map / count_map[np.newaxis], axis=0).astype(np.uint8)
    return pred_cls, img_norm


def label_to_rgb(pred_cls: np.ndarray) -> np.ndarray:
    return CLASS_COLORS[pred_cls]


def compute_stats(pred_cls: np.ndarray) -> dict:
    total = pred_cls.size
    return {
        name: {
            "pixels": int((pred_cls == c).sum()),
            "pct":    float((pred_cls == c).sum() / total * 100),
        }
        for c, name in enumerate(CLASS_NAMES)
    }


def make_change_map(pred_2019: np.ndarray, pred_2020: np.ndarray) -> np.ndarray:
    """Buat peta perubahan lamun antara dua prediksi."""
    lamun_a = (pred_2019 == 2)
    lamun_b = (pred_2020 == 2)
    change  = np.zeros_like(pred_2019, dtype=np.uint8)
    change[lamun_a & lamun_b]   = 1   # Tetap lamun
    change[lamun_a & ~lamun_b]  = 2   # Hilang/rusak
    change[~lamun_a & lamun_b]  = 3   # Baru muncul
    return change


def fig_to_image(fig) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    return Image.open(buf)


# ─── Legend helper ───────────────────────────────────────────────────────────
def legend_patches_segmentation():
    return [
        mpatches.Patch(color=np.array([0,   0,   0  ])/255, label="Background"),
        mpatches.Patch(color=np.array([255, 127, 0  ])/255, label="Coral/Algae"),
        mpatches.Patch(color=np.array([0,   200, 80 ])/255, label="Seagrass (Lamun)"),
        mpatches.Patch(color=np.array([0,   120, 255])/255, label="Microalgal Mats"),
    ]

def legend_patches_change():
    return [
        mpatches.Patch(color=np.array([50,  50,  50 ])/255, label="Non-lamun"),
        mpatches.Patch(color=np.array([0,   200, 80 ])/255, label="Lamun Tetap"),
        mpatches.Patch(color=np.array([220, 50,  50 ])/255, label="Lamun Hilang/Rusak"),
        mpatches.Patch(color=np.array([0,   150, 255])/255, label="Lamun Baru Muncul"),
    ]


# ═══════════════════════════════════════════════════════════════════════════
#  TAMPILAN STREAMLIT
# ═══════════════════════════════════════════════════════════════════════════

st.title("🌿 Monitoring Perubahan Padang Lamun")
st.markdown(
    "**Model:** U-Net + ResNet-34 encoder · "
    "**Input:** Citra Sentinel-2 multispektral (5 band) · "
    "**Kelas:** Background, Coral/Algae, Seagrass (Lamun), Microalgal Mats"
)
st.divider()

# ─── Sidebar ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Konfigurasi")
    st.info(f"Model otomatis diunduh dari Google Drive saat pertama kali dipakai.")
    st.divider()
    st.header("📂 Input Citra")
    mode = st.radio(
        "Mode analisis",
        ["🔍 Segmentasi Tunggal", "📊 Perbandingan 2 Waktu (Change Detection)"],
        index=0,
    )

# ─── Load model (auto-download dari Google Drive) ─────────────────────────
model = load_model()
st.sidebar.success(f"✅ Model siap · Device: `{DEVICE}`")

# ═══════════════════════════════════════════════════════════════════════════
#  MODE 1 — SEGMENTASI TUNGGAL
# ═══════════════════════════════════════════════════════════════════════════
if mode == "🔍 Segmentasi Tunggal":
    tif_file = st.file_uploader(
        "Upload citra Sentinel-2 (.tif / .tiff)",
        type=["tif", "tiff"],
        help="Citra GeoTIFF multispektral 5 band (B2,B3,B4,B5,B8)",
    )

    if tif_file is None:
        st.info("Upload file GeoTIFF untuk memulai prediksi.")
        st.stop()

    tif_bytes = tif_file.read()

    with st.spinner("Menjalankan prediksi segmentasi…"):
        pred_cls, img_norm = predict_full_image(model, tif_bytes)

    st.success("✅ Prediksi selesai!")

    # ── Visualisasi ──────────────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🛰️ Citra RGB (Band 4-3-2)")
        rgb = np.clip(np.stack([img_norm[2], img_norm[1], img_norm[0]], axis=-1), 0, 1)
        st.image(rgb, use_container_width=True)

    with col2:
        st.subheader("🗺️ Hasil Segmentasi")
        pred_rgb = label_to_rgb(pred_cls)
        st.image(pred_rgb, use_container_width=True)

    # Legend
    fig_leg, ax_leg = plt.subplots(figsize=(6, 0.6))
    ax_leg.axis("off")
    ax_leg.legend(handles=legend_patches_segmentation(), loc="center", ncol=4, fontsize=9)
    fig_leg.tight_layout()
    st.pyplot(fig_leg, use_container_width=True)
    plt.close(fig_leg)

    # ── Statistik area ────────────────────────────────────────────────────
    st.divider()
    st.subheader("📊 Statistik Luas per Kelas")
    stats = compute_stats(pred_cls)

    cols = st.columns(N_CLASSES)
    colors_hex = ["#333333", "#FF7F00", "#00C850", "#0078FF"]
    for i, (name, vals) in enumerate(stats.items()):
        with cols[i]:
            st.metric(label=name, value=f"{vals['pct']:.2f}%", delta=f"{vals['pixels']:,} piksel")

    # Bar chart
    fig_bar, ax = plt.subplots(figsize=(7, 3))
    ax.barh(
        [s for s in stats],
        [s["pct"] for s in stats.values()],
        color=colors_hex,
        edgecolor="white",
    )
    ax.set_xlabel("Persentase Luas (%)")
    ax.set_title("Distribusi Kelas Hasil Segmentasi")
    ax.invert_yaxis()
    for bar, (_, v) in zip(ax.patches, stats.items()):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{v['pct']:.2f}%", va="center", fontsize=9)
    fig_bar.tight_layout()
    st.pyplot(fig_bar, use_container_width=True)
    plt.close(fig_bar)

    # ── Download hasil ────────────────────────────────────────────────────
    st.divider()
    st.subheader("💾 Unduh Hasil")

    # Simpan GeoTIFF hasil prediksi dari bytes asli (ambil profile)
    with MemoryFile(tif_bytes) as memfile:
        with memfile.open() as src:
            out_profile = src.profile.copy()

    out_profile.update(count=1, dtype=rasterio.uint8, nodata=255)
    buf_tif = io.BytesIO()
    with MemoryFile() as mem_out:
        with mem_out.open(**out_profile) as dst:
            dst.write(pred_cls[np.newaxis, :, :])
        buf_tif.write(mem_out.read())

    st.download_button(
        label="⬇️ Download GeoTIFF Hasil Segmentasi",
        data=buf_tif.getvalue(),
        file_name="prediksi_segmentasi.tif",
        mime="image/tiff",
    )

    # Download gambar PNG
    fig_vis, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(rgb); axes[0].set_title("Citra RGB"); axes[0].axis("off")
    axes[1].imshow(pred_rgb); axes[1].set_title("Hasil Segmentasi"); axes[1].axis("off")
    fig_vis.legend(handles=legend_patches_segmentation(), loc="lower center",
                   ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.05))
    fig_vis.tight_layout()
    png_img = fig_to_image(fig_vis)
    plt.close(fig_vis)

    buf_png = io.BytesIO()
    png_img.save(buf_png, format="PNG")
    st.download_button(
        label="⬇️ Download Gambar PNG",
        data=buf_png.getvalue(),
        file_name="prediksi_segmentasi.png",
        mime="image/png",
    )


# ═══════════════════════════════════════════════════════════════════════════
#  MODE 2 — CHANGE DETECTION
# ═══════════════════════════════════════════════════════════════════════════
else:
    col_a, col_b = st.columns(2)
    with col_a:
        tif_t1 = st.file_uploader("Upload Citra Waktu-1 (lebih lama)", type=["tif", "tiff"])
        label_t1 = st.text_input("Label Waktu-1", value="2019")
    with col_b:
        tif_t2 = st.file_uploader("Upload Citra Waktu-2 (lebih baru)", type=["tif", "tiff"])
        label_t2 = st.text_input("Label Waktu-2", value="2020")

    if tif_t1 is None or tif_t2 is None:
        st.info("Upload **dua** file GeoTIFF untuk change detection.")
        st.stop()

    bytes_t1 = tif_t1.read()
    bytes_t2 = tif_t2.read()

    with st.spinner(f"Prediksi citra {label_t1}…"):
        pred_t1, img_norm_t1 = predict_full_image(model, bytes_t1)
    with st.spinner(f"Prediksi citra {label_t2}…"):
        pred_t2, img_norm_t2 = predict_full_image(model, bytes_t2)

    st.success("✅ Prediksi selesai!")

    # ── Cek ukuran sama ──────────────────────────────────────────────────
    if pred_t1.shape != pred_t2.shape:
        st.error(
            f"❌ Ukuran citra tidak sama: {pred_t1.shape} vs {pred_t2.shape}. "
            "Pastikan dua citra meliput area yang sama."
        )
        st.stop()

    change_map = make_change_map(pred_t1, pred_t2)

    # ── Visualisasi 2×3 grid ──────────────────────────────────────────────
    def to_rgb(img_norm):
        return np.clip(np.stack([img_norm[2], img_norm[1], img_norm[0]], axis=-1), 0, 1)

    st.subheader("🗺️ Perbandingan Visual")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"**Citra RGB {label_t1}**")
        st.image(to_rgb(img_norm_t1), use_container_width=True)
    with col2:
        st.markdown(f"**Citra RGB {label_t2}**")
        st.image(to_rgb(img_norm_t2), use_container_width=True)
    with col3:
        st.markdown("**Peta Perubahan Lamun**")
        st.image(CHANGE_COLORS[change_map], use_container_width=True)

    col4, col5 = st.columns(2)
    with col4:
        st.markdown(f"**Segmentasi {label_t1}**")
        st.image(label_to_rgb(pred_t1), use_container_width=True)
    with col5:
        st.markdown(f"**Segmentasi {label_t2}**")
        st.image(label_to_rgb(pred_t2), use_container_width=True)

    # Legend
    fig_leg2, ax_leg2 = plt.subplots(figsize=(7, 0.6))
    ax_leg2.axis("off")
    ax_leg2.legend(handles=legend_patches_change(), loc="center", ncol=4, fontsize=9)
    fig_leg2.tight_layout()
    st.pyplot(fig_leg2, use_container_width=True)
    plt.close(fig_leg2)

    # ── Statistik perubahan lamun ─────────────────────────────────────────
    st.divider()
    st.subheader("📊 Ringkasan Perubahan Padang Lamun")

    total      = pred_t1.size
    lamun_t1   = int((pred_t1 == 2).sum())
    lamun_t2   = int((pred_t2 == 2).sum())
    tetap      = int((change_map == 1).sum())
    hilang     = int((change_map == 2).sum())
    baru       = int((change_map == 3).sum())
    perubahan  = (lamun_t2 - lamun_t1) / max(lamun_t1, 1) * 100

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Luas Lamun {label_t1}", f"{lamun_t1/total*100:.2f}%", f"{lamun_t1:,} px")
    m2.metric(f"Luas Lamun {label_t2}", f"{lamun_t2/total*100:.2f}%", f"{lamun_t2:,} px")
    m3.metric("Lamun Hilang/Rusak",    f"{hilang/total*100:.2f}%",   f"{hilang:,} px")
    m4.metric("Lamun Baru Muncul",     f"{baru/total*100:.2f}%",     f"{baru:,} px")

    delta_txt = f"{'▲' if perubahan >= 0 else '▼'} {abs(perubahan):.2f}% dari {label_t1} ke {label_t2}"
    if perubahan < 0:
        st.error(f"⚠️ Terjadi **PENURUNAN** luas padang lamun: {delta_txt}")
    else:
        st.success(f"✅ Terjadi **PENINGKATAN** luas padang lamun: {delta_txt}")

    # Bar chart perbandingan
    fig_cmp, ax = plt.subplots(figsize=(7, 3))
    x = np.arange(N_CLASSES)
    w = 0.35
    colors_hex = ["#455A64", "#FF9800", "#4CAF50", "#2196F3"]
    pct_t1 = [(pred_t1 == c).sum() / total * 100 for c in range(N_CLASSES)]
    pct_t2 = [(pred_t2 == c).sum() / total * 100 for c in range(N_CLASSES)]
    b1 = ax.bar(x - w/2, pct_t1, w, label=label_t1, color=colors_hex, alpha=0.85)
    b2 = ax.bar(x + w/2, pct_t2, w, label=label_t2, color=colors_hex, alpha=0.5, hatch="//")
    ax.set_xticks(x)
    ax.set_xticklabels(["Background", "Coral", "Lamun", "Microalgal"])
    ax.set_ylabel("Persentase (%)")
    ax.set_title(f"Perbandingan Luas per Kelas: {label_t1} vs {label_t2}")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for bar in b1:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.2,
                f"{bar.get_height():.1f}%", ha="center", fontsize=7)
    for bar in b2:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.2,
                f"{bar.get_height():.1f}%", ha="center", fontsize=7)
    fig_cmp.tight_layout()
    st.pyplot(fig_cmp, use_container_width=True)
    plt.close(fig_cmp)

    # ── Download ──────────────────────────────────────────────────────────
    st.divider()
    st.subheader("💾 Unduh Hasil")

    def export_tif_bytes(pred_arr, src_bytes):
        with MemoryFile(src_bytes) as memfile:
            with memfile.open() as src:
                profile = src.profile.copy()
        profile.update(count=1, dtype=rasterio.uint8, nodata=255)
        buf = io.BytesIO()
        with MemoryFile() as mem_out:
            with mem_out.open(**profile) as dst:
                dst.write(pred_arr[np.newaxis, :, :])
            buf.write(mem_out.read())
        return buf.getvalue()

    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button(
            f"⬇️ GeoTIFF Segmentasi {label_t1}",
            data=export_tif_bytes(pred_t1, bytes_t1),
            file_name=f"segmentasi_{label_t1}.tif",
            mime="image/tiff",
        )
    with c2:
        st.download_button(
            f"⬇️ GeoTIFF Segmentasi {label_t2}",
            data=export_tif_bytes(pred_t2, bytes_t2),
            file_name=f"segmentasi_{label_t2}.tif",
            mime="image/tiff",
        )
    with c3:
        st.download_button(
            f"⬇️ GeoTIFF Peta Perubahan",
            data=export_tif_bytes(change_map, bytes_t1),
            file_name=f"change_map_{label_t1}_{label_t2}.tif",
            mime="image/tiff",
        )