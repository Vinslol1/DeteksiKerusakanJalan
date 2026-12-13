"""Demo Streamlit: Deteksi Kerusakan Jalan (RDD2022 India + China_MotorBike).

Unggah foto jalan -> model YOLO11s (format ONNX, tanpa PyTorch) mendeteksi D00/D10/D20/D40
dan menampilkan bounding box, kelas, serta confidence. Ambang confidence default adalah
ambang yang dipilih di VALIDATION set (demo_config.json), bukan dari test set.
"""
import json
import urllib.request
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

from detector import Detector

ROOT = Path(__file__).parent
CFG = json.loads((ROOT / "demo_config.json").read_text())

LABELS = {
    "D00": "Retak memanjang (D00)",
    "D10": "Retak melintang (D10)",
    "D20": "Retak kulit buaya (D20)",
    "D40": "Lubang (D40)",
}
COLORS = {"D00": (42, 120, 214), "D10": (224, 123, 0), "D20": (26, 158, 92), "D40": (214, 51, 75)}

st.set_page_config(page_title="Deteksi Kerusakan Jalan", page_icon="🛣️", layout="wide")


@st.cache_resource(show_spinner="Memuat model...")
def load_detector() -> Detector:
    local = ROOT / CFG["weights"]
    if not local.exists():
        url = CFG.get("model_url", "")
        if not url:
            st.error(f"File model {CFG['weights']} tidak ditemukan dan model_url kosong di demo_config.json.")
            st.stop()
        local = Path("/tmp") / CFG["weights"]
        if not local.exists():
            urllib.request.urlretrieve(url, local)
    return Detector(str(local))


def font(size):
    for f in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw(image: Image.Image, dets):
    out = image.copy()
    d = ImageDraw.Draw(out)
    lw = max(2, round(min(out.size) / 250))
    f = font(max(12, round(min(out.size) / 40)))
    for x in dets:
        col = COLORS.get(x["name"], (255, 255, 0))
        d.rectangle([x["x1"], x["y1"], x["x2"], x["y2"]], outline=col, width=lw)
        tag = f"{x['name']} {x['score']:.2f}"
        tb = d.textbbox((0, 0), tag, font=f)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0, x["y1"] - th - 6)
        d.rectangle([x["x1"], ty, x["x1"] + tw + 8, ty + th + 6], fill=col)
        d.text((x["x1"] + 4, ty + 2), tag, fill=(255, 255, 255), font=f)
    return out


st.title("Deteksi Kerusakan Jalan")
st.markdown(
    f"Model **{CFG['model_name']}** dilatih pada subset India + China_MotorBike dari RDD2022. "
    "Kelas: retak memanjang (D00), retak melintang (D10), retak kulit buaya (D20), dan lubang (D40). "
    "Model tidak dilatih dengan data jalan Indonesia, jadi hasil pada foto Indonesia bersifat uji coba."
)

with st.sidebar:
    st.header("Pengaturan")
    conf = st.slider("Ambang confidence", 0.05, 0.90, float(CFG["conf_threshold"]), 0.01,
                     help=f"Default {CFG['conf_threshold']} dipilih pada validation set.")
    st.caption(f"NMS IoU {CFG['iou_nms']} · input {CFG['imgsz']} px · versi model {CFG.get('version', '-')}")
    st.markdown("**Warna kotak**")
    for k, v in LABELS.items():
        r, g, b = COLORS[k]
        st.markdown(f"<span style='color:rgb({r},{g},{b});font-weight:700'>■</span> {v}", unsafe_allow_html=True)

examples = sorted((ROOT / "examples").glob("*.jpg")) if (ROOT / "examples").exists() else []
up = st.file_uploader("Unggah foto jalan (JPG/PNG)", type=["jpg", "jpeg", "png"])
choice = None
if examples:
    choice = st.selectbox("atau pilih contoh dari test set", ["(tidak ada)"] + [p.name for p in examples])

image = None
if up is not None:
    image = Image.open(up).convert("RGB")
elif choice and choice != "(tidak ada)":
    image = Image.open(ROOT / "examples" / choice).convert("RGB")

if image is None:
    st.info("Unggah foto jalan atau pilih contoh untuk memulai deteksi.")
    st.stop()

det = load_detector()
dets, ms = det(image, conf=conf, iou=float(CFG["iou_nms"]))

c1, c2 = st.columns(2)
c1.image(image, caption="Foto jalan", width="stretch")
c2.image(draw(image, dets), caption="Hasil deteksi", width="stretch")

if dets:
    df = pd.DataFrame([{"Kelas": LABELS.get(x["name"], x["name"]), "Confidence": round(x["score"], 3),
                        "x1": round(x["x1"]), "y1": round(x["y1"]), "x2": round(x["x2"]), "y2": round(x["y2"])}
                       for x in dets]).sort_values("Confidence", ascending=False)
    cnt = df["Kelas"].value_counts()
    st.success(f"Terdeteksi {len(dets)} kerusakan: " + ", ".join(f"{k} × {v}" for k, v in cnt.items())
               + f" · waktu proses {ms:.0f} ms (CPU)")
    st.dataframe(df, hide_index=True, width="stretch")
else:
    st.warning(f"Tidak ada kerusakan terdeteksi pada ambang {conf:.2f} · waktu proses {ms:.0f} ms (CPU)")
