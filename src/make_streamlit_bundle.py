"""Buat folder repo GitHub untuk demo Streamlit.

Langkah: export best.pt -> best.onnx (Ultralytics), baca ambang confidence dari eval_test.json
(dipilih di VALIDATION), salin app.py/detector.py/requirements.txt/README.md dari template,
tulis demo_config.json (model_url = aset GitHub Release), dan ambil contoh gambar dari split test.
"""
import argparse
import json
import shutil
from pathlib import Path

from PIL import Image


def pick_examples(img_dir: Path, lbl_dir: Path, out: Path, per_class: int = 1, max_side: int = 720):
    out.mkdir(parents=True, exist_ok=True)
    chosen, need = [], {0: per_class, 1: per_class, 2: per_class, 3: per_class}
    for lbl in sorted(lbl_dir.glob("*.txt")):
        lines = [l.split() for l in lbl.read_text().splitlines() if l.strip()]
        cls = {int(l[0]) for l in lines}
        hit = [c for c in cls if need.get(c, 0) > 0]
        if hit and 2 <= len(lines) <= 8:
            for c in hit:
                need[c] -= 1
            chosen.append(lbl.stem)
        if not any(need.values()):
            break
    for stem in chosen:
        src = next(img_dir.glob(stem + ".*"))
        im = Image.open(src).convert("RGB")
        im.thumbnail((max_side, max_side))
        im.save(out / f"{stem}.jpg", quality=85)
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--eval-json", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True, help="folder rdd_yolo (images/test, labels/test)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--github-user", default="")
    ap.add_argument("--repo", default="deteksi-kerusakan-jalan")
    ap.add_argument("--release-tag", default="v1.0")
    ap.add_argument("--model-name", default="YOLO11s")
    a = ap.parse_args()

    from ultralytics import YOLO
    a.out.mkdir(parents=True, exist_ok=True)
    onnx_path = Path(YOLO(str(a.weights)).export(format="onnx", imgsz=640, opset=12, simplify=True, dynamic=False))
    shutil.copy(onnx_path, a.out / "best.onnx")

    for f in ("app.py", "detector.py", "requirements.txt", "README.md"):
        shutil.copy(a.template / f, a.out / f)
    ev = json.loads(a.eval_json.read_text())
    url = (f"https://github.com/{a.github_user}/{a.repo}/releases/download/{a.release_tag}/best.onnx"
           if a.github_user else "")
    cfg = {"model_name": a.model_name, "weights": "best.onnx", "model_url": url,
           "conf_threshold": round(float(ev["conf_threshold"]), 2), "iou_nms": ev["protocol"]["iou_nms"],
           "imgsz": ev["protocol"]["imgsz"], "version": f"{a.weights.parent.parent.name}/best.pt"}
    (a.out / "demo_config.json").write_text(json.dumps(cfg, indent=2))
    ex = pick_examples(a.data / "images" / "test", a.data / "labels" / "test", a.out / "examples")
    print("[bundle] selesai:", a.out)
    print("[bundle] ambang confidence (dari validation):", cfg["conf_threshold"])
    print("[bundle] model_url:", url or "(kosong: best.onnx harus ikut di repo)")
    print("[bundle] contoh:", ex)
    print("[bundle] ukuran best.onnx: %.1f MB" % ((a.out / "best.onnx").stat().st_size / 1e6))


if __name__ == "__main__":
    main()
