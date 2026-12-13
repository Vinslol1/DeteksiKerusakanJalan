#!/usr/bin/env python3
"""
evaluate.py — Evaluasi dengan protokol eksplisit + analisis kesalahan (Track B).

Protokol (sama untuk semua model):
  (1) mAP Ultralytics pada split evaluasi: imgsz=640, conf=0.001, NMS IoU=0.7, max_det=300.
      mAP@0.5 = AP pada IoU 0.5; mAP@0.5:0.95 = rata-rata AP pada IoU 0.50:0.05:0.95 (COCO).
      AP per kelas, lalu dirata-rata macro atas 4 kelas.
  (2) Precision/Recall/F1 pada ambang confidence TETAP. Ambang dipilih dengan memaksimalkan
      F1 (micro, semua kelas) di VALIDATION set, lalu dipakai apa adanya di TEST set.
      Pencocokan: greedy per citra berdasar confidence menurun; TP jika kelas sama dan
      IoU >= 0.5 dengan GT yang belum dipakai.
  (3) Kategori kesalahan pada ambang tsb:
      FP-duplicate   : kelas benar & IoU>=0.5, tapi GT sudah dipasangkan (deteksi ganda)
      FP-class       : IoU>=0.5 dengan GT kelas lain (salah kelas)
      FP-localization: IoU terbaik dengan GT kelas sama di [0.1, 0.5) (box meleset)
      FP-background  : tidak overlap berarti dengan GT mana pun (IoU<0.1)
      FN             : GT tidak terdeteksi; dicatat juga apakah tertutup prediksi kelas lain.

Contoh:
  python evaluate.py --weights runs/main_yolo11s/weights/best.pt --data /content/rdd_yolo/data.yaml \
      --out /content/drive/MyDrive/CV_RoadDamage/05_Hasil_Eksperimen/eval/main_yolo11s --gallery 24
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

IOU_MATCH = 0.5
IOU_LOC_MIN = 0.1


# ----------------------------------------------------------------------------- utils
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N,4), b: (M,4) xyxy -> (N,M)"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def load_gt(label_path: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    if not label_path.exists():
        return np.zeros((0, 4)), np.zeros(0, int)
    rows = [l.split() for l in label_path.read_text().splitlines() if l.strip()]
    if not rows:
        return np.zeros((0, 4)), np.zeros(0, int)
    arr = np.array(rows, float)
    c = arr[:, 0].astype(int)
    cx, cy, bw, bh = arr[:, 1] * w, arr[:, 2] * h, arr[:, 3] * w, arr[:, 4] * h
    return np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1), c


def match_image(gt_b, gt_c, pr_b, pr_c, pr_s, thr):
    """Kembalikan list event: (kind, cls, conf, iou, pred_idx|-1, gt_idx|-1)."""
    keep = np.where(pr_s >= thr)[0]
    keep = keep[np.argsort(-pr_s[keep], kind="stable")]
    ious = iou_matrix(pr_b[keep], gt_b) if len(keep) else np.zeros((0, len(gt_b)))
    used = np.zeros(len(gt_b), bool)
    ev = []
    for k, pi in enumerate(keep):
        c = pr_c[pi]
        row = ious[k] if len(gt_b) else np.zeros(0)
        same = np.where(gt_c == c)[0]
        free = same[~used[same]]
        if len(free) and row[free].max() >= IOU_MATCH:
            gi = free[np.argmax(row[free])]
            used[gi] = True
            ev.append(("TP", c, pr_s[pi], row[gi], pi, gi))
            continue
        if len(same) and row[same].max() >= IOU_MATCH:
            gi = same[np.argmax(row[same])]
            ev.append(("FP-duplicate", c, pr_s[pi], row[gi], pi, gi))
            continue
        other = np.where(gt_c != c)[0]
        if len(other) and row[other].max() >= IOU_MATCH:
            gi = other[np.argmax(row[other])]
            ev.append(("FP-class", c, pr_s[pi], row[gi], pi, gi))
            continue
        if len(same) and row[same].max() >= IOU_LOC_MIN:
            gi = same[np.argmax(row[same])]
            ev.append(("FP-localization", c, pr_s[pi], row[gi], pi, gi))
            continue
        ev.append(("FP-background", c, pr_s[pi], float(row.max()) if len(row) else 0.0, pi, -1))
    # FN
    conf_cover = {e[5] for e in ev if e[0] == "FP-class"}
    for gi in np.where(~used)[0]:
        ev.append(("FN-under-wrong-class" if gi in conf_cover else "FN", gt_c[gi], np.nan, np.nan, -1, gi))
    return ev


def prf(events, n_cls):
    tp = Counter(); fp = Counter(); fn = Counter()
    for img_ev in events:
        for kind, c, *_ in img_ev:
            if kind == "TP":
                tp[c] += 1
            elif kind.startswith("FP"):
                fp[c] += 1
            else:
                fn[c] += 1
    res = {}
    for c in list(range(n_cls)) + ["all"]:
        t = sum(tp.values()) if c == "all" else tp[c]
        f_p = sum(fp.values()) if c == "all" else fp[c]
        f_n = sum(fn.values()) if c == "all" else fn[c]
        p = t / (t + f_p) if t + f_p else 0.0
        r = t / (t + f_n) if t + f_n else 0.0
        res[c] = {"TP": t, "FP": f_p, "FN": f_n, "P": p, "R": r, "F1": 2 * p * r / (p + r) if p + r else 0.0}
    return res


# ----------------------------------------------------------------------------- model I/O
def predict_split(model, data_root: Path, split: str, imgsz: int, iou_nms: float, batch: int):
    img_dir = data_root / "images" / split
    files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    store = {}
    for i in range(0, len(files), batch):
        chunk = files[i:i + batch]
        for f, r in zip(chunk, model.predict([str(x) for x in chunk], imgsz=imgsz, conf=0.001, iou=iou_nms,
                                             max_det=300, verbose=False)):
            h, w = r.orig_shape
            b = r.boxes
            store[f.stem] = {"path": str(f), "w": w, "h": h,
                             "pb": b.xyxy.cpu().numpy(), "pc": b.cls.cpu().numpy().astype(int), "ps": b.conf.cpu().numpy()}
            gb, gc = load_gt(data_root / "labels" / split / f"{f.stem}.txt", w, h)
            store[f.stem]["gb"], store[f.stem]["gc"] = gb, gc
    return store


def run_matching(store, thr):
    return {k: match_image(v["gb"], v["gc"], v["pb"], v["pc"], v["ps"], thr) for k, v in store.items()}


def select_threshold(store, n_cls, grid=np.round(np.arange(0.05, 0.91, 0.01), 2)):
    best, curve = (0.0, 0.25), []
    for t in grid:
        f1 = prf(run_matching(store, t).values(), n_cls)["all"]["F1"]
        curve.append((float(t), f1))
        if f1 > best[0]:
            best = (f1, float(t))
    return best[1], curve


def ultra_metrics(model, data, split, imgsz, iou_nms, out: Path):
    m = model.val(data=data, split=split, imgsz=imgsz, conf=0.001, iou=iou_nms, max_det=300, plots=True,
                  project=str(out), name=f"ultralytics_{split}", exist_ok=True, verbose=False)
    names = m.names
    per = {}
    for i, c in enumerate(m.box.ap_class_index):
        per[names[int(c)]] = {"P_at_maxF1": float(m.box.p[i]), "R_at_maxF1": float(m.box.r[i]),
                              "AP50": float(m.box.ap50[i]), "AP50_95": float(m.box.ap[i])}
    return {"mAP50": float(m.box.map50), "mAP50_95": float(m.box.map), "P_at_maxF1": float(m.box.mp),
            "R_at_maxF1": float(m.box.mr), "per_class": per, "speed_ms_per_img": {k: float(v) for k, v in m.speed.items()},
            "note": "P/R di sini dari Ultralytics pada conf yang memaksimalkan F1 di split ini sendiri; "
                    "untuk klaim gunakan fixed_threshold (ambang dari validation)."}


# ----------------------------------------------------------------------------- gallery
COL = {"GT": (40, 200, 40), "TP": (42, 120, 214), "FP": (214, 51, 75), "FN": (255, 165, 0)}


def gallery(store, events, names, out: Path, n: int):
    from PIL import Image, ImageDraw
    out.mkdir(parents=True, exist_ok=True)
    score = {k: sum(e[0] != "TP" for e in ev) for k, ev in events.items()}
    picks = [k for k, s in sorted(score.items(), key=lambda x: -x[1]) if s > 0][:n]
    for k in picks:
        v = store[k]
        im = Image.open(v["path"]).convert("RGB")
        d = ImageDraw.Draw(im)
        for b, c in zip(v["gb"], v["gc"]):
            d.rectangle(list(b), outline=COL["GT"], width=2)
            d.text((b[0] + 2, b[3] - 12), f"GT {names[c]}", fill=COL["GT"])
        for kind, c, conf, iou, pi, gi in events[k]:
            if pi < 0:
                b = v["gb"][gi]
                d.rectangle(list(b), outline=COL["FN"], width=3)
                d.text((b[0] + 2, b[1] + 2), f"{kind} {names[c]}", fill=COL["FN"])
                continue
            b = v["pb"][pi]
            col = COL["TP"] if kind == "TP" else COL["FP"]
            d.rectangle(list(b), outline=col, width=2)
            d.text((b[0] + 2, b[1] + 2), f"{kind} {names[c]} {conf:.2f}", fill=col)
        im.save(out / f"{score[k]:02d}err_{k}.jpg", quality=90)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True, help="data.yaml")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--select-split", default="val", help="split untuk memilih ambang confidence")
    ap.add_argument("--eval-split", default="test")
    ap.add_argument("--conf-thr", type=float, help="paksa ambang (lewati pemilihan di validation)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--iou-nms", type=float, default=0.7)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--gallery", type=int, default=24, help="jumlah citra dengan kesalahan terbanyak yang digambar")
    a = ap.parse_args()
    if a.select_split == a.eval_split == "test":
        raise SystemExit("Ambang tidak boleh dipilih di test set.")

    import yaml
    from ultralytics import RTDETR, YOLO
    model = (RTDETR if "rtdetr" in a.weights.lower() else YOLO)(a.weights)
    cfg = yaml.safe_load(open(a.data))
    root = Path(cfg["path"])
    names = cfg["names"] if isinstance(cfg["names"], dict) else dict(enumerate(cfg["names"]))
    n_cls = len(names)
    a.out.mkdir(parents=True, exist_ok=True)

    result = {"weights": a.weights, "protocol": {"imgsz": a.imgsz, "conf_for_mAP": 0.001, "iou_nms": a.iou_nms,
              "max_det": 300, "iou_match": IOU_MATCH, "threshold_selected_on": a.select_split if a.conf_thr is None else "manual",
              "eval_split": a.eval_split}}

    # (2a) pilih ambang di validation
    if a.conf_thr is None:
        sel = predict_split(model, root, a.select_split, a.imgsz, a.iou_nms, a.batch)
        thr, curve = select_threshold(sel, n_cls)
        result["threshold_curve_" + a.select_split] = curve
        result[f"fixed_threshold_{a.select_split}"] = {names[k] if k != "all" else k: v
                                                        for k, v in prf(run_matching(sel, thr).values(), n_cls).items()}
    else:
        thr = a.conf_thr
    result["conf_threshold"] = thr
    print(f"[eval] ambang confidence = {thr} (dipilih di {result['protocol']['threshold_selected_on']})")

    # (1) mAP Ultralytics di split evaluasi
    result["ultralytics_" + a.eval_split] = ultra_metrics(model, a.data, a.eval_split, a.imgsz, a.iou_nms, a.out)

    # (2b)+(3) P/R/F1 & kesalahan di split evaluasi
    ev_store = predict_split(model, root, a.eval_split, a.imgsz, a.iou_nms, a.batch)
    events = run_matching(ev_store, thr)
    result[f"fixed_threshold_{a.eval_split}"] = {names[k] if k != "all" else k: v for k, v in prf(events.values(), n_cls).items()}
    kinds = Counter(); per_cls = defaultdict(Counter); conf_mat = np.zeros((n_cls + 1, n_cls + 1), int)  # +1 = background
    rows = []
    for k, ev in events.items():
        for kind, c, conf, iou, pi, gi in ev:
            kinds[kind] += 1; per_cls[names[c]][kind] += 1
            if kind == "TP":
                conf_mat[c, c] += 1
            elif kind == "FP-class":
                conf_mat[c, ev_store[k]["gc"][gi]] += 1
            elif kind in ("FP-background", "FP-localization", "FP-duplicate"):
                conf_mat[c, n_cls] += 1
            elif kind == "FN":
                conf_mat[n_cls, c] += 1
            rows.append([k, kind, names[c], None if np.isnan(conf) else round(float(conf), 4),
                         None if np.isnan(iou) else round(float(iou), 3)])
    result["error_counts"] = dict(kinds)
    result["error_counts_per_class"] = {k: dict(v) for k, v in per_cls.items()}
    labels = [names[i] for i in range(n_cls)] + ["background"]
    result["confusion_matrix"] = {"rows=pred, cols=gt": labels, "matrix": conf_mat.tolist()}
    with open(a.out / f"errors_{a.eval_split}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["image", "kind", "class", "conf", "iou"]); w.writerows(rows)
    (a.out / f"eval_{a.eval_split}.json").write_text(json.dumps(result, indent=2, default=float))
    gallery(ev_store, events, names, a.out / f"gallery_{a.eval_split}", a.gallery)

    u = result["ultralytics_" + a.eval_split]; f = result[f"fixed_threshold_{a.eval_split}"]["all"]
    print(f"[eval] {a.eval_split}: mAP50={u['mAP50']:.4f} mAP50-95={u['mAP50_95']:.4f} | "
          f"@conf {thr}: P={f['P']:.4f} R={f['R']:.4f} F1={f['F1']:.4f}")
    print(f"[eval] kesalahan: {dict(kinds)}")
    print(f"[eval] hasil di {a.out}")


if __name__ == "__main__":
    main()
