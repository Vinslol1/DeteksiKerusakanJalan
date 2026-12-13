#!/usr/bin/env python3
"""
eda.py — Eksplorasi data subset RDD2022 hasil prepare_dataset.py.

Output (ke --out, default <data>/eda):
  - tabel_split_negara.csv      : jumlah citra, background, dan instance per kelas per split x negara
  - tabel_kelas_split.csv       : instance per kelas per split (+ persentase)
  - fig_kelas_per_split.png     : bar chart distribusi kelas per split
  - fig_kelas_per_negara.png    : bar chart distribusi kelas per negara
  - fig_ukuran_box.png          : histogram luas box relatif (sqrt(area_box/area_citra)) per kelas
  - fig_aspect_ratio.png        : histogram aspect ratio box (w/h, skala log) per kelas
  - fig_box_per_citra.png       : histogram jumlah box per citra
  - tabel_resolusi.csv          : resolusi citra per negara
  - tabel_ukuran_box_coco.csv   : kategori ukuran box small/medium/large (definisi COCO)
  - samples/sample_*.jpg        : contoh citra dengan ground-truth box (per kelas)
Semua angka dihitung dari data aktual; tidak ada nilai yang diisi manual.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLASSES = ["D00", "D10", "D20", "D40"]
DESC = {"D00": "Longitudinal crack", "D10": "Transverse crack", "D20": "Alligator crack", "D40": "Pothole"}
COLORS = {"D00": "#2a78d6", "D10": "#e07b00", "D20": "#1a9e5c", "D40": "#d6334b"}
SPLITS = ["train", "val", "test"]


def bar_grouped(df: pd.DataFrame, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(df.index))
    wd = 0.8 / len(CLASSES)
    for i, c in enumerate(CLASSES):
        vals = df[c].values if c in df else np.zeros(len(df))
        bars = ax.bar(x + (i - 1.5) * wd, vals, wd, label=f"{c} ({DESC[c]})", color=COLORS[c])
        ax.bar_label(bars, fontsize=7, padding=1)
    ax.set_xticks(x, df.index)
    ax.set_ylabel("Jumlah instance")
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw_samples(data: Path, man: pd.DataFrame, out: Path, per_class: int, seed: int) -> None:
    from PIL import Image, ImageDraw
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    train = man[(man.split == "train") & (man.n_boxes > 0)]
    stems = list(train.stem)
    rng.shuffle(stems)
    picked = {c: [] for c in CLASSES}
    for s in stems:
        lbl = (data / "labels" / "train" / f"{s}.txt").read_text().split("\n")
        cls = {CLASSES[int(l.split()[0])] for l in lbl if l.strip()}
        for c in cls:
            if len(picked[c]) < per_class:
                picked[c].append(s)
                break
        if all(len(v) >= per_class for v in picked.values()):
            break
    for c, ss in picked.items():
        for k, s in enumerate(ss):
            img_p = next((data / "images" / "train").glob(f"{s}.*"))
            im = Image.open(img_p).convert("RGB")
            W, H = im.size
            d = ImageDraw.Draw(im)
            for l in (data / "labels" / "train" / f"{s}.txt").read_text().split("\n"):
                if not l.strip():
                    continue
                ci, cx, cy, w, h = l.split()
                cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
                name = CLASSES[int(ci)]
                d.rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], outline=COLORS[name], width=3)
                d.text((cx - w / 2 + 3, cy - h / 2 + 2), name, fill=COLORS[name])
            im.save(out / f"sample_{c}_{k}_{s}.jpg", quality=90)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="Folder output prepare_dataset.py")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--samples-per-class", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = a.out or a.data / "eda"
    out.mkdir(parents=True, exist_ok=True)

    man = pd.read_csv(a.data / "split_manifest.csv")
    box = pd.read_csv(a.data / "boxes.csv")

    # tabel split x negara
    g_img = man.groupby(["split", "country"]).agg(images=("stem", "count"), background=("n_boxes", lambda s: int((s == 0).sum())))
    g_cls = box.groupby(["split", "country", "class"]).size().unstack("class", fill_value=0).reindex(columns=CLASSES, fill_value=0)
    t1 = g_img.join(g_cls, how="left").fillna(0).astype(int)
    t1 = t1.reindex(sorted(t1.index, key=lambda k: (SPLITS.index(k[0]), k[1])))
    t1.to_csv(out / "tabel_split_negara.csv")
    print("\n== Citra & instance per split x negara ==\n", t1.to_string())

    # tabel kelas x split
    t2 = box.groupby(["split", "class"]).size().unstack("class", fill_value=0).reindex(index=SPLITS, columns=CLASSES, fill_value=0)
    pct = (t2.T / t2.sum(axis=1)).T.mul(100).round(1).add_suffix("_%")
    pd.concat([t2, pct], axis=1).to_csv(out / "tabel_kelas_split.csv")
    print("\n== Instance per kelas per split ==\n", pd.concat([t2, pct], axis=1).to_string())
    bar_grouped(t2, "Distribusi instance per kelas per split", out / "fig_kelas_per_split.png")

    t3 = box.groupby(["country", "class"]).size().unstack("class", fill_value=0).reindex(columns=CLASSES, fill_value=0)
    bar_grouped(t3, "Distribusi instance per kelas per negara (semua split)", out / "fig_kelas_per_negara.png")

    # ukuran & aspect ratio box
    box["rel_size"] = np.sqrt(box.box_w * box.box_h / (box.img_w * box.img_h))
    box["aspect"] = box.box_w / box.box_h
    for col, fname, xlabel, logx in [("rel_size", "fig_ukuran_box.png", "sqrt(luas box / luas citra)", False),
                                      ("aspect", "fig_aspect_ratio.png", "aspect ratio w/h (log)", True)]:
        fig, ax = plt.subplots(figsize=(7, 4))
        for c in CLASSES:
            v = box.loc[box["class"] == c, col]
            if len(v):
                bins = np.logspace(np.log10(max(v.min(), 1e-3)), np.log10(v.max() + 1e-6), 40) if logx else 40
                ax.hist(v, bins=bins, histtype="step", linewidth=1.6, label=c, color=COLORS[c])
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel); ax.set_ylabel("Jumlah box")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(out / fname, dpi=150); plt.close(fig)
    # kategori ukuran ala COCO (dihitung pada resolusi asli citra)
    area = box.box_w * box.box_h
    box["size_cat"] = np.select([area < 32 ** 2, area < 96 ** 2], ["small", "medium"], "large")
    t4 = box.groupby(["class", "size_cat"]).size().unstack(fill_value=0).reindex(index=CLASSES, fill_value=0)
    t4.to_csv(out / "tabel_ukuran_box_coco.csv")
    print("\n== Kategori ukuran box (COCO: <32^2 small, <96^2 medium) ==\n", t4.to_string())

    # box per citra
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.hist(man.n_boxes, bins=np.arange(0, man.n_boxes.max() + 2) - 0.5, color="#2a78d6")
    ax.set_xlabel("Jumlah box per citra"); ax.set_ylabel("Jumlah citra")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "fig_box_per_citra.png", dpi=150); plt.close(fig)

    # resolusi
    res = man.groupby(["country", "width", "height"]).size().rename("n_images").reset_index()
    res.to_csv(out / "tabel_resolusi.csv", index=False)
    print("\n== Resolusi citra ==\n", res.to_string(index=False))

    draw_samples(a.data, man, out / "samples", a.samples_per_class, a.seed)
    print(f"\n[selesai] output EDA di {out}")


if __name__ == "__main__":
    main()
