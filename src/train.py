#!/usr/bin/env python3
"""
train.py — Training baseline / model utama dengan Ultralytics, dengan resume otomatis.

- Semua run disimpan di --project (arahkan ke Google Drive di Colab), sehingga bila sesi
  Colab terputus, menjalankan perintah yang sama akan MELANJUTKAN dari last.pt.
- Pemilihan model terbaik (best.pt) memakai fitness di VALIDATION set (bawaan Ultralytics:
  0.1*mAP@0.5 + 0.9*mAP@0.5:0.95). Test set TIDAK disentuh di sini.
- Konfigurasi, versi library, dan GPU dicatat ke <run>/run_config.json.

Contoh:
  python train.py --model yolov8n.pt --name baseline_yolov8n --data /content/rdd_yolo/data.yaml \
      --project /content/drive/MyDrive/CV_RoadDamage/05_Hasil_Eksperimen/runs --epochs 100 --batch 32
"""
from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path


def env_info() -> dict:
    import torch
    import ultralytics
    info = {"python": platform.python_version(), "torch": torch.__version__, "ultralytics": ultralytics.__version__,
            "cuda": torch.version.cuda, "gpu": None, "platform": platform.platform()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="mis. yolov8n.pt, yolo11m.pt, rtdetr-l.pt")
    ap.add_argument("--name", required=True, help="nama run, mis. baseline_yolov8n")
    ap.add_argument("--data", required=True)
    ap.add_argument("--project", required=True, help="folder run (taruh di Drive agar bisa resume)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--optimizer", default="SGD")
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--momentum", type=float, default=0.937)
    ap.add_argument("--weight-decay", type=float, default=0.0005)
    ap.add_argument("--cos-lr", action="store_true")
    ap.add_argument("--patience", type=int, default=20, help="early stopping berdasarkan fitness validation")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default=None)
    ap.add_argument("--amp", default=True, type=lambda s: s.lower() != "false")
    ap.add_argument("--fraction", type=float, default=1.0, help="fraksi data train (hanya untuk uji cepat)")
    ap.add_argument("--cache", default="false", choices=["false", "ram", "disk"], help="cache citra agar epoch lebih cepat")
    ap.add_argument("--freeze", type=int, default=0, help="bekukan N layer awal (backbone) untuk mempercepat training")
    ap.add_argument("--finalize", action="store_true",
                    help="hentikan run yang belum selesai: pakai best.pt dari epoch yang SUDAH selesai, tandai DONE, tanpa training lagi")
    a = ap.parse_args()

    from ultralytics import RTDETR, YOLO

    run_dir = Path(a.project) / a.name
    last = run_dir / "weights" / "last.pt"
    Loader = RTDETR if "rtdetr" in a.model.lower() else YOLO

    if a.finalize and not (run_dir / "DONE").exists():
        import csv
        best = run_dir / "weights" / "best.pt"
        if not best.exists():
            raise SystemExit(f"[train] {best} belum ada; tidak ada epoch selesai untuk difinalisasi")
        rows = list(csv.DictReader(open(run_dir / "results.csv")))
        done_ep = len(rows)
        planned = None
        if (run_dir / "args.yaml").exists():
            import yaml
            planned = yaml.safe_load(open(run_dir / "args.yaml")).get("epochs")
        key = next((k for k in rows[0] if "mAP50-95" in k), None)
        best_ep = int(max(rows, key=lambda r: 0.1 * float(r[[k for k in r if "mAP50(B)" in k][0]]) + 0.9 * float(r[key]))["epoch"].strip()) if key else None
        note = {"stopped_manually": True, "epochs_completed": done_ep, "epochs_planned": planned, "best_epoch_by_val_fitness": best_ep,
                "finalized_utc": datetime.now(timezone.utc).isoformat()}
        (run_dir / "DONE").write_text(json.dumps(note, indent=2))
        print(f"[train] run {a.name} difinalisasi: {done_ep} epoch selesai dari {planned} rencana; best.pt = epoch {best_ep} (fitness validation)")
    elif (run_dir / "DONE").exists():
        print(f"[train] run {a.name} sudah selesai sebelumnya; lewati training (hapus file DONE untuk melatih ulang).")
    elif last.exists():
        print(f"[train] melanjutkan dari {last}")
        model = Loader(str(last))
        try:
            model.train(resume=True)
        except AssertionError as e:  # Ultralytics: "training to N epochs is finished, nothing to resume"
            if "finished" not in str(e):
                raise
            print(f"[train] {e}")
    else:
        cfg = dict(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, optimizer=a.optimizer, lr0=a.lr0,
                   momentum=a.momentum, weight_decay=a.weight_decay, cos_lr=a.cos_lr, patience=a.patience,
                   seed=a.seed, deterministic=True, workers=a.workers, project=a.project, name=a.name,
                   exist_ok=True, amp=a.amp, fraction=a.fraction, plots=True, save=True,
                   fliplr=0.5, flipud=0.0,  # flip vertikal tidak masuk akal untuk citra jalan
                   cache=False if a.cache == "false" else a.cache)
        if a.freeze > 0:
            cfg["freeze"] = a.freeze
        if a.device is not None:
            cfg["device"] = a.device
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run_config.json").write_text(json.dumps(
            {"model": a.model, "train_args": cfg, "env": env_info(),
             "started_utc": datetime.now(timezone.utc).isoformat()}, indent=2))
        model = Loader(a.model)
        model.train(**cfg)

    if not (run_dir / "DONE").exists():
        (run_dir / "DONE").write_text(datetime.now(timezone.utc).isoformat())
    best = run_dir / "weights" / "best.pt"
    print(f"[train] selesai. best (dipilih via validation): {best}")

    # Ringkasan metrik VALIDATION dari best.pt (bukan test)
    m = Loader(str(best)).val(data=a.data, split="val", imgsz=a.imgsz, conf=0.001, iou=0.7, max_det=300,
                              plots=False, project=str(run_dir), name="val_best", exist_ok=True)
    names = m.names
    out = {"split": "val", "weights": str(best), "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map),
           "per_class": {names[int(c)]: {"AP50": float(m.box.ap50[i]), "AP50_95": float(m.box.ap[i])}
                         for i, c in enumerate(m.box.ap_class_index)}}
    done_txt = (run_dir / "DONE").read_text()
    if done_txt.strip().startswith("{"):
        out["training_status"] = json.loads(done_txt)
    elif (run_dir / "results.csv").exists():
        import csv
        rows = list(csv.DictReader(open(run_dir / "results.csv")))
        if rows:
            k50 = next(k for k in rows[0] if "mAP50(B)" in k); k95 = next(k for k in rows[0] if "mAP50-95" in k)
            best_ep = int(max(rows, key=lambda r: 0.1 * float(r[k50]) + 0.9 * float(r[k95]))["epoch"].strip())
            cfg_y = run_dir / "args.yaml"
            import yaml
            planned = yaml.safe_load(open(cfg_y)).get("epochs") if cfg_y.exists() else None
            out["training_status"] = {"stopped_manually": False, "epochs_completed": len(rows), "epochs_planned": planned,
                                      "best_epoch_by_val_fitness": best_ep}
    out["params"] = int(sum(p.numel() for p in Loader(str(best)).model.parameters()))
    out["speed_ms_per_img"] = {k: float(v) for k, v in m.speed.items()}
    (run_dir / "val_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
