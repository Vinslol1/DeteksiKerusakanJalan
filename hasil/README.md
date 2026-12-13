# 06 Hasil Eksperimen dan Evaluasi

Semua angka di laporan dan artikel berasal dari file di folder ini. Ringkasan: `RINGKASAN_HASIL.md`.

| Isi | Lokasi |
|---|---|
| Log training per epoch (loss, P, R, mAP) | `training_logs/<run>/results.csv`, kurva `results.png` |
| Konfigurasi eksperimen | `training_logs/<run>/args.yaml` (argumen Ultralytics lengkap), `run_config.json` (argumen + versi software + GPU) |
| Metrik validation | `val_summary.csv`, `training_logs/<run>/val_metrics.json` |
| Status baseline yang dihentikan di epoch 33 | `training_logs/baseline_yolov8n/status_finalisasi.json` |
| Tabel metrik test | `test_summary.csv` (per model), `test_per_class.csv` (per kelas: AP, P, R, F1, TP, FP, FN) |
| Evaluasi lengkap per model | `evaluasi_test/<model>/eval_test.json` (protokol, kurva ambang di validation, confusion matrix, jumlah kesalahan per jenis) |
| Daftar setiap kesalahan (FP/FN per objek) | `evaluasi_test/<model>/errors_test.csv` |
| Confusion matrix dan kurva PR (Ultralytics) | `evaluasi_test/main_yolo11s/confusion_matrix_normalized.png`, `BoxPR_curve.png` |
| Grafik laporan (AP per kelas, jenis kesalahan, ambang F1, distribusi kelas) | `grafik/` (`grafik/en/` versi bahasa Inggris untuk artikel) |
| Contoh hasil deteksi pada test set | `contoh_hasil_deteksi/` (biru = TP, merah = FP, oranye = FN) |

Protokol evaluasi: test set internal 1.180 citra (block split, tidak dipakai saat training/tuning), `imgsz=640`, mAP dengan `conf=0.001`, NMS IoU 0,7, `max_det=300`; P/R/F1 pada ambang confidence yang memaksimalkan F1 di validation (YOLO11s 0,32; YOLOv8n 0,24), IoU ≥ 0,5.

Catatan: baseline hanya dilatih 33 dari 100 epoch karena keterbatasan waktu GPU, sehingga selisih kedua model tidak murni efek arsitektur (dibahas di Bab IV 4.6).
