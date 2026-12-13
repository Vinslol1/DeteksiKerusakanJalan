# Deteksi Kerusakan Jalan — RDD2022 (Track B: Object Detection)

Kode proyek mata kuliah Computer Vision. Dataset: RDD2022 [Arya dkk., 2022] (CC BY 4.0 di FigShare / CC BY-SA 4.0 di repo resmi). Dataset **tidak** disertakan di repo ini; unduh lewat skrip.

## Isi

| File | Fungsi |
|---|---|
| `prepare_dataset.py` | Unduh RDD2022 (FigShare), ekstrak negara terpilih, konversi VOC→YOLO (4 kelas), block split 70/15/15 per negara, cek near-duplicate (dHash), tulis `data.yaml` + manifest + statistik |
| `eda.py` | Tabel & grafik distribusi kelas/negara/split, ukuran & aspect ratio box, resolusi, contoh ground-truth |
| `train.py` | Training Ultralytics (baseline/utama) dengan resume otomatis dari `last.pt`, mencatat config+versi+GPU, ringkasan metrik validation |
| `evaluate.py` | Evaluasi protokol tetap: mAP@0.5 & mAP@0.5:0.95 (conf 0.001, NMS IoU 0.7), P/R/F1 pada ambang yang dipilih di validation, kategori kesalahan (FP-duplicate/class/localization/background, FN), confusion matrix, galeri kesalahan |
| `notebooks/01_data_prep_eda.ipynb` | Menjalankan persiapan data + EDA di Colab dan menyimpan hasil ke Drive |
| `notebooks/02_train_colab.ipynb` | Training YOLOv8n (baseline) & YOLO11s (utama, mode hemat) di Colab T4, aman bila terputus |
| `notebooks/03_evaluate_test_colab.ipynb` | Evaluasi test set kedua model + tabel perbandingan + analisis kesalahan |
| `make_streamlit_bundle.py`, `notebooks/04_demo_streamlit.ipynb` | Export best.pt → best.onnx, membuat folder repo demo Streamlit (ambang confidence dari validation), lalu panduan deploy GitHub + Streamlit Community Cloud |
| root repo (`app.py`, `detector.py`, ...) | Sumber demo: `app.py` (Streamlit), `detector.py` (inferensi ONNX tanpa PyTorch), `requirements.txt`, `demo_config.json`, `README.md` repo |

## Cara menjalankan (Colab)

Notebook **berdiri sendiri**: kode `.py` sudah tertanam, tidak perlu menyalin folder ke Drive.

1. `01_data_prep_eda.ipynb` (runtime CPU): **Run all**. Mengunduh hanya bagian India + China_MotorBike dari zip RDD2022 13,3 GB (HTTP Range; fallback unduhan penuh), lalu konversi, split, EDA. Hasil: `MyDrive/CV_RoadDamage/rdd_yolo_prepared.zip` + `07_Dataset_Dokumentasi/generated/`.
2. `02_train_colab.ipynb` (runtime T4): training YOLOv8n lalu YOLO11s (mode hemat: 50 epoch, patience 10, cache disk; opsi FREEZE=10). Jika terputus, jalankan sel yang sama untuk melanjutkan.
3. `03_evaluate_test_colab.ipynb`: sekali di akhir, untuk tabel test + analisis kesalahan.
4. `04_demo_streamlit.ipynb` (CPU): membuat paket demo lalu deploy ke Streamlit Community Cloud lewat GitHub (lihat langkah di notebook).

Setiap langkah yang gagal menghentikan notebook dengan pesan error yang jelas.

## Cara menjalankan (lokal/CLI)

```bash
pip install pillow pandas matplotlib numpy
python prepare_dataset.py --partial --zip ./RDD2022_partial.zip \
    --countries India China_MotorBike --out ./rdd_yolo --seed 42 --block 50 --drop-dups
python eda.py --data ./rdd_yolo
```

Jika zip sudah diekstrak manual, gunakan `--raw <folder>` dengan struktur `<folder>/<Negara>/*.jpg|*.xml`.

## Status eksekusi

Seluruh pipeline sudah dijalankan pada data RDD2022 asli di Google Colab:
- Persiapan data dan EDA (notebook 01): 29 Nov 2026, CPU (lihat `dataset/env_prepare.json`).
- Training (notebook 02): YOLOv8n mulai 29 Nov 2026, dihentikan dan difinalisasi pada epoch 33 dari 100; YOLO11s 30 Nov 2026, 50/50 epoch. GPU Tesla T4, Python 3.13, PyTorch 2.14.1, Ultralytics 8.4.22x (lihat `configs/*/run_config.json`).
- Evaluasi test (notebook 03): 30 Nov 2026, sekali di akhir setelah model dan ambang dipilih di validation.

Konfigurasi persis setiap run ada di `configs/` (salinan `args.yaml` dan `run_config.json` dari folder run). Log dan metrik ada di `hasil/`, bobot di `weights/`.

Pengujian tambahan selama pengembangan (data sintetis, uji resume, uji unit pencocokan TP/FP/FN) hanya untuk memastikan kode berjalan; angkanya tidak dipakai di laporan.

## Hasil (test set internal, 30 Nov 2026)
| Model | Epoch | P | R | F1 | mAP@0.5 | mAP@0.5:0.95 | ms/citra (T4) |
|---|---|---|---|---|---|---|---|
| YOLOv8n (baseline) | 33/100 | 0,587 | 0,451 | 0,510 | 0,542 | 0,276 | 4,0 |
| YOLO11s (utama) | 50/50 | 0,689 | 0,579 | 0,629 | 0,676 | 0,384 | 9,1 |

Ambang confidence dipilih di validation (0,24 dan 0,32). Rincian di `hasil/RINGKASAN_HASIL.md`.
