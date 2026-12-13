# Deteksi Kerusakan Jalan (Retak dan Lubang) Berbasis YOLO pada Subset RDD2022

Proyek akhir Computer Vision · Kelas KomB · Kelompok 6 · Track B (Object Detection) · Universitas Sumatera Utara

**Demo web:** _(Streamlit Community Cloud, tautan menyusul setelah deploy)_

Sistem ini mendeteksi empat jenis kerusakan jalan pada foto: retak memanjang (D00), retak melintang (D10),
retak kulit buaya (D20), dan lubang (D40). Model utama adalah **YOLO11s** yang di-fine-tune dari bobot COCO,
dibandingkan dengan baseline **YOLOv8n**.

## Anggota

| Nama | NIM | Peran |
|---|---|---|
| Patrick Nathan Wangsa | 231401071 | Data & EDA |
| Steven Winata Girsang | 231401059 | Baseline YOLOv8n |
| Kevin Gibran Lubis | 231401065 | Model utama YOLO11s |
| Virginia Simanungkalit | 231401062 | Evaluasi & analisis kesalahan |
| Michael Hartadi Ginting | 231401122 | Demo & dokumen |

Kontribusi dibagi rata (masing-masing 20%); rincian di [`docs/Kontribusi_Anggota.pdf`](docs/Kontribusi_Anggota.pdf).

## Hasil (test set internal, 1.180 citra)

| Model | Epoch | Ambang conf. | P | R | F1 | mAP@0.5 | mAP@0.5:0.95 | ms/citra (T4) |
|---|---|---|---|---|---|---|---|---|
| YOLOv8n (baseline) | 33/100 | 0,24 | 0,587 | 0,451 | 0,510 | 0,542 | 0,276 | 4,0 |
| **YOLO11s (utama)** | 50/50 | 0,32 | **0,689** | **0,579** | **0,629** | **0,676** | **0,384** | 9,1 |

Ambang confidence dipilih pada validation set; test set hanya dipakai sekali di akhir.
Rincian per kelas dan analisis kesalahan ada di [`hasil/RINGKASAN_HASIL.md`](hasil/RINGKASAN_HASIL.md).

## Data

RDD2022 (Arya dkk., 2022), FigShare artikel 21431547, lisensi CC BY 4.0. Subset yang dipakai: **India + China_MotorBike**.
Split blok 70/15/15 per negara (seed 42, blok 50) dan pemeriksaan near-duplicate dHash (633 citra val/test dibuang).
Dataset tidak disimpan di repo; skrip `src/prepare_dataset.py` mengunduh dan menyiapkannya. Dokumentasi lengkap di [`dataset/`](dataset/).

## Struktur repo

| Path | Isi |
|---|---|
| `app.py`, `detector.py`, `demo_config.json`, `requirements.txt` | Aplikasi demo Streamlit (inferensi ONNX dengan onnxruntime, tanpa PyTorch) |
| `examples/` | Contoh foto dari split test untuk mencoba demo |
| `weights/` | Bobot `best.pt` YOLO11s dan baseline YOLOv8n |
| `src/` | Kode preprocessing, EDA, training, evaluasi, dan pembuatan paket demo |
| `notebooks/` | Notebook Colab 01–04 (persiapan data, training, evaluasi test, demo) |
| `configs/` | `args.yaml` dan `run_config.json` persis dari setiap run |
| `hasil/` | Log training, metrik val/test, confusion matrix, kurva PR, grafik, contoh deteksi dan kesalahan |
| `dataset/` | Dokumentasi dataset, manifest split, daftar near-duplicate, EDA |
| `docs/` | Laporan akhir, artikel IEEE, kontribusi anggota, panduan deploy |
| `.github/workflows/export-onnx.yml` | Export `weights/best.pt` ke `best.onnx` lalu unggah ke Release v1.0 |

## Menjalankan demo secara lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

Saat pertama dijalankan, aplikasi mengunduh `best.onnx` dari `model_url` di `demo_config.json`
(aset [Release v1.0](../../releases/tag/v1.0)). Jika `best.onnx` sudah ada di folder root, file itu yang dipakai.

## Mereproduksi eksperimen

Jalankan notebook di Google Colab secara berurutan: `01_data_prep_eda` (CPU), `02_train_colab` (GPU T4),
`03_evaluate_test_colab`, lalu `04_demo_streamlit`. Versi pustaka yang dipakai tercatat di
`src/requirements-training.txt` dan `configs/*/run_config.json`. Penjelasan setiap skrip ada di [`src/README.md`](src/README.md).

## Lisensi data dan sitasi

S. Arya dkk., "RDD2022: A multi-national image dataset for automatic road damage detection," arXiv:2209.08538, 2022.
