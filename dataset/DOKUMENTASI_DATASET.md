# Dokumentasi Dataset: RDD2022 subset India + China_MotorBike

Proyek: Deteksi Kerusakan Jalan Berbasis YOLO (Track B, Object Detection). Dataset asli **tidak diunggah ulang** karena ukurannya besar (zip 13,3 GB) dan berlisensi CC BY-SA; dokumen ini berisi sumber, cara mengunduh, dan statistik subset yang benar-benar dipakai.

## 1. Sumber dan lisensi

| Komponen | Isi |
|---|---|
| Nama | RDD2022, *The multi-national Road Damage Dataset released through CRDDC 2022* |
| Publikasi | D. Arya dkk., "RDD2022: A multi-national image dataset for automatic road damage detection," arXiv:2209.08538, 2022 (*Geoscience Data Journal*, 2024) |
| Sumber unduhan | FigShare artikel 21431547 v1, file `RDD2022_released_through_CRDDC2022.zip` (13.264.172.619 byte): https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547 |
| Repo resmi | https://github.com/sekilab/RoadDamageDetector |
| Lisensi | CC BY 4.0 (FigShare); citra CC BY-SA 4.0 (README resmi). Kami mengikuti yang lebih ketat: atribusi, tanpa redistribusi ulang. |
| Privasi | Wajah dan plat nomor sudah di-blur oleh penyusun dataset. |
| Cara mengunduh ulang | `notebooks/01_data_prep_eda.ipynb` (mengunduh hanya bagian India dan China_MotorBike dengan HTTP Range) atau `src/prepare_dataset.py --partial ...` |

## 2. Subset dan alasan pemilihan

Dipakai dua sub-set negara: **India** (jalan negara berkembang, lalu lintas campuran, lubang dominan; citra 720×720 dari smartphone di mobil) dan **China_MotorBike** (kamera di sepeda motor, paling dekat dengan pola lalu lintas Indonesia; citra 512×512). RDD2022 tidak memuat data Indonesia, sehingga generalisasi ke jalan Indonesia tidak diklaim.

Data train resmi berlabel subset ini: 9.683 citra, 11.481 instance. Test resmi CRDDC tidak berlabel, sehingga split train/val/test dibuat dari data train resmi.

## 3. Kelas dan format anotasi

| ID YOLO | Kode | Jenis kerusakan |
|---|---|---|
| 0 | D00 | Longitudinal crack (retak memanjang) |
| 1 | D10 | Transverse crack (retak melintang) |
| 2 | D20 | Alligator crack (retak kulit buaya) |
| 3 | D40 | Pothole (lubang) |

- Anotasi asli: Pascal VOC XML (`xmin, ymin, xmax, ymax`), dibuat penyusun dataset dengan LabelImg.
- Dikonversi ke format YOLO (`kelas cx cy w h`, ternormalisasi 0–1), satu file `.txt` per citra; citra tanpa kerusakan disimpan sebagai background (file label kosong).
- Label di luar 4 kelas dibuang: D44 1.062, Repair 277, D01 179, D43 57, D11 45, D50 28, D0w0 1 (label tidak valid).
- Kontrol kualitas: ukuran citra dibaca dari file; 0 ketidaksesuaian ukuran, 0 XML hilang, 0 citra hilang, 0 box keluar batas, 0 box degenerate.

## 4. Split dan pencegahan kebocoran data

- 70/15/15 per negara dengan **block split**: citra diurutkan sesuai urutan pengambilan, dibagi blok 50 citra berurutan, blok diacak (seed 42) lalu dialokasikan ke test, val, train. Frame berdekatan dari jalan yang sama tidak tersebar ke train dan test.
- **Cek near-duplicate** dengan dHash 64-bit (jarak Hamming ≤ 4): 3.552 pasangan lintas split ditemukan (`near_duplicates.csv`), dan **633 citra val/test** yang mirip citra train dibuang.
- Pembagian setiap citra tercatat di `split_manifest.csv` (stem, negara, split, blok, resolusi, jumlah box).

## 5. Jumlah data dan distribusi kelas (setelah split dan pembuangan duplikat)

| Split | Citra | Background | D00 | D10 | D20 | D40 | Total instance |
|---|---|---|---|---|---|---|---|
| Train | 6.683 | 3.108 | 2.932 | 812 | 1.852 | 2.345 | 7.941 |
| Validation | 1.187 | 563 | 503 | 142 | 332 | 404 | 1.381 |
| Test | 1.180 | 583 | 470 | 162 | 279 | 403 | 1.314 |
| **Total** | **9.050** | **4.254** | **3.905** | **1.116** | **2.463** | **3.152** | **10.636** |

Per negara:

| Split | Negara | Citra | Background | D00 | D10 | D20 | D40 |
|---|---|---|---|---|---|---|---|
| Train | China_MotorBike | 1.377 | 30 | 1.838 | 769 | 433 | 147 |
| Train | India | 5.306 | 3.078 | 1.094 | 43 | 1.419 | 2.198 |
| Val | China_MotorBike | 231 | 10 | 315 | 133 | 78 | 35 |
| Val | India | 956 | 553 | 188 | 9 | 254 | 369 |
| Test | China_MotorBike | 238 | 2 | 307 | 149 | 79 | 36 |
| Test | India | 942 | 581 | 163 | 13 | 200 | 367 |

Temuan: D10 paling sedikit dan hampir seluruhnya dari China_MotorBike; D40 didominasi India; 46,5% citra train adalah background (hampir semuanya India).

Ukuran box (kategori COCO, resolusi asli): D20 92% large; D00 52% large, 43% medium; D40 58% medium dan 14% small (proporsi small tertinggi). Resolusi: India 720×720 (7.204 citra), China_MotorBike 512×512 (1.846 citra); keduanya di-letterbox ke 640 saat training.

## 6. Struktur folder dataset hasil `prepare_dataset.py`

```
rdd_yolo/
├── data.yaml                 # path split + nama 4 kelas
├── images/
│   ├── train/  India_xxxxxx.jpg, China_MotorBike_xxxxxx.jpg
│   ├── val/
│   └── test/
├── labels/
│   ├── train/  <stem>.txt    # kelas cx cy w h (ternormalisasi)
│   ├── val/
│   └── test/
├── split_manifest.csv
├── near_duplicates.csv
├── dataset_summary.json
└── env_prepare.json
```

## 7. Isi folder ini

| File | Isi |
|---|---|
| `dataset_summary.json` | Statistik per split dan negara, kualitas anotasi, label yang dibuang, jumlah near-duplicate |
| `split_manifest.csv` | Split setiap citra |
| `near_duplicates.csv` | Pasangan near-duplicate val/test vs train |
| `data.yaml`, `env_prepare.json` | Konfigurasi dataset, seed, ukuran blok, versi software |
| `eda/` | Tabel (kelas per split, split per negara, resolusi, ukuran box) dan grafik EDA, contoh anotasi per kelas |
| `DATASET_catatan_perencanaan.md` | Catatan perencanaan dataset (opsi subset yang dipertimbangkan, statistik resmi per negara) |
