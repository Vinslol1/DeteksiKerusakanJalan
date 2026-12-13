# Dokumentasi Dataset — RDD2022 (subset)

> Catatan perencanaan (29 Nov 2026). Statistik final subset ada di DOKUMENTASI_DATASET.md.

## A. Identitas dataset

| Komponen | Isi |
|---|---|
| Nama | RDD2022 — *The multi-national Road Damage Dataset released through CRDDC 2022* |
| Publikasi | Arya dkk., "RDD2022: A multi-national image dataset for automatic Road Damage Detection", arXiv:2209.08538 (2022); terbit di *Geoscience Data Journal* (2024) [1] |
| Kompetisi | Crowdsensing-based Road Damage Detection Challenge (CRDDC'2022), IEEE BigData 2022 [2] |
| Sumber unduhan | FigShare artikel 21431547, versi 1 (diunggah 2022-10-29). File: `RDD2022_released_through_CRDDC2022.zip` (13.264.172.619 byte), https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547 |
| Repo resmi | https://github.com/sekilab/RoadDamageDetector (tautan unduhan per-negara di AWS S3 per 29 Nov 2026 mengembalikan *403 AccessDenied*, jadi kita memakai FigShare) |
| Lisensi | FigShare: CC BY 4.0. README repo resmi: citra di bawah CC BY-SA 4.0. **Kita mengikuti yang lebih ketat (BY-SA)**: wajib atribusi; dataset tidak diunggah ulang, cukup tautan + instruksi. |
| Privasi | Wajah dan plat nomor sudah di-*blur* oleh penyusun dataset (README resmi). |
| Format anotasi | Pascal VOC XML (`xmin, ymin, xmax, ymax`), dibuat dengan LabelImg (Norway: CVAT) [1] |
| Total | 47.420 citra dari 6 negara, >55.000 instance kerusakan [1] |

### Kelas yang dipakai

| ID YOLO | Kode | Jenis kerusakan |
|---|---|---|
| 0 | D00 | Longitudinal crack (retak memanjang) |
| 1 | D10 | Transverse crack (retak melintang) |
| 2 | D20 | Alligator crack (retak kulit buaya) |
| 3 | D40 | Pothole (lubang) |

Label lain yang mungkin muncul di XML (mis. label perbaikan/marka) **dibuang** dan jumlahnya dicatat di `dataset_summary.json → quality.dropped_labels`.

### Statistik resmi per negara (data *train* berlabel) [1]

| Negara | Train | Test (tanpa label) | Instance train | D00 | D10 | D20 | D40 | Resolusi | Perangkat |
|---|---|---|---|---|---|---|---|---|---|
| Japan | 10.506 | 2.627 | 16.470 | 4.049 | 3.979 | 6.199 | 2.243 | 600×600 | smartphone di mobil |
| India | 7.706 | 1.959 | 6.831 | 1.555 | 68 | 2.021 | 3.187 | 720×720 (dari 960×720) | smartphone di mobil |
| Czech | 2.829 | 709 | 1.745 | 988 | 399 | 161 | 197 | 600×600 | smartphone di mobil |
| Norway | 8.161 | 2.040 | 11.229 | 8.570 | 1.730 | 468 | 461 | 3650×2044 | kamera kendaraan survei |
| United States | 4.805 | 1.200 | 11.014 | 6.750 | 3.295 | 834 | 135 | 640×640 | Google Street View |
| China_MotorBike | 1.977 | 500 | 4.650 | 2.678 | 1.096 | 641 | 235 | 512×512 | kamera di sepeda motor |
| China_Drone | 2.401 | 0 | 3.068 | 1.426 | 1.263 | 293 | 86 | 512×512 | drone |

## B. Catatan penting tentang Indonesia

RDD2022 **tidak memuat data Indonesia** (6 negara: Japan, India, Czech, Norway, US, China) [1], [2]. Dataset Indonesia yang ada di Roboflow Universe (mis. "RDD Indonesia 2023", CC BY 4.0) tidak menjelaskan asal citra, jumlah, maupun protokol anotasinya, dan kelasnya berbeda (D00/D20/D40/Repair, tanpa D10). Karena itu dataset tersebut **tidak dipakai untuk training/test utama**. Opsional: dipakai sebagai uji kualitatif lintas domain di Bab IV/V dengan catatan keterbatasan.

## C. Subset yang dipakai: **India + China_MotorBike** (diputuskan kelompok, 29 Nov 2026)

Alasan: India mewakili jalan negara berkembang dengan lalu lintas campuran dan pothole dominan; China_MotorBike diambil dengan kamera di sepeda motor (rata-rata 30 km/jam), paling dekat dengan pola lalu lintas Indonesia yang didominasi motor. Subset ini juga paling ringan untuk GPU gratis. **Konsekuensi yang harus dibahas di laporan:** kelas D10 (retak melintang) hanya ±1.164 instance (India 68), sehingga performa D10 diperkirakan paling rendah dan perlu dianalisis per kelas. Resolusi berbeda (720×720 vs 512×512) diseragamkan oleh letterbox ke 640.

Perbandingan opsi yang dipertimbangkan:

| Opsi | Negara | Citra train resmi | Instance (D00/D10/D20/D40) | Alasan |
|---|---|---|---|---|
| A | India + Japan + China_MotorBike | 20.189 | 27.951 (8.282 / 5.143 / 8.861 / 5.665) | Kondisi jalan Asia; India = negara berkembang dengan lalu lintas campuran dan pothole dominan; China_MotorBike = kamera di sepeda motor, relevan untuk lalu lintas Indonesia yang didominasi motor; Japan melengkapi D10 (India hanya 68). Distribusi 4 kelas relatif seimbang. |
| **B (dipilih)** | India + China_MotorBike | 9.683 | 11.481 (4.233 / 1.164 / 2.662 / 3.422) | Training paling murah; D10 sedikit. |
| C (penuh) | Semua 7 sub-set | 38.385 | 55.007 | Paling general; berat (Norway resolusi tinggi), tidak fokus konteks Indonesia. |

Angka di tabel ini dihitung dari tabel resmi [1], sebelum filter/split.

## D. Protokol split & pencegahan leakage

- **Test resmi tidak berlabel** → split train/val/test dibuat dari data train resmi: **70/15/15 per negara** (stratifikasi per negara).
- **Block split**: citra diurutkan berdasarkan nama file (urutan pengambilan), dibagi blok 50 citra berurutan, blok diacak (seed 42) lalu dialokasikan ke test → val → train. Tujuannya agar frame berdekatan (jalan yang sama) tidak berada di train sekaligus test.
- **Cek near-duplicate**: dHash 64-bit; pasangan val/test vs train dengan jarak Hamming ≤ 4 dicatat di `near_duplicates.csv` dan citra val/test tersebut dibuang (`--drop-dups`).
- Citra tanpa objek disimpan sebagai *background* (label kosong) untuk menekan false positive.
- **Test set hanya dipakai sekali di akhir** untuk model yang sudah dipilih via validation. Tidak ada tuning hyperparameter, threshold, atau pemilihan epoch berdasarkan test.
- Seed, ukuran blok, rasio, dan daftar negara disimpan di `data.yaml` dan `env_prepare.json`.

## E. Preprocessing (ringkas; detail di Bab III 3.3)

- Box di-*clip* ke batas citra; box degenerate (< 1 px) dibuang; ukuran citra dibaca dari file (bukan dipercaya dari XML).
- Konversi VOC → YOLO `cls cx cy w h` ternormalisasi.
- Resize ke `imgsz=640` + letterbox dan normalisasi [0,1] dilakukan oleh framework saat training.
- Augmentasi (hanya train): bawaan Ultralytics (mosaic, HSV, flip horizontal, scale/translate). Flip vertikal tidak dipakai (perspektif jalan).

## Referensi

[1] D. Arya, H. Maeda, S. K. Ghosh, D. Toshniwal, and Y. Sekimoto, "RDD2022: A multi-national image dataset for automatic road damage detection," arXiv:2209.08538, 2022. (Geoscience Data Journal, 2024.)
[2] D. Arya *et al.*, "Crowdsensing-based Road Damage Detection Challenge (CRDDC'2022)," in *Proc. IEEE Int. Conf. Big Data*, 2022, arXiv:2211.11362.
