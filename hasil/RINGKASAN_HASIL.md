# Ringkasan hasil eksperimen (angka asli)

Sumber: `eval/test_summary.csv`, `eval/test_per_class.csv`, `eval/eval_test_*.json`, `val_summary.csv`, `../07_Dataset_Dokumentasi/dataset_summary.json`.

## Dataset setelah split dan pembuangan near-duplicate
| Split | Citra | Background | D00 | D10 | D20 | D40 |
|---|---|---|---|---|---|---|
| Train | 6.683 | 3.108 | 2.932 | 812 | 1.852 | 2.345 |
| Validation | 1.187 | 563 | 503 | 142 | 332 | 404 |
| Test | 1.180 | 583 | 470 | 162 | 279 | 403 |
| Total | 9.050 | 4.254 | 3.905 | 1.116 | 2.463 | 3.152 |

3.552 pasangan near-duplicate lintas split, 633 citra val/test dibuang. Label dibuang: D44 1.062, Repair 277, D01 179, D43 57, D11 45, D50 28, D0w0 1.

## Test set (ambang confidence dipilih di validation)
| Model | Epoch | Ambang | P | R | F1 | mAP@0.5 | mAP@0.5:0.95 | ms/citra (T4) | Parameter |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv8n | 33/100 (best 32) | 0,24 | 0,587 | 0,451 | 0,510 | 0,542 | 0,276 | 4,0 | 3.138.732 |
| YOLO11s | 50/50 (best 50) | 0,32 | 0,689 | 0,579 | 0,629 | 0,676 | 0,384 | 9,1 | 9.429.340 |

AP@0.5 per kelas YOLO11s (YOLOv8n): D00 0,697 (0,532) · D10 0,820 (0,680) · D20 0,722 (0,628) · D40 0,465 (0,330).

## Kesalahan YOLO11s pada test
FN 532 (D40 251) + 21 FN karena salah kelas; FP lokalisasi 140, FP background 131, FP deteksi ganda 48, FP salah kelas 25.

Catatan: baseline hanya 33 dari 100 epoch, jadi selisih model bukan murni efek arsitektur.

Gambar: `gambar/` (versi Indonesia) dan `gambar/en/` (versi Inggris untuk artikel); galeri: `gambar/galeri_test/`.
