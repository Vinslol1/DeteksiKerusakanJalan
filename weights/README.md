# Bobot model

| File | Model | Keterangan |
|---|---|---|
| `best.pt` | YOLO11s (model utama) | Run `main_yolo11s`, 50/50 epoch, best epoch dipilih dari validation. Ambang confidence 0,32. |
| `baseline_yolov8n_best.pt` | YOLOv8n (baseline) | Run `baseline_yolov8n`, dihentikan pada epoch 33 dari 100. Ambang confidence 0,24. |

`best.onnx` (format untuk demo) **tidak** disimpan di repo. File itu dibuat otomatis oleh workflow
`.github/workflows/export-onnx.yml` dari `best.pt` lalu diunggah ke
[Release v1.0](../../releases/tag/v1.0). Aplikasi Streamlit mengunduhnya dari sana saat pertama kali dijalankan.

Contoh pemakaian bobot PyTorch:

```python
from ultralytics import YOLO
model = YOLO("weights/best.pt")
model.predict("examples/India_006433.jpg", conf=0.32, iou=0.7, save=True)
```
