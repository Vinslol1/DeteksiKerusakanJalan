"""Inferensi YOLO (ONNX) tanpa PyTorch: letterbox -> onnxruntime -> NMS per kelas.

Meniru pra/pasca-proses Ultralytics (letterbox 640, warna padding 114, NMS per kelas,
max_det 300) sehingga hasilnya setara dengan model.predict() pada bobot yang sama.
"""
import ast
import time

import numpy as np
import onnxruntime as ort
from PIL import Image


class Detector:
    def __init__(self, onnx_path: str):
        self.sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.imgsz = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 640
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.names = ast.literal_eval(meta["names"]) if "names" in meta else {}

    def _letterbox(self, img: np.ndarray):
        h, w = img.shape[:2]
        r = min(self.imgsz / h, self.imgsz / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        dw, dh = (self.imgsz - nw) / 2, (self.imgsz - nh) / 2
        if (nw, nh) != (w, h):
            img = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        out = np.full((nh + top + bottom, nw + left + right, 3), 114, dtype=np.uint8)
        out[top:top + nh, left:left + nw] = img
        return out, r, left, top

    @staticmethod
    def _nms(boxes, scores, iou):
        order = scores.argsort()[::-1]
        keep = []
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        while order.size:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
            yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
            xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
            yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
            inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
            ov = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
            order = order[1:][ov <= iou]
        return np.array(keep, dtype=int)

    def __call__(self, image: Image.Image, conf: float = 0.25, iou: float = 0.7, max_det: int = 300):
        """Kembalikan (daftar deteksi, waktu ms). Deteksi = dict(x1, y1, x2, y2, score, cls, name)."""
        t0 = time.perf_counter()
        img = np.asarray(image.convert("RGB"))
        h0, w0 = img.shape[:2]
        lb, r, padx, pady = self._letterbox(img)
        x = lb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        pred = self.sess.run(None, {self.input_name: x})[0][0].T  # (N, 4 + nc)
        scores_all = pred[:, 4:]
        cls = scores_all.argmax(1)
        scores = scores_all[np.arange(len(cls)), cls]
        m = scores > conf
        pred, cls, scores = pred[m], cls[m], scores[m]
        if not len(scores):
            return [], (time.perf_counter() - t0) * 1000
        if len(scores) > 30000:
            top = scores.argsort()[::-1][:30000]
            pred, cls, scores = pred[top], cls[top], scores[top]
        cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        keep = self._nms(boxes + cls[:, None] * 7680.0, scores, iou)[:max_det]
        boxes, cls, scores = boxes[keep], cls[keep], scores[keep]
        boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - padx) / r).clip(0, w0)
        boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - pady) / r).clip(0, h0)
        dets = [dict(x1=float(b[0]), y1=float(b[1]), x2=float(b[2]), y2=float(b[3]), score=float(s),
                     cls=int(c), name=self.names.get(int(c), str(int(c)))) for b, s, c in zip(boxes, scores, cls)]
        return dets, (time.perf_counter() - t0) * 1000
