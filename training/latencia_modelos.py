"""Latencia por vista de los modelos del prototipo (Tabla 11 del paper), con el método de training/evaluate.py:
40 imágenes de prueba redimensionadas a 640 x 640, segmentación + rasterización de máscaras + medición geométrica.
GPU: mediana y P90 de las 40 tras 5 de calentamiento. CPU: mediana de 15 descartando las 3 primeras.

    python training/latencia_modelos.py RUTA/pothole_seg/images/test resultados/latencia.json [modelo,modelo,...]

Modelos: yolo11n, yolo11s, yolo11l, maskrcnn, yolosam y det_<modelo> (detector YOLO11m + ese modelo de máscaras).
"""
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import numpy as np
import torch

from inference.streetview_segmenter import StreetViewPotholeSegmenter, ViewGeometry
from inference.yolo_sam import YoloSamSegmenter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = os.path.join(ROOT, "models")
test_dir, out = sys.argv[1], sys.argv[2]
frames = [cv2.resize(cv2.imread(p), (640, 640)) for p in sorted(glob.glob(os.path.join(test_dir, "*")))[:40]]
g = ViewGeometry(width=640, height=640, fov=90, heading=0, pitch=-20, cam_lat=-12.056, cam_lon=-77.0845)


SEG = {"yolo11n": ("pothole_yolo11n_seg.pt", 0.35), "yolo11s": ("pothole_yolo11s_seg.pt", 0.35),
       "yolo11l": ("pothole_yolo11l_seg.pt", 0.30)}
MODELS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["yolo11n", "yolosam"]


def build(name, device):
    if name in SEG:
        return StreetViewPotholeSegmenter(weights=os.path.join(M, SEG[name][0]), conf=SEG[name][1], device=device)
    if name == "maskrcnn":
        return StreetViewPotholeSegmenter(weights=os.path.join(M, "pothole_mask_rcnn_v1.pt"), conf=0.80, device=device, kind="maskrcnn")
    if name.startswith("det_"):
        from inference.det_crop import DetectorCropSegmenter
        return DetectorCropSegmenter(os.path.join(M, "pothole_yolo11_det.pt"), build(name[4:], device), conf=0.20, iou=0.40,
                                     device=device, imgsz=1024)
    return YoloSamSegmenter(det_weights=os.path.join(M, "pothole_yolo11_det.pt"), sam_dir=os.path.join(M, "pothole_sam21_bplus"),
                            conf=0.20, iou=0.40, imgsz=1024, device=device)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


res = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "n_frames": len(frames)}
for name in MODELS:
    r = {}
    if torch.cuda.is_available():
        seg = build(name, "cuda:0")
        for f in frames[:5]:
            seg.segment(f, g)
        sync()
        ts, nd = [], []
        for f in frames:
            t0 = time.perf_counter(); s = seg.segment(f, g); sync()
            ts.append((time.perf_counter() - t0) * 1000); nd.append(len(s))
        r.update(gpu_ms_median=float(np.median(ts)), gpu_ms_p90=float(np.percentile(ts, 90)), dets_mean=float(np.mean(nd)))
        del seg; torch.cuda.empty_cache()
    seg = build(name, "cpu")
    tc = []
    for f in frames[:15]:
        t0 = time.perf_counter(); seg.segment(f, g); tc.append((time.perf_counter() - t0) * 1000)
    r.update(cpu_ms_median=float(np.median(tc[3:])), cpu_ms_p90=float(np.percentile(tc[3:], 90)))
    res[name] = r
    print(name, r, flush=True)
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
