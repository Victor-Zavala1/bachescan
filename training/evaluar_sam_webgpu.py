"""Evalúa los contornos de SAM 2.1 calculados en el navegador (WebGPU) frente a las máscaras reales y frente a PyTorch.

Entrada: el JSON que guarda web/eval_webgpu.html («Evaluar contornos») — por imagen de prueba, las cajas del detector
(confianza >= 0,05, NMS 0,40) y el polígono de SAM de cada una. Calcula:
  * métricas de máscara (P, R, F1 en la confianza del prototipo, AP50 y AP50:95), con el mismo emparejamiento por IoU de
    máscara >= 0,5 que training/evaluar_yolosam.py;
  * las mismas métricas con el modelo en PyTorch (YoloSamSegmenter, mismo detector, SAM, NMS 0,40 y 1 024 px);
  * acuerdo: cajas del navegador emparejadas con las de PyTorch (IoU de caja >= 0,9) y IoU entre sus máscaras;
  * latencias medianas del navegador.

    python training/evaluar_sam_webgpu.py --res eval_out/eval_webgpu_sam.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(ROOT)
sys.path.insert(0, PROJECT)
sys.path.insert(0, ROOT)
os.chdir(PROJECT)

from evaluar_mejoras import load_split                           # noqa: E402
from evaluar_yolosam import summary, DATA                         # noqa: E402
from inference.road_filter import detection_mask                  # noqa: E402

CONF = 0.20      # punto de operación del prototipo (model_registry / api/webgpu.py)
NMS_IOU = 0.40


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def poly_mask(poly_norm, box, w, h):
    m = np.zeros((h, w), np.uint8)
    if poly_norm:
        cv2.fillPoly(m, [np.round(np.array(poly_norm) * [w, h]).astype(np.int32)], 1)
    else:                                          # máscara vacía: la caja (como hace la interfaz)
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        m[y1:y2, x1:x2] = 1
    return m.astype(bool)


def mask_iou(a, b):
    return float((a & b).sum()) / max(1.0, float((a | b).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=os.path.join("eval_out", "eval_webgpu_sam.json"))
    ap.add_argument("--out", default=os.path.join("training", "detector_v2", "sam_webgpu.json"))
    a = ap.parse_args()
    res = json.load(open(a.res, encoding="utf8"))
    by_name = {i["name"]: i for i in res["images"]}
    items = load_split(os.path.join(DATA, "images", "test"), os.path.join(DATA, "labels", "test"))
    assert len(items) == len(by_name), f"{len(items)} imágenes de prueba, {len(by_name)} en el JSON"

    from inference.yolo_sam import YoloSamSegmenter
    seg = YoloSamSegmenter(os.path.join("models", "pothole_yolo11_det.pt"), os.path.join("models", "pothole_sam21_bplus"),
                           conf=0.05, iou=NMS_IOU, imgsz=1024)

    web_rows, pt_rows, agree, n_web, n_pt, matched = [], [], [], 0, 0, 0
    for f, img, gts in items:
        h, w = img.shape[:2]
        r = by_name[os.path.basename(f)]
        assert (r["width"], r["height"]) == (w, h)
        wm = [(d["score"], d["box"], poly_mask(d["polygon"], d["box"], w, h)) for d in r["dets"]]
        web_rows.append({"dets": [(s, [mask_iou(m, g) for g in gts]) for s, _, m in wm], "n_gt": len(gts)})
        pdets = seg.segment(img, None, conf=0.05)
        pm = [(d.confidence, [float(v) for v in d.bbox], detection_mask(d, w, h).astype(bool)) for d in pdets]
        pt_rows.append({"dets": [(s, [mask_iou(m, g) for g in gts]) for s, _, m in pm], "n_gt": len(gts)})
        # acuerdo, solo entre detecciones que el prototipo mostraría (confianza >= CONF)
        W_ = [x for x in wm if x[0] >= CONF]; P_ = [x for x in pm if x[0] >= CONF]
        n_web += len(W_); n_pt += len(P_)
        used = set()
        for s, b, m in W_:
            best, bj = 0.9, None
            for j, (_, pb, _) in enumerate(P_):
                v = box_iou(b, pb)
                if j not in used and v >= best:
                    best, bj = v, j
            if bj is not None:
                used.add(bj); matched += 1
                agree.append(mask_iou(m, P_[bj][2]))

    web, pt = summary(web_rows, CONF), summary(pt_rows, CONF)
    agree = np.array(agree)
    out = {
        "precision_modelo": res.get("precision"), "adapter": res.get("adapter"), "ort_version": res.get("ort_version"),
        "conf": CONF, "nms_iou": NMS_IOU, "n_imagenes": len(items),
        "navegador": web, "pytorch": pt,
        "acuerdo": {"detecciones_navegador": n_web, "detecciones_pytorch": n_pt, "emparejadas_iou_caja_0.9": matched,
                    "iou_mascara_media": float(agree.mean()) if len(agree) else None,
                    "iou_mascara_mediana": float(np.median(agree)) if len(agree) else None,
                    "fraccion_iou_mascara_0.9": float((agree >= 0.9).mean()) if len(agree) else None},
        "latencia_ms_mediana": res.get("median_ms"), "carga_ms": res.get("load_ms"),
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf8"), indent=1, default=float)
    fmt = lambda d: {k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()}
    print("navegador:", fmt(web)); print("pytorch:  ", fmt(pt)); print("acuerdo:  ", fmt(out["acuerdo"]))
    print("latencia (ms, mediana):", res.get("median_ms"), "· carga:", res.get("load_ms"))


if __name__ == "__main__":
    main()
