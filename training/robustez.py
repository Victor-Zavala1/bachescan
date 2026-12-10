"""
Experimentos de robustez que complementan el entrenamiento (Sección 5 del paper):

  cv         Validación cruzada de 5 particiones agrupada por fotografía de origen (YOLO11n-seg).
  analisis   Sobre la partición de prueba del modelo final: línea base clásica, curva precisión–exhaustividad
             según el umbral de confianza, intervalos de confianza bootstrap y desempeño por tamaño del bache.
  geometria  Error de la estimación de diámetro y distancia según distancia, cabeceo y altura de cámara.

Uso (desde pothole-mapping-pipeline):  python training/robustez.py cv | analisis | geometria
"""
from __future__ import annotations

import glob
import json
import math
import os
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import bachescan_train as B  # noqa: E402

K = 5
CV_DIR = os.path.join(ROOT, "data", "cv")
OUT_JSON = os.path.join(ROOT, "robustez.json")
FINAL_RUN = "yolo11n-seg-pothole"
CONF_OPERACION = 0.35


def _save(key: str, value) -> None:
    data = json.load(open(OUT_JSON, encoding="utf-8")) if os.path.exists(OUT_JSON) else {}
    data[key] = value
    json.dump(data, open(OUT_JSON, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


# ----------------------------------------------------------------------------- 1. validación cruzada
def cross_validation(epochs: int = 80) -> dict:
    """K particiones por fotografía de origen: en la ronda k se prueba en el pliegue k, se valida en el k+1 y se entrena con el resto."""
    items = B.load_raw()
    sources = sorted({it["source"] for it in items})
    random.Random(B.SEED).shuffle(sources)
    fold = {s: i % K for i, s in enumerate(sources)}
    results = []
    for k in range(K):
        run = f"cv{k}-yolo11n-seg"
        data_dir = os.path.join(CV_DIR, f"fold{k}")
        split_of = lambda it, k=k: "test" if fold[it["source"]] == k else "val" if fold[it["source"]] == (k + 1) % K else "train"
        if not os.path.exists(B.best_weights(run)):
            stats = B._write_yolo(items, split_of, data_dir)
            print(f"[cv] pliegue {k}: {stats['images']}", flush=True)
            B.train(run, "yolo11n-seg.pt", data_dir=data_dir, epochs=epochs, plots=False)
        elif not os.path.exists(os.path.join(data_dir, "pothole_seg.yaml")):
            B._write_yolo(items, split_of, data_dir)
        m = B.evaluate(run, data_dir, "test")
        m["fold"] = k
        m["n_test_images"] = len(os.listdir(os.path.join(data_dir, "images", "test")))
        results.append(m)
        _save("cv_folds", results)
        print(f"[cv] pliegue {k}: mAP50 máscara = {m['mask_map50']:.3f}", flush=True)
    keys = ["box_map50", "box_map", "mask_p", "mask_r", "mask_f1", "mask_map50", "mask_map"]
    summary = {key: {"media": float(np.mean([r[key] for r in results])), "desv": float(np.std([r[key] for r in results], ddof=1)),
                     "min": float(min(r[key] for r in results)), "max": float(max(r[key] for r in results))} for key in keys}
    _save("cv_resumen", summary)
    return summary


# ----------------------------------------------------------------------------- 2. análisis sobre la partición de prueba
def _load_gt(label_path: str, w: int, h: int):
    import cv2
    masks = []
    if os.path.exists(label_path):
        for line in open(label_path).read().splitlines():
            pts = (np.array(line.split()[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [pts], 1)
            masks.append(m.astype(bool))
    return masks


def _poly_mask(poly, w, h):
    import cv2
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.array(poly, np.int32)], 1)
    return m.astype(bool)


def _match(preds, gts, iou_thr: float = 0.5):
    """Empareja predicciones (ordenadas por confianza) con anotaciones por IoU de máscara. Devuelve (tp por predicción, gt detectados)."""
    order = np.argsort([-p[0] for p in preds])
    used = [False] * len(gts)
    tp = np.zeros(len(preds), bool)
    for i in order:
        best, bj = 0.0, -1
        for j, g in enumerate(gts):
            if used[j]:
                continue
            inter = np.logical_and(preds[i][1], g).sum()
            if inter == 0:
                continue
            iou = inter / np.logical_or(preds[i][1], g).sum()
            if iou > best:
                best, bj = iou, j
        if best >= iou_thr:
            tp[i] = True
            used[bj] = True
    return tp, used


def _prf(tp: int, n_pred: int, n_gt: int):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gt if n_gt else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def test_analysis(n_boot: int = 2000) -> dict:
    import cv2
    from inference.streetview_segmenter import StreetViewPotholeSegmenter
    from inference.detector import YOLOv11Detector
    from inference.roi_filter import AsphaltROIFilter

    seg = StreetViewPotholeSegmenter(weights=B.best_weights(FINAL_RUN), conf=0.05)
    classic = YOLOv11Detector.__new__(YOLOv11Detector)          # solo se usa su detector clásico por contornos
    roi = AsphaltROIFilter()
    files = sorted(glob.glob(os.path.join(B.DATA_CLEAN, "images", "test", "*")))
    per_image = []
    for f in files:
        img = cv2.imread(f)
        h, w = img.shape[:2]
        gts = _load_gt(os.path.join(B.DATA_CLEAN, "labels", "test", os.path.splitext(os.path.basename(f))[0] + ".txt"), w, h)
        preds = [(s.confidence, _poly_mask(s.polygon, w, h)) for s in seg.segment(img, conf=0.05)]
        mask, _ = roi.segment_asphalt(img)
        base = [(d.confidence, _poly_mask(d.polygon_pixels, w, h))
                for d in classic._detect_depressions_cv(cv2.bitwise_and(img, img, mask=mask), mask)]
        per_image.append({"gts": gts, "preds": preds, "base": base, "area": w * h})

    # curva según umbral de confianza
    thresholds = [round(t, 2) for t in np.arange(0.05, 0.96, 0.05)]
    curve = []
    for t in thresholds:
        tp = n_pred = n_gt = 0
        for im in per_image:
            ps = [p for p in im["preds"] if p[0] >= t]
            m, _ = _match(ps, im["gts"])
            tp += int(m.sum()); n_pred += len(ps); n_gt += len(im["gts"])
        p, r, f1 = _prf(tp, n_pred, n_gt)
        curve.append({"conf": t, "precision": p, "recall": r, "f1": f1})
    best = max(curve, key=lambda c: c["f1"])

    # punto de operación: modelo vs línea base clásica, con IC bootstrap por imagen
    def counts(key, thr):
        rows = []
        for im in per_image:
            ps = [p for p in im[key] if p[0] >= thr]
            m, used = _match(ps, im["gts"])
            rows.append((int(m.sum()), len(ps), len(im["gts"])))
        return np.array(rows)

    def with_ci(rows):
        p, r, f1 = _prf(*rows.sum(0))
        rng = np.random.default_rng(0)
        boots = np.array([_prf(*rows[rng.integers(0, len(rows), len(rows))].sum(0)) for _ in range(n_boot)])
        lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
        return {"precision": p, "recall": r, "f1": f1, "ic95": {"precision": [lo[0], hi[0]], "recall": [lo[1], hi[1]], "f1": [lo[2], hi[2]]}}

    model_rows, base_rows = counts("preds", CONF_OPERACION), counts("base", 0.0)
    operating = {"modelo_yolo11n_seg": with_ci(model_rows), "linea_base_clasica": with_ci(base_rows),
                 "n_imagenes": len(per_image), "n_baches": int(model_rows[:, 2].sum()), "n_bootstrap": n_boot}

    # exhaustividad por tamaño relativo del bache (terciles del área anotada / área de la imagen)
    rel, hit = [], []
    for im in per_image:
        ps = [p for p in im["preds"] if p[0] >= CONF_OPERACION]
        _, used = _match(ps, im["gts"])
        for g, u in zip(im["gts"], used):
            rel.append(g.sum() / im["area"]); hit.append(u)
    rel, hit = np.array(rel), np.array(hit)
    q1, q2 = np.percentile(rel, [33.33, 66.67])
    by_size = []
    for name, sel in [("pequeños", rel <= q1), ("medianos", (rel > q1) & (rel <= q2)), ("grandes", rel > q2)]:
        by_size.append({"grupo": name, "n": int(sel.sum()), "area_relativa_pct": [float(100 * rel[sel].min()), float(100 * rel[sel].max())],
                        "recall": float(hit[sel].mean())})
    out = {"curva_confianza": curve, "mejor_umbral_f1": best, "punto_operacion": operating, "por_tamano": by_size,
           "area_relativa_mediana_pct": float(100 * np.median(rel))}
    _save("analisis_prueba", out)
    return out


# ----------------------------------------------------------------------------- 3. sensibilidad geométrica
def coverage_mask(pts, size: int = 640, ss: int = 8) -> np.ndarray:
    """Máscara sin sesgo de borde: se dibuja el polígono a 8× de resolución y un píxel pertenece a la máscara si
    el polígono cubre al menos la mitad de su superficie (como haría un segmentador ideal). El píxel i abarca [i-0.5, i+0.5)."""
    import cv2
    hi = np.zeros((size * ss, size * ss), np.uint8)
    cv2.fillPoly(hi, [np.round((np.asarray(pts, float) + 0.5) * ss - 0.5).astype(np.int32)], 255)
    cov = cv2.resize(hi, (size, size), interpolation=cv2.INTER_AREA)
    return (cov >= 128).astype(np.uint8)


def geometry_sensitivity() -> dict:
    import cv2
    from inference.streetview_segmenter import ViewGeometry, pixel_to_ground, mask_ground_area_m2

    def project(F, X, g, a):
        zc = F * math.cos(a) + g.cam_height_m * math.sin(a)
        yc = -F * math.sin(a) + g.cam_height_m * math.cos(a)
        return g.width / 2 + g.fx * X / zc, g.height / 2 + g.fy * yc / zc

    def estimate(diam, dist, pitch, fov=90.0, h_true=2.5, h_assumed=2.5):
        g_true = ViewGeometry(width=640, height=640, fov=fov, heading=0, pitch=pitch, cam_height_m=h_true)
        a = math.radians(-pitch)
        pts = [project(dist + diam / 2 * math.cos(t), diam / 2 * math.sin(t), g_true, a) for t in np.linspace(0, 2 * math.pi, 180)]
        if any(not (0 <= x < 640 and 0 <= y < 640) for x, y in pts):
            return None
        mask = coverage_mask(pts)
        if mask.sum() < 4:
            return None
        g = ViewGeometry(width=640, height=640, fov=fov, heading=0, pitch=pitch, cam_height_m=h_assumed)
        area = mask_ground_area_m2(mask, g)
        ys, xs = np.nonzero(mask)
        ground = pixel_to_ground(xs.mean(), np.median(ys), g)
        if not area or ground is None:
            return None
        return {"pixeles": int(mask.sum()), "diam_est": 2 * math.sqrt(area / math.pi), "dist_est": math.hypot(*ground)}

    grid = []
    for pitch in (-10, -20, -30, -45):
        for dist in (3, 5, 7, 10, 15, 20):
            for diam in (0.3, 0.6, 1.0):
                e = estimate(diam, dist, pitch)
                if e:
                    grid.append({"pitch": pitch, "dist": dist, "diam": diam, "pixeles": e["pixeles"],
                                 "err_diam_pct": 100 * (e["diam_est"] - diam) / diam, "err_dist_pct": 100 * (e["dist_est"] - dist) / dist})
    zoom = []
    for fov in (90, 45, 22.5):
        e = estimate(0.6, 10, -20, fov=fov)
        if e:
            zoom.append({"fov": fov, "pixeles": e["pixeles"], "err_diam_pct": 100 * (e["diam_est"] - 0.6) / 0.6})
    height = []
    for h_assumed in (2.0, 2.25, 2.5, 2.75, 3.0):
        e = estimate(0.6, 7, -20, h_assumed=h_assumed)
        height.append({"h_supuesta": h_assumed, "err_diam_pct": 100 * (e["diam_est"] - 0.6) / 0.6, "err_dist_pct": 100 * (e["dist_est"] - 7) / 7})
    out = {"rejilla": grid, "zoom": zoom, "altura_camara": height}
    _save("geometria", out)
    return out


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "analisis"
    if step == "cv":
        print(json.dumps(cross_validation(), indent=1))
    elif step == "analisis":
        r = test_analysis()
        print(json.dumps({k: r[k] for k in ("mejor_umbral_f1", "punto_operacion", "por_tamano")}, indent=1, ensure_ascii=False))
    elif step == "geometria":
        r = geometry_sensitivity()
        print(json.dumps({"zoom": r["zoom"], "altura_camara": r["altura_camara"]}, indent=1))
