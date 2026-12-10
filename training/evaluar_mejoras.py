"""
Evaluates the precision improvements of the prototype on the clean split (grouped by source photo):

  * models: YOLO11n-seg, Mask R-CNN and their ensemble (inference/ensemble.py)
  * road filter (inference/road_filter.py): minimum road fraction of the ring around each detection

The road-filter threshold is chosen on VALIDATION (max F1 of YOLO11n-seg) and every configuration is reported on TEST.
Metrics use mask IoU >= 0.5: precision, recall, F1 at the model's operating threshold, AP50 (101-point), and a paired
bootstrap (by image, 2 000 resamples) for the F1 difference against YOLO11n-seg alone.

    python training/evaluar_mejoras.py                     # clean split (training/data/pothole_seg)
    python training/evaluar_mejoras.py --data data/feedback/test   # images corrected in the prototype (split "prueba")
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(ROOT)
sys.path.insert(0, PROJECT)
os.chdir(PROJECT)

from inference.model_registry import registry          # noqa: E402
from inference.road_filter import RoadFilter, ring_road_fraction, detection_mask   # noqa: E402

RING_THRESHOLDS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
MODELS = {"yolo11n": 0.35, "maskrcnn": 0.80, "ensemble": 0.50, "yolosam": 0.25}   # operating thresholds (validated)
LOW = {"yolo11n": 0.05, "maskrcnn": 0.05, "ensemble": 0.0, "yolosam": 0.05}         # candidates kept for AP


def load_split(images_dir, labels_dir):
    items = []
    for f in sorted(glob.glob(os.path.join(images_dir, "*"))):
        img = cv2.imread(f)
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = []
        lab = os.path.join(labels_dir, os.path.splitext(os.path.basename(f))[0] + ".txt")
        if os.path.exists(lab):
            for line in open(lab).read().splitlines():
                v = line.split()[1:]
                if len(v) >= 6:
                    m = np.zeros((h, w), np.uint8)
                    cv2.fillPoly(m, [(np.array(v, float).reshape(-1, 2) * [w, h]).round().astype(np.int32)], 1)
                    gts.append(m.astype(bool))
        items.append((f, img, gts))
    return items


def predict(items, road_filter):
    """Per image and model: list of (confidence, ring road fraction, IoU with each GT)."""
    out = {m: [] for m in MODELS}
    for f, img, gts in items:
        road = road_filter.road_mask(img)
        h, w = img.shape[:2]
        for m in MODELS:
            seg = registry.get(m)
            with registry.lock(m):
                dets = seg.segment(img, None, conf=LOW[m])
            rows = []
            for d in dets:
                dm = detection_mask(d, w, h)
                ious = [float((dm & g).sum()) / max(1.0, float((dm | g).sum())) for g in gts]
                rows.append((d.confidence, ring_road_fraction(dm, road), ious))
            out[m].append({"dets": rows, "n_gt": len(gts)})
    return out


def match(rows, n_gt, thr=0.5):
    """Greedy by confidence. Returns TP flags (same order as rows sorted by confidence) and confidences."""
    rows = sorted(rows, key=lambda r: -r[0])
    used, tp = set(), []
    for _, _, ious in rows:
        best, bj = thr, None
        for j, v in enumerate(ious):
            if j not in used and v >= best:
                best, bj = v, j
        tp.append(bj is not None)
        if bj is not None:
            used.add(bj)
    return [r[0] for r in rows], tp


def counts(per_img, conf, ring):
    c = []
    for im in per_img:
        rows = [r for r in im["dets"] if r[0] >= conf and r[1] >= ring]
        _, tp = match(rows, im["n_gt"])
        c.append((sum(tp), len(rows), im["n_gt"]))
    return np.array(c)


def prf(c):
    tp, npred, ngt = c.sum(0)
    p = tp / npred if npred else 0.0
    r = tp / ngt if ngt else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def ap50(per_img, ring):
    scores, tps, ngt = [], [], 0
    for im in per_img:
        rows = [r for r in im["dets"] if r[1] >= ring]
        s, tp = match(rows, im["n_gt"])
        scores += s; tps += tp; ngt += im["n_gt"]
    if not scores or not ngt:
        return 0.0
    o = np.argsort(-np.array(scores)); tp = np.array(tps)[o]
    rec = np.cumsum(tp) / ngt; prec = np.cumsum(tp) / (np.arange(len(tp)) + 1)
    for k in range(len(prec) - 2, -1, -1):
        prec[k] = max(prec[k], prec[k + 1])
    idx = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
    return float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx]))


def boot_diff(ca, cb, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(ca), len(ca))
        d.append(prf(cb[i])[2] - prf(ca[i])[2])
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join("training", "data", "pothole_seg"),
                    help="folder with images/<split> and labels/<split>, or a feedback split folder with images/ and labels/")
    ap.add_argument("--out", default=os.path.join("training", "mejoras_precision.json"))
    args = ap.parse_args()
    rf = RoadFilter()
    t0 = time.time()
    if os.path.isdir(os.path.join(args.data, "images", "test")):
        val = predict(load_split(os.path.join(args.data, "images", "val"), os.path.join(args.data, "labels", "val")), rf)
        test_items = load_split(os.path.join(args.data, "images", "test"), os.path.join(args.data, "labels", "test"))
    else:
        val, test_items = None, load_split(os.path.join(args.data, "images"), os.path.join(args.data, "labels"))
    test = predict(test_items, rf)

    # 1) road-filter threshold chosen on validation (YOLO11n-seg at its operating point)
    choice = {"ring_threshold": 0.3, "chosen_on": "default (no validation split)"}
    if val is not None:
        curve = [{"ring": t, **dict(zip(("P", "R", "F1"), prf(counts(val["yolo11n"], MODELS["yolo11n"], t))))} for t in RING_THRESHOLDS]
        best = max(curve, key=lambda c: (round(c["F1"], 4), -c["ring"]))
        choice = {"ring_threshold": best["ring"], "chosen_on": "validation", "validation_curve": curve}
    t_ring = choice["ring_threshold"]

    # 2) every configuration on test
    base = counts(test["yolo11n"], MODELS["yolo11n"], 0.0)
    rows = []
    for m, thr in MODELS.items():
        for ring in sorted({0.0, t_ring, 0.3}):     # 0.3 = umbral por defecto del prototipo, reportado aunque no se elija
            c = counts(test[m], thr, ring)
            p, r, f = prf(c)
            rows.append({"model": m, "road_filter": ring > 0, "ring_threshold": ring, "precision": p, "recall": r, "f1": f,
                         "ap50": ap50(test[m], ring), "tp_pred_gt": [int(x) for x in c.sum(0)],
                         "f1_diff_vs_yolo11n_ci95": None if (m == "yolo11n" and ring == 0) else boot_diff(base, c)})
    res = {"data": args.data, "n_test_images": len(test_items), "n_test_potholes": int(sum(len(g) for _, _, g in test_items)),
           "road_filter": choice, "results": rows, "seconds": round(time.time() - t0, 1)}
    json.dump(res, open(args.out, "w"), indent=1)
    print(f"Umbral del filtro de calzada: {t_ring} ({choice['chosen_on']})")
    print(f"{'configuración':38s} {'P':>6} {'R':>6} {'F1':>6} {'AP50':>6}  ΔF1 vs YOLO11n [IC 95 %]")
    for r in rows:
        name = r["model"] + (f" + filtro de calzada ({r['ring_threshold']})" if r["road_filter"] else "")
        ci = r["f1_diff_vs_yolo11n_ci95"]
        d = "" if ci is None else f"{r['f1'] - rows[0]['f1']:+.3f} [{ci[0]:+.3f}; {ci[1]:+.3f}]"
        print(f"{name:38s} {r['precision']:6.3f} {r['recall']:6.3f} {r['f1']:6.3f} {r['ap50']:6.3f}  {d}")
    print("Guardado en", args.out)


if __name__ == "__main__":
    main()
