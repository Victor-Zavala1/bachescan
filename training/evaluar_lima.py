"""Box-level evaluation on the reviewed Lima set (training/data/lima_mapillary, only images saved in etiquetar.py).

Lima has no validation split: each detector/mode uses the threshold chosen on val_calle (training/detector_v2/
evaluacion_calle.json), so Lima is a pure test. Reports P, R, F1, AP50 and the paired bootstrap of ΔF1 vs the v1
detector (the one installed before this work).

    python training/evaluar_lima.py --det det_m1024.pt:normal det_m1024.pt:wbf ...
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

from evaluar_mejoras import boot_diff, prf                           # noqa: E402
from inference.box_fusion import iou_matrix, merge_tiled, tile_windows, weighted_box_fusion   # noqa: E402

LIMA = os.path.join(ROOT, "data", "lima_mapillary")
V2 = os.path.join(ROOT, "detector_v2")


def load():
    items = []
    for f in sorted(os.listdir(os.path.join(LIMA, "images"))):
        lab = os.path.join(LIMA, "labels", os.path.splitext(f)[0] + ".txt")
        if not os.path.exists(lab):
            continue                                                  # sin revisar: no cuenta
        img = cv2.imread(os.path.join(LIMA, "images", f))
        h, w = img.shape[:2]
        g = [[(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]
             for x, y, bw, bh in (map(float, l.split()[1:5]) for l in open(lab).read().splitlines() if l.strip())]
        items.append((f, img, np.array(g, float).reshape(-1, 4)))
    return items


def detector(weights, mode):
    from ultralytics import YOLO
    m = YOLO(weights)
    imgsz = int(m.ckpt.get("train_args", {}).get("imgsz", 640))
    mrcnn = None
    if "wbf" in mode:
        from inference.model_registry import registry
        mrcnn = registry.get("maskrcnn")

    def run(img):
        def one(im, dx=0, dy=0):
            r = m.predict(im, conf=0.05, imgsz=imgsz, augment=mode.startswith("tta"), verbose=False)[0]
            return [(float(c), (b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy)) for b, c in
                    zip(r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy())]
        out = one(img)
        if mode == "recortes":
            h, w = img.shape[:2]
            for x1, y1, x2, y2 in tile_windows(w, h, imgsz if max(h, w) > imgsz else max(h, w) // 2 + 1):
                out += one(img[y1:y2, x1:x2], x1, y1)
            out = merge_tiled(out)
        if mrcnn is not None:
            out = weighted_box_fusion([out, [(s, b) for s, _, b in mrcnn._raw(img, 0.05)]])
        return out
    return run


def counts(items, dets, conf):
    c = []
    for (_, _, g), d in zip(items, dets):
        d = sorted([x for x in d if x[0] >= conf], key=lambda x: -x[0])
        ious = iou_matrix(np.array([b for _, b in d], float).reshape(-1, 4), g)
        used, tp = set(), 0
        for k in range(len(d)):
            j = next((j for j in np.argsort(-ious[k]) if j not in used and ious[k, j] >= 0.5), None) if len(g) else None
            if j is not None:
                used.add(j); tp += 1
        c.append((tp, len(d), len(g)))
    return np.array(c)


def ap50(items, dets):
    rows, ngt = [], sum(len(g) for *_, g in items)
    for i, ((_, _, g), d) in enumerate(zip(items, dets)):
        for s, b in d:
            rows.append((s, i, iou_matrix(np.array([b], float), g)[0] if len(g) else np.zeros(0)))
    rows.sort(key=lambda r: -r[0]); used = {}; tp = []
    for s, i, ious in rows:
        u = used.setdefault(i, set())
        j = next((j for j in np.argsort(-ious) if j not in u and ious[j] >= 0.5), None)
        tp.append(j is not None)
        if j is not None:
            u.add(j)
    if not rows or not ngt:
        return 0.0
    tp = np.array(tp); rec = np.cumsum(tp) / ngt; prec = np.cumsum(tp) / (np.arange(len(tp)) + 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    idx = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
    return float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", nargs="+", required=True, help="nombre:modo, p. ej. v1:normal m1024:wbf")
    a = ap.parse_args()
    calle = json.load(open(os.path.join(V2, "evaluacion_calle.json")))["resultados"]
    items = load()
    print(f"{len(items)} imágenes revisadas, {sum(len(g) for *_, g in items)} baches")
    res, cnt = {}, {}
    for spec in a.det:
        name, mode = spec.split(":")
        w = os.path.join(PROJECT, "models", "pothole_yolo11_det.pt") if name == "v1" else os.path.join(V2, f"det_{name}.pt")
        conf = calle[f"{name}|{mode}"]["val_calle"]["conf"]
        run = detector(w, mode)
        dets = [run(img) for _, img, _ in items]
        cnt[spec] = counts(items, dets, conf)
        p, r, f = prf(cnt[spec])
        res[spec] = {"conf": conf, "P": p, "R": r, "F1": f, "AP50": ap50(items, dets)}
        print(f"{spec:16s} conf={conf:.2f} P={p:.3f} R={r:.3f} F1={f:.3f} AP50={res[spec]['AP50']:.3f}", flush=True)
    ref = next((s for s in a.det if s.startswith("v1:")), None)
    if ref:
        for s in a.det:
            if s != ref:
                res[s]["f1_diff_vs_v1_ci95"] = boot_diff(cnt[ref], cnt[s])
                print(f"ΔF1 {s} vs {ref}: {res[s]['F1'] - res[ref]['F1']:+.3f} {res[s]['f1_diff_vs_v1_ci95']}")
    json.dump({"n_imagenes": len(items), "n_baches": int(sum(len(g) for *_, g in items)), "resultados": res},
              open(os.path.join(V2, "evaluacion_lima.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
