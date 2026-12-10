"""
Evaluates the two-stage YOLO11 (boxes) + SAM 2.1 (masks) segmenter against the prototype models, on the clean split.

Protocol (everything that is chosen, is chosen on VALIDATION; TEST is used once):
  1. detector variant (training/yolosam/det_*.pt) with the fine-tuned SAM -> best mask AP50:95 on val
  2. operating threshold of that variant -> best mask F1 on val
  3. test: P, R, F1 at the threshold, mask AP50 and AP50:95, and paired bootstrap of the F1 difference against
     YOLO11n-seg, Mask R-CNN and the ensemble (all at their validated thresholds). Matching uses mask IoU.

    python training/evaluar_yolosam.py
"""
import glob
import json
import os
import shutil
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(ROOT)
sys.path.insert(0, PROJECT)
sys.path.insert(0, ROOT)
os.chdir(PROJECT)

from evaluar_mejoras import load_split, prf, boot_diff          # noqa: E402
from inference.model_registry import registry                 # noqa: E402
from inference.yolo_sam import YoloSamSegmenter                 # noqa: E402
from inference.road_filter import detection_mask                # noqa: E402

DATA = os.path.join("training", "data", "pothole_seg")
SAM_DIR = os.path.join("training", "yolosam", "sam_ajustado")
BASELINES = {"yolo11n": 0.35, "maskrcnn": 0.80, "ensemble": 0.50}
LOW = 0.05
IOUS = np.arange(0.5, 0.96, 0.05)


def run(seg, items, lock=None):
    """Per image: list of (confidence, [IoU with each GT]) and the number of GT, plus mean ms per image."""
    out, t = [], 0.0
    for _, img, gts in items:
        t0 = time.perf_counter()
        if lock:
            with lock:
                dets = seg.segment(img, None, conf=LOW)
        else:
            dets = seg.segment(img, None, conf=LOW)
        t += time.perf_counter() - t0
        rows = []
        for d in dets:
            m = detection_mask(d, img.shape[1], img.shape[0]).astype(bool)
            rows.append((d.confidence, [float((m & g).sum()) / max(1.0, float((m | g).sum())) for g in gts]))
        out.append({"dets": rows, "n_gt": len(gts)})
    return out, 1000 * t / max(1, len(items))


def match(rows, thr):
    rows = sorted(rows, key=lambda r: -r[0])
    used, tp = set(), []
    for _, ious in rows:
        best, bj = thr, None
        for j, v in enumerate(ious):
            if j not in used and v >= best:
                best, bj = v, j
        tp.append(bj is not None)
        if bj is not None:
            used.add(bj)
    return [r[0] for r in rows], tp


def ap(per_img, thr):
    scores, tps, ngt = [], [], 0
    for im in per_img:
        s, tp = match(im["dets"], thr)
        scores += s; tps += tp; ngt += im["n_gt"]
    if not scores or not ngt:
        return 0.0
    o = np.argsort(-np.array(scores)); tp = np.array(tps)[o]
    rec = np.cumsum(tp) / ngt; prec = np.cumsum(tp) / (np.arange(len(tp)) + 1)
    for k in range(len(prec) - 2, -1, -1):
        prec[k] = max(prec[k], prec[k + 1])
    idx = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
    return float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx]))


def counts(per_img, conf):
    c = []
    for im in per_img:
        rows = [r for r in im["dets"] if r[0] >= conf]
        _, tp = match(rows, 0.5)
        c.append((sum(tp), len(rows), im["n_gt"]))
    return np.array(c)


def summary(per_img, conf):
    p, r, f = prf(counts(per_img, conf))
    return {"conf": conf, "precision": p, "recall": r, "f1": f, "ap50": ap(per_img, 0.5),
            "ap50_95": float(np.mean([ap(per_img, t) for t in IOUS]))}


def main():
    val = load_split(os.path.join(DATA, "images", "val"), os.path.join(DATA, "labels", "val"))
    test = load_split(os.path.join(DATA, "images", "test"), os.path.join(DATA, "labels", "test"))
    variants = sorted(glob.glob(os.path.join(ROOT, "yolosam", "det_*.pt")))
    assert variants, "faltan training/yolosam/det_*.pt (python -m modal run training/modal_yolo_sam.py::descargar)"

    # 1) variante del detector, en val
    sel = []
    for w in variants:
        seg = YoloSamSegmenter(w, SAM_DIR, conf=LOW)
        pv, ms = run(seg, val)
        grid = [summary(pv, c) for c in np.round(np.arange(0.05, 0.91, 0.05), 2)]
        best = max(grid, key=lambda g: (round(g["f1"], 4), g["conf"]))
        sel.append({"variant": os.path.basename(w), "val_ap50_95": best["ap50_95"], "val_ap50": best["ap50"],
                    "val_best_f1": best["f1"], "conf": best["conf"], "ms_per_image": round(ms, 1), "seg": seg})
        print(f"{os.path.basename(w):28s} val AP50:95={best['ap50_95']:.3f} AP50={best['ap50']:.3f} "
              f"F1={best['f1']:.3f} @ {best['conf']}  ({ms:.0f} ms/img)")
    win = max(sel, key=lambda s: s["val_ap50_95"])

    # 2) prueba
    res = {}
    pt, ms = run(win["seg"], test)
    res["yolosam"] = {**summary(pt, win["conf"]), "ms_per_image": round(ms, 1)}
    cnt = {"yolosam": counts(pt, win["conf"])}
    for m, thr in BASELINES.items():
        p, ms = run(registry.get(m), test, registry.lock(m))
        res[m] = {**summary(p, thr), "ms_per_image": round(ms, 1)}
        cnt[m] = counts(p, thr)
    for m in BASELINES:
        res["yolosam"][f"f1_diff_vs_{m}_ci95"] = boot_diff(cnt[m], cnt["yolosam"])

    out = {"n_val": len(val), "n_test": len(test), "n_test_potholes": int(sum(len(g) for *_, g in test)),
           "selection_on_val": [{k: v for k, v in s.items() if k != "seg"} for s in sel],
           "chosen": {"variant": win["variant"], "conf": win["conf"]}, "test": res}
    json.dump(out, open(os.path.join(ROOT, "yolosam", "evaluacion.json"), "w"), indent=1)
    print(f"\nElegido en val: {win['variant']} con umbral {win['conf']}\n")
    print(f"{'modelo':10s} {'P':>6} {'R':>6} {'F1':>6} {'AP50':>6} {'AP50:95':>8} {'ms':>6}")
    for m, r in res.items():
        print(f"{m:10s} {r['precision']:6.3f} {r['recall']:6.3f} {r['f1']:6.3f} {r['ap50']:6.3f} {r['ap50_95']:8.3f} {r['ms_per_image']:6.1f}")
    for m in BASELINES:
        ci = res["yolosam"][f"f1_diff_vs_{m}_ci95"]
        print(f"ΔF1 YOLO+SAM vs {m}: {res['yolosam']['f1'] - res[m]['f1']:+.3f} [{ci[0]:+.3f}; {ci[1]:+.3f}]")

    # 3) instala el elegido en models/ para el prototipo
    shutil.copy(os.path.join(ROOT, "yolosam", win["variant"]), os.path.join("models", "pothole_yolo11_det.pt"))
    dst = os.path.join("models", "pothole_sam21_bplus")
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(SAM_DIR, dst)
    print("Instalado en models/: pothole_yolo11_det.pt y pothole_sam21_bplus/")


if __name__ == "__main__":
    main()
