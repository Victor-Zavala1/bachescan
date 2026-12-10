"""Inference-time options of the YOLO + SAM model, without retraining (local, RTX 3060).

Variants: base | TTA (flips + scales) | WBF with Mask R-CNN boxes | TTA + WBF | tiles (SAHI-style). The operating
threshold of each variant is chosen on VALIDATION (best mask F1); the variant is chosen on validation AP50:95 and
F1; TEST is reported once for all of them, with paired bootstrap of ΔF1 against the base model.

    python training/evaluar_inferencia.py [--det models/pothole_yolo11_det.pt] [--out training/detector_v2/inferencia_local.json]
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(ROOT)
sys.path.insert(0, PROJECT)
sys.path.insert(0, ROOT)
os.chdir(PROJECT)

from evaluar_mejoras import load_split, boot_diff                  # noqa: E402
from evaluar_yolosam import run, summary, counts, DATA              # noqa: E402
from inference.model_registry import registry                     # noqa: E402
from inference.yolo_sam import YoloSamSegmenter                    # noqa: E402

SAM = os.path.join("models", "pothole_sam21_bplus")
GRID = np.round(np.arange(0.05, 0.91, 0.05), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default=os.path.join("models", "pothole_yolo11_det.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default=os.path.join("training", "detector_v2", "inferencia_local.json"))
    a = ap.parse_args()

    val = load_split(os.path.join(DATA, "images", "val"), os.path.join(DATA, "labels", "val"))
    test = load_split(os.path.join(DATA, "images", "test"), os.path.join(DATA, "labels", "test"))
    mrcnn = registry.get("maskrcnn")
    variants = {
        "base": dict(),
        "tta": dict(tta=True),
        "wbf_maskrcnn": dict(extra=mrcnn),
        "tta_wbf_maskrcnn": dict(tta=True, extra=mrcnn),
        "tiles": dict(tile=a.imgsz),
    }
    res, cnt = {}, {}
    for name, kw in variants.items():
        seg = YoloSamSegmenter(a.det, SAM, conf=0.05, imgsz=a.imgsz, **kw)
        pv, _ = run(seg, val)
        best = max((summary(pv, c) for c in GRID), key=lambda g: (round(g["f1"], 4), g["conf"]))
        pt, ms = run(seg, test)
        t = summary(pt, best["conf"])
        cnt[name] = counts(pt, best["conf"])
        res[name] = {"val": best, "test": t, "ms_per_image": round(ms, 1)}
        print(f"{name:18s} val F1={best['f1']:.3f} AP50:95={best['ap50_95']:.3f} @ {best['conf']} | "
              f"test P={t['precision']:.3f} R={t['recall']:.3f} F1={t['f1']:.3f} AP50={t['ap50']:.3f} "
              f"AP50:95={t['ap50_95']:.3f} | {ms:.0f} ms", flush=True)
    for name in variants:
        if name != "base":
            res[name]["test"]["f1_diff_vs_base_ci95"] = boot_diff(cnt["base"], cnt[name])
    win = max(res, key=lambda n: (round(res[n]["val"]["f1"], 3), res[n]["val"]["ap50_95"]))
    out = {"detector": a.det, "imgsz": a.imgsz, "elegida_en_val": win, "variantes": res}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("Elegida en val:", win)


if __name__ == "__main__":
    main()
