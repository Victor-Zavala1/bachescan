"""NMS IoU sweep for the browser (WebGPU) detector, and parity with PyTorch.

Input: the pre-NMS candidates saved by /app/eval_webgpu.html (server started with WEBGPU_EVAL_DIR pointing to
training/data/pothole_seg). For each NMS IoU the confidence threshold is chosen on VALIDATION (best box F1); the NMS IoU
is chosen on validation; TEST is reported once, with paired bootstrap of ΔF1 against IoU 0.5 (server default) and 0.7
(Ultralytics default). Parity: the same images through Ultralytics/PyTorch (RTX 3060) at the chosen IoU.

    python training/evaluar_nms_webgpu.py [--res data/eval_webgpu.json]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(ROOT)
sys.path.insert(0, ROOT)
os.chdir(PROJECT)

import nms_sweep as S                                                  # noqa: E402

DATA = os.path.join(ROOT, "data", "pothole_seg")
DET = os.path.join(ROOT, "detector_v2", "det_m1024.pt")
OUT = os.path.join(ROOT, "detector_v2", "nms_webgpu.json")


def gt_boxes(split, name, w, h):
    lab = os.path.join(DATA, "labels", split, os.path.splitext(name)[0] + ".txt")
    out = []
    if os.path.exists(lab):
        for l in open(lab).read().splitlines():
            v = l.split()
            if len(v) >= 7:
                xy = np.array(v[1:], float).reshape(-1, 2) * [w, h]
                out.append([xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max()])
    return np.array(out, float).reshape(-1, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=os.path.join("data", "eval_webgpu.json"))
    a = ap.parse_args()
    R = json.load(open(a.res))
    imgs = {"val": [], "test": []}
    for im in R["images"]:
        c = np.array(im["cands"], float).reshape(-1, 5)
        imgs[im["split"]].append({"name": im["name"], "boxes": c[:, :4], "scores": c[:, 4],
                                  "gt": gt_boxes(im["split"], im["name"], im["width"], im["height"])})
    val, test = imgs["val"], imgs["test"]
    print(f"WebGPU: {len(val)} val + {len(test)} test · {R['adapter']} · ORT {R['ort_version']} · mediana {R['median_ms']}")

    rows = S.sweep(val, test)
    print(f"\n{'IoU NMS':>7} | {'conf':>4} {'F1 val':>6} {'AP50:95 val':>11} | {'P':>5} {'R':>5} {'F1 test':>7} {'AP50':>5} {'AP50:95':>7} {'cajas/img':>9}")
    for r in rows:
        v, t = r["val"], r["test"]
        print(f"{r['nms_iou']:7.2f} | {v['conf']:4.2f} {v['F1']:6.3f} {v['AP50_95']:11.3f} | {t['P']:5.3f} {t['R']:5.3f} {t['F1']:7.3f} "
              f"{t['AP50']:5.3f} {t['AP50_95']:7.3f} {t['dets_per_image']:9.2f}")
    best = max(rows, key=lambda r: (round(r["val"]["F1"], 3), r["val"]["AP50_95"]))
    print(f"\nElegido en validación: IoU NMS {best['nms_iou']:.2f}, confianza {best['val']['conf']:.2f}")

    def cnt(r):
        return S.counts(r["_t"], r["val"]["conf"])
    ref = {round(r["nms_iou"], 2): r for r in rows}
    comps = {}
    for k in (0.5, 0.7):
        if round(best["nms_iou"], 2) != k:
            comps[f"vs_iou_{k}"] = {"dF1": best["test"]["F1"] - ref[k]["test"]["F1"], "ci95": S.boot_diff(cnt(ref[k]), cnt(best))}
            print(f"ΔF1 prueba vs IoU {k}: {comps[f'vs_iou_{k}']['dF1']:+.3f} {comps[f'vs_iou_{k}']['ci95']}")

    # Paridad con PyTorch (Ultralytics) en la RTX 3060, misma IoU y confianza elegidas
    from ultralytics import YOLO
    m = YOLO(DET)
    py, ms, agree = [], [], []
    thr, conf = best["nms_iou"], best["val"]["conf"]
    web_t = best["_t"]
    for im, w in zip(test, web_t):
        p = os.path.join(DATA, "images", "test", im["name"])
        m.predict(p, conf=conf, iou=thr, imgsz=1024, verbose=False) if not ms else None
        t0 = time.perf_counter()
        r = m.predict(p, conf=conf, iou=thr, imgsz=1024, verbose=False)[0]
        ms.append(1000 * (time.perf_counter() - t0))
        b = r.boxes.xyxy.cpu().numpy(); s = r.boxes.conf.cpu().numpy()
        py.append({"boxes": b, "scores": s, "gt": im["gt"]})
        k = w["scores"] >= conf
        wb = w["boxes"][k]
        if len(b) or len(wb):
            mm = S.iou_matrix(b, wb)
            agree.append(((mm.max(1) >= 0.9).sum() if len(wb) else 0) / max(len(b), len(wb)))
    pyt = S.summary(py, conf)
    print(f"\nPyTorch misma IoU/conf: P={pyt['P']:.3f} R={pyt['R']:.3f} F1={pyt['F1']:.3f} AP50={pyt['AP50']:.3f} "
          f"| WebGPU F1={best['test']['F1']:.3f} | cajas coincidentes (IoU≥0,9): {np.mean(agree):.3f} "
          f"| PyTorch {np.median(ms):.1f} ms/img (con pre/post) frente a WebGPU {sum(R['median_ms'].values()):.1f} ms")

    out = {"webgpu": {k: R[k] for k in ("model", "ort_version", "adapter", "load_ms", "median_ms")},
           "n": {"val": len(val), "test": len(test), "baches_test": int(sum(len(i["gt"]) for i in test))},
           "barrido": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
           "elegido": {"nms_iou": best["nms_iou"], "conf": best["val"]["conf"], "test": best["test"], **comps},
           "paridad_pytorch": {"test": pyt, "cajas_coincidentes_iou09": float(np.mean(agree)),
                               "ms_pytorch_rtx3060": float(np.median(ms))}}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print("Guardado en", OUT)


if __name__ == "__main__":
    main()
