"""
Detector de calle + modelos de máscaras anteriores (inference/det_crop.py) frente a YOLO11m + SAM 2.1 y a los modelos de
una etapa, en nuestra partición de prueba (101 imágenes, 274 baches), con el código de evaluación de la Tabla 15
(training/evaluar_yolosam.py: emparejamiento por IoU de máscara >= 0,5; AP de 101 puntos).

No se elige nada con la prueba: las variantes de dos etapas usan el punto de operación del detector, elegido antes en la
validación de calle (confianza 0,20; IoU del NMS 0,40), y los parámetros del recorte (margen 25 %, confianza 0,05 del
modelo de máscaras, IoU mínima 0,10) se fijaron de antemano. Los modelos de una etapa usan su umbral validado (Tabla 10).
Como las cajas de las variantes de dos etapas son las del detector, sus métricas de caja en las vistas de calle son las
del detector (F1 0,622); aquí solo cambia el contorno.

    python training/evaluar_detector_mascaras.py
"""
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
from evaluar_yolosam import run, summary, counts                    # noqa: E402
from inference.model_registry import registry                       # noqa: E402

DATA = os.path.join("training", "data", "pothole_seg")
OUT = os.path.join(ROOT, "detector_v2", "evaluacion_detector_mascaras.json")
ONE_STAGE = {"yolo11n": 0.35, "yolo11s": 0.35, "yolo11l": 0.30, "maskrcnn": 0.80, "ensemble": 0.50}
TWO_STAGE = {"yolosam": 0.20, "det_yolo11n": 0.20, "det_yolo11s": 0.20, "det_yolo11l": 0.20, "det_maskrcnn": 0.20}
PAIR = {"det_yolo11n": "yolo11n", "det_yolo11s": "yolo11s", "det_yolo11l": "yolo11l", "det_maskrcnn": "maskrcnn"}


def main():
    test = load_split(os.path.join(DATA, "images", "test"), os.path.join(DATA, "labels", "test"))
    res, cnt = {}, {}
    for m, thr in {**ONE_STAGE, **TWO_STAGE}.items():
        seg = registry.get(m)
        run(seg, test[:3], registry.lock(m))                     # calentamiento (no cuenta en la latencia)
        per, ms = run(seg, test, registry.lock(m))
        res[m] = {"label": registry.entry(m)["label"], **summary(per, thr), "ms_per_image": round(ms, 1)}
        cnt[m] = counts(per, thr)
        print(f"{m:13s} P={res[m]['precision']:.3f} R={res[m]['recall']:.3f} F1={res[m]['f1']:.3f} "
              f"AP50={res[m]['ap50']:.3f} AP50:95={res[m]['ap50_95']:.3f} {ms:.0f} ms", flush=True)
    for m in TWO_STAGE:
        if m == "yolosam":
            continue
        res[m]["f1_diff_vs_yolosam_ci95"] = boot_diff(cnt["yolosam"], cnt[m])
        res[m]["f1_diff_vs_one_stage_ci95"] = boot_diff(cnt[PAIR[m]], cnt[m])
        print(f"  ΔF1 {m} vs yolosam {res[m]['f1'] - res['yolosam']['f1']:+.3f} {res[m]['f1_diff_vs_yolosam_ci95']}; "
              f"vs {PAIR[m]} {res[m]['f1'] - res[PAIR[m]]['f1']:+.3f} {res[m]['f1_diff_vs_one_stage_ci95']}")
    out = {"n_test": len(test), "n_test_potholes": int(sum(len(g) for *_, g in test)),
           "two_stage_operating_point": {"conf": 0.20, "nms_iou": 0.40, "imgsz": 1024},
           "crop": {"margin": 0.25, "min_crop_px": 64, "mask_conf": 0.05, "min_mask_box_iou": 0.10}, "test": res}
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    print("->", OUT)


if __name__ == "__main__":
    main()
