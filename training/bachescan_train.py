"""
BacheScan — entrenamiento y evaluación del modelo de segmentación de baches (YOLO11-seg).

Reproduce los resultados de la Sección 5.1–5.2 del paper:
  1. descarga del conjunto público de baches con polígonos (exportación de Roboflow),
  2. detección de la fuga de datos entre particiones y re-partición por fotografía de origen,
  3. ajuste fino de YOLO11n-seg y YOLO11s-seg,
  4. evaluación en la partición de prueba, latencia y figuras,
  5. experimento de control con la partición original (con fuga).

Uso desde la terminal (en la carpeta pothole-mapping-pipeline):
    python training/bachescan_train.py datos        # descarga + re-partición
    python training/bachescan_train.py entrenar     # entrena n y s (80 épocas)
    python training/bachescan_train.py evaluar      # métricas de prueba, latencia y figuras
    python training/bachescan_train.py control      # experimento de control con fuga
    python training/bachescan_train.py todo
El notebook BacheScan_entrenamiento.ipynb llama a estas mismas funciones paso a paso.
"""
from __future__ import annotations

import collections
import glob
import io
import json
import os
import random
import re
import shutil
import sys
import time
import urllib.request
import zipfile
from typing import Dict, List, Optional

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(ROOT)
if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)

RAW = os.path.join(ROOT, "data", "raw")
DATA_CLEAN = os.path.join(ROOT, "data", "pothole_seg")        # partición por fotografía de origen (sin fuga)
DATA_LEAKY = os.path.join(ROOT, "data", "pothole_seg_leaky")  # partición original de Roboflow (con fuga)
RUNS = os.path.join(ROOT, "runs")
MODELS = os.path.join(PROJECT, "models")
HF_URL = "https://huggingface.co/datasets/manot/pothole-segmentation/resolve/main/data"
VARIANTS = {"yolo11n-seg-pothole": "yolo11n-seg.pt", "yolo11s-seg-pothole": "yolo11s-seg.pt"}
LEAKY_RUN = "yolo11n-seg-pothole-leakysplit"
SEED = 0


# ----------------------------------------------------------------------------- 1. datos
def download_raw() -> None:
    """Descarga la exportación pública «road damage v3» de Roboflow, replicada en Hugging Face."""
    for split in ("train", "valid", "test"):
        if glob.glob(os.path.join(RAW, split, "*.json")):
            continue
        os.makedirs(os.path.join(RAW, split), exist_ok=True)
        with urllib.request.urlopen(f"{HF_URL}/{split}.zip") as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(os.path.join(RAW, split))


def source_name(file_name: str) -> str:
    """Roboflow añade «.rf.<hash>» a cada copia exportada; al quitarlo queda el nombre de la fotografía de origen."""
    return re.sub(r"\.rf\.[0-9a-f]+", "", file_name)


def load_raw() -> List[dict]:
    """Lee las anotaciones COCO de las tres particiones originales. Un elemento por imagen exportada."""
    items = []
    for split in ("train", "valid", "test"):
        coco = json.load(open(glob.glob(os.path.join(RAW, split, "*.json"))[0], encoding="utf-8"))
        polys = collections.defaultdict(list)
        for a in coco["annotations"]:
            for poly in a.get("segmentation") or []:
                if len(poly) >= 6:
                    polys[a["image_id"]].append(poly)
        for im in coco["images"]:
            items.append({"file": im["file_name"], "path": os.path.join(RAW, split, im["file_name"]), "w": im["width"],
                          "h": im["height"], "polygons": polys[im["id"]], "orig_split": split,
                          "source": source_name(im["file_name"])})
    return items


def analyze_leakage(items: List[dict]) -> dict:
    """Cuenta cuántas fotografías de origen aparecen en más de una partición original."""
    by_source = collections.defaultdict(set)
    for it in items:
        by_source[it["source"]].add(it["orig_split"])
    in_train = {s for s, sp in by_source.items() if "train" in sp}
    in_eval = {s for s, sp in by_source.items() if sp & {"valid", "test"}}
    copies = collections.Counter(it["source"] for it in items)
    return {
        "imagenes_exportadas": len(items),
        "fotografias_de_origen": len(by_source),
        "copias_por_fotografia_media": round(len(items) / len(by_source), 2),
        "copias_por_fotografia_max": max(copies.values()),
        "origenes_en_train_y_evaluacion": len(in_train & in_eval),
        "porcentaje_de_origenes_con_fuga": round(100 * len(in_train & in_eval) / len(by_source), 1),
        "imagenes_de_evaluacion_con_origen_visto_en_train": sum(
            1 for it in items if it["orig_split"] != "train" and it["source"] in in_train),
        "imagenes_de_evaluacion": sum(1 for it in items if it["orig_split"] != "train"),
    }


def _write_yolo(items: List[dict], split_of, out_dir: str) -> dict:
    """Escribe imágenes y etiquetas en formato YOLO-seg (una clase: pothole) y el archivo .yaml del conjunto."""
    shutil.rmtree(out_dir, ignore_errors=True)
    n_img, n_inst = collections.Counter(), collections.Counter()
    for it in items:
        sp = split_of(it)
        os.makedirs(os.path.join(out_dir, "images", sp), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "labels", sp), exist_ok=True)
        shutil.copy(it["path"], os.path.join(out_dir, "images", sp, it["file"]))
        lines = ["0 " + " ".join(f"{min(max(v / (it['w'] if i % 2 == 0 else it['h']), 0), 1):.6f}" for i, v in enumerate(p))
                 for p in it["polygons"]]
        with open(os.path.join(out_dir, "labels", sp, os.path.splitext(it["file"])[0] + ".txt"), "w") as f:
            f.write("\n".join(lines))
        n_img[sp] += 1
        n_inst[sp] += len(lines)
    with open(os.path.join(out_dir, "pothole_seg.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(out_dir)}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: pothole\n")
    return {"images": dict(n_img), "instances": dict(n_inst)}


def build_clean_dataset(items: List[dict], train_frac: float = 0.75, val_frac: float = 0.125, seed: int = SEED) -> dict:
    """Re-partición por fotografía de origen: todas las copias de una misma foto caen en la misma partición."""
    sources = sorted({it["source"] for it in items})
    random.Random(seed).shuffle(sources)
    n = len(sources)
    split = {s: ("train" if i < train_frac * n else "val" if i < (train_frac + val_frac) * n else "test")
             for i, s in enumerate(sources)}
    stats = _write_yolo(items, lambda it: split[it["source"]], DATA_CLEAN)
    leak = analyze_leakage(items)
    stats.update({"source_images": len(items), "unique_sources": n,
                  "orig_split_leak_groups": leak["origenes_en_train_y_evaluacion"]})
    json.dump(stats, open(os.path.join(DATA_CLEAN, "stats.json"), "w"), indent=1)
    return stats


def build_leaky_dataset(items: List[dict]) -> dict:
    """Conserva la partición original (con fuga). Solo para el experimento de control."""
    return _write_yolo(items, lambda it: {"train": "train", "valid": "val", "test": "test"}[it["orig_split"]], DATA_LEAKY)


def check_no_leak(data_dir: str = DATA_CLEAN) -> int:
    """Devuelve el número de fotografías de origen compartidas entre train y val/test (debe ser 0)."""
    src = {sp: {source_name(f) for f in os.listdir(os.path.join(data_dir, "images", sp))} for sp in ("train", "val", "test")}
    return len(src["train"] & (src["val"] | src["test"])) + len(src["val"] & src["test"])


# ----------------------------------------------------------------------------- 2. entrenamiento
def train(run_name: str, weights: str, data_dir: str = DATA_CLEAN, epochs: int = 80, imgsz: int = 640, batch: int = 16,
          patience: int = 30, workers: int = 4, plots: bool = True):
    """Ajuste fino de YOLO11-seg con los hiperparámetros del paper. Devuelve la ruta de los mejores pesos."""
    from ultralytics import YOLO
    YOLO(weights).train(data=os.path.join(data_dir, "pothole_seg.yaml"), epochs=epochs, imgsz=imgsz, batch=batch,
                        patience=patience, project=RUNS, name=run_name, exist_ok=True, seed=SEED, deterministic=True,
                        workers=workers, plots=plots)
    return best_weights(run_name)


def best_weights(run_name: str) -> str:
    return os.path.join(RUNS, run_name, "weights", "best.pt")


def training_curves(run_name: str):
    """Tabla (DataFrame) con las pérdidas y métricas por época que guarda Ultralytics."""
    import pandas as pd
    df = pd.read_csv(os.path.join(RUNS, run_name, "results.csv"))
    df.columns = [c.strip() for c in df.columns]
    return df


# ----------------------------------------------------------------------------- 3. evaluación
def evaluate(run_name: str, data_dir: str = DATA_CLEAN, split: str = "test", workers: int = 0) -> Dict[str, float]:
    """Precisión, exhaustividad, F1 y mAP de caja y de máscara de los mejores pesos en la partición indicada."""
    from ultralytics import YOLO
    m = YOLO(best_weights(run_name))
    v = m.val(data=os.path.join(data_dir, "pothole_seg.yaml"), split=split, imgsz=640, verbose=False, plots=False,
              workers=workers, project=os.path.join(RUNS, "_eval"), name=f"{run_name}-{split}", exist_ok=True)
    f1 = lambda p, r: 2 * p * r / (p + r) if p + r else 0.0
    return {"params_M": sum(p.numel() for p in m.model.parameters()) / 1e6,
            "box_p": v.box.mp, "box_r": v.box.mr, "box_map50": v.box.map50, "box_map": v.box.map,
            "mask_p": v.seg.mp, "mask_r": v.seg.mr, "mask_f1": f1(v.seg.mp, v.seg.mr),
            "mask_map50": v.seg.map50, "mask_map": v.seg.map}


def latency(run_name: str, n_images: int = 40, device: Optional[str] = None) -> Dict[str, float]:
    """Latencia por vista de 640×640 del segmentador completo (inferencia + contornos + medición geométrica)."""
    import cv2
    import torch
    from inference.streetview_segmenter import StreetViewPotholeSegmenter, ViewGeometry
    if device is None:
        device = 0 if torch.cuda.is_available() else "cpu"
    seg = StreetViewPotholeSegmenter(weights=best_weights(run_name), conf=0.35, device=device)
    geom = ViewGeometry(width=640, height=640, fov=90, heading=0, pitch=-20, cam_lat=-12.056, cam_lon=-77.0845)
    files = sorted(glob.glob(os.path.join(DATA_CLEAN, "images", "test", "*")))[:n_images]
    frames = [cv2.resize(cv2.imread(f), (640, 640)) for f in files]
    for f in frames[:5]:
        seg.segment(f, geom)  # calentamiento
    times = []
    for f in frames:
        t0 = time.perf_counter()
        seg.segment(f, geom)
        if device != "cpu":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return {"mediana_ms": float(np.median(times)), "p90_ms": float(np.percentile(times, 90))}


def qualitative(run_name: str, n: int = 6, seed: int = 3, conf: float = 0.35):
    """Devuelve una lista de (anotación, predicción) en RGB para n fotografías de origen distintas de la partición de prueba."""
    import cv2
    from inference.streetview_segmenter import StreetViewPotholeSegmenter, draw_segments
    seg = StreetViewPotholeSegmenter(weights=best_weights(run_name), conf=conf)
    by_source = {}
    for p in sorted(glob.glob(os.path.join(DATA_CLEAN, "images", "test", "*"))):
        by_source.setdefault(source_name(os.path.basename(p)), p)
    keys = sorted(by_source)
    out = []
    for i in np.random.default_rng(seed).choice(len(keys), min(n, len(keys)), replace=False):
        path = by_source[keys[i]]
        img = cv2.imread(path)
        h, w = img.shape[:2]
        gt = img.copy()
        label = os.path.join(DATA_CLEAN, "labels", "test", os.path.splitext(os.path.basename(path))[0] + ".txt")
        for line in open(label).read().splitlines():
            pts = (np.array(line.split()[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
            cv2.polylines(gt, [pts], True, (60, 220, 60), max(2, w // 200))
        pred = draw_segments(img, seg.segment(img))
        out.append((cv2.cvtColor(gt, cv2.COLOR_BGR2RGB), cv2.cvtColor(pred, cv2.COLOR_BGR2RGB)))
    return out


def export_weights() -> List[str]:
    """Copia los mejores pesos a models/, de donde los carga la aplicación web."""
    os.makedirs(MODELS, exist_ok=True)
    out = []
    for run in VARIANTS:
        if os.path.exists(best_weights(run)):
            dst = os.path.join(MODELS, run.replace("yolo11", "pothole_yolo11").replace("-seg-pothole", "_seg") + ".pt")
            shutil.copy(best_weights(run), dst)
            out.append(dst)
    return out


# ----------------------------------------------------------------------------- CLI
def main(argv: List[str]) -> None:
    step = argv[0] if argv else "todo"
    if step in ("datos", "todo"):
        download_raw()
        items = load_raw()
        print(json.dumps(analyze_leakage(items), indent=1, ensure_ascii=False))
        print(build_clean_dataset(items), "| fuga tras re-partición:", check_no_leak())
    if step in ("entrenar", "todo"):
        for run, w in VARIANTS.items():
            train(run, w)
    if step in ("evaluar", "todo"):
        res = {run: {**evaluate(run), **{f"lat_{k}": v for k, v in latency(run).items()}} for run in VARIANTS}
        json.dump(res, open(os.path.join(ROOT, "metrics_test.json"), "w"), indent=1)
        print(json.dumps(res, indent=1))
        print("pesos exportados:", export_weights())
    if step in ("control", "todo"):
        build_leaky_dataset(load_raw())
        train(LEAKY_RUN, "yolo11n-seg.pt", data_dir=DATA_LEAKY, plots=False)
        print({sp: evaluate(LEAKY_RUN, DATA_LEAKY, sp)["mask_map50"] for sp in ("val", "test")})


if __name__ == "__main__":
    main(sys.argv[1:])
