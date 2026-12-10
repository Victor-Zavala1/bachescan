"""Builds the Lima street-level test set from Mapillary (CC BY-SA 4.0) and pre-labels it with the current detector.

Mapillary needs a free client access token (https://www.mapillary.com/dashboard/developers). It is read from the
MAPILLARY_TOKEN environment variable of the current terminal only: it is never written to disk or printed.

    $env:MAPILLARY_TOKEN = "MLY|..."                    # in the same PowerShell window
    python training/mapillary_lima.py --n 200           # downloads, then pre-labels with models/pothole_yolo11_det.pt
    python training/etiquetar.py                        # review/correct the boxes in the browser (localhost)

Images are spread over a grid of cells covering Lima Metropolitana (at most --per-cell per cell, never two images
closer than 30 m) so the set is not dominated by one street. Panoramas are skipped (we analyse perspective views).
Attribution (image id, creator, capture date, position) is kept in data/lima_mapillary/metadata.csv.
"""
import argparse
import csv
import math
import os
import random
import sys
import time

import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(ROOT)
OUT = os.path.join(ROOT, "data", "lima_mapillary")
LIMA = (-77.13, -12.22, -76.90, -11.95)          # lon_min, lat_min, lon_max, lat_max (Lima Metropolitana, urbana)
CELL = 0.01                                      # grados (~1,1 km); la API exige cajas pequeñas
API = "https://graph.mapillary.com/images"


def dist_m(a, b):
    dy = (a[1] - b[1]) * 111_320
    dx = (a[0] - b[0]) * 111_320 * math.cos(math.radians(a[1]))
    return math.hypot(dx, dy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--per-cell", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-prelabel", action="store_true")
    a = ap.parse_args()
    token = os.environ.get("MAPILLARY_TOKEN")
    if not token:
        sys.exit("Falta MAPILLARY_TOKEN en esta terminal (ver el docstring).")
    sess = requests.Session()
    sess.headers["Authorization"] = f"OAuth {token}"

    os.makedirs(os.path.join(OUT, "images"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "labels"), exist_ok=True)
    cells = [(x, y) for x in [LIMA[0] + i * CELL for i in range(int((LIMA[2] - LIMA[0]) / CELL))]
             for y in [LIMA[1] + j * CELL for j in range(int((LIMA[3] - LIMA[1]) / CELL))]]
    rng = random.Random(a.seed)
    rng.shuffle(cells)
    chosen, meta = [], []
    for x, y in cells:
        if len(chosen) >= a.n:
            break
        try:
            r = sess.get(API, params={"bbox": f"{x},{y},{x + CELL},{y + CELL}", "limit": 200,
                                      "fields": "id,thumb_1024_url,computed_geometry,captured_at,creator,is_pano,camera_type"},
                         timeout=60)
        except requests.RequestException as e:
            print("red:", e); time.sleep(2); continue
        if r.status_code != 200:
            print(f"celda {x:.2f},{y:.2f}: HTTP {r.status_code}")
            if r.status_code in (401, 403):
                sys.exit("Token rechazado por Mapillary.")
            continue
        imgs = [d for d in r.json().get("data", []) if not d.get("is_pano") and d.get("camera_type") != "spherical"
                and d.get("thumb_1024_url") and d.get("computed_geometry")]
        rng.shuffle(imgs)
        k = 0
        for d in imgs:
            p = d["computed_geometry"]["coordinates"]
            if any(dist_m(p, q) < 30 for q in chosen):
                continue
            img = sess.get(d["thumb_1024_url"], timeout=60)
            if img.status_code != 200:
                continue
            open(os.path.join(OUT, "images", f"mly_{d['id']}.jpg"), "wb").write(img.content)
            chosen.append(p)
            meta.append({"file": f"mly_{d['id']}.jpg", "image_id": d["id"], "lon": p[0], "lat": p[1],
                         "captured_at": d.get("captured_at"), "creator": (d.get("creator") or {}).get("username", ""),
                         "license": "CC BY-SA 4.0 (Mapillary)"})
            k += 1
            if k >= a.per_cell or len(chosen) >= a.n:
                break
        print(f"{len(chosen)}/{a.n}", end="\r", flush=True)
    with open(os.path.join(OUT, "metadata.csv"), "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]) if meta else ["file"])
        w.writeheader(); w.writerows(meta)
    print(f"\n{len(meta)} imágenes en {OUT}")

    if not a.no_prelabel and meta:
        prelabel(os.path.join(OUT, "images"), os.path.join(OUT, "labels"))


def prelabel(img_dir, lab_dir, weights=os.path.join(PROJECT, "models", "pothole_yolo11_det.pt"), conf=0.25):
    """Pre-labels (YOLO txt) with the detector, only where no label exists yet, so the reviewer just corrects."""
    from ultralytics import YOLO
    m = YOLO(weights)
    n = 0
    for f in sorted(os.listdir(img_dir)):
        lab = os.path.join(lab_dir, os.path.splitext(f)[0] + ".txt")
        if os.path.exists(lab):
            continue
        r = m.predict(os.path.join(img_dir, f), conf=conf, verbose=False)[0]
        open(lab + ".pre", "w").write("".join(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for x, y, w, h in r.boxes.xywhn.cpu().numpy()))
        n += 1
    print(f"Pre-etiquetadas {n} imágenes (archivos .txt.pre; se vuelven .txt al revisarlas).")


if __name__ == "__main__":
    main()
