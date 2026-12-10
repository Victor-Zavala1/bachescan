"""Detector de baches v2 (solo cajas) para la etapa YOLO del modelo YOLO + SAM, entrenado en Modal.

Mejoras sobre v1 (training/modal_yolo_sam.py):
  * más datos de calle: RDD2022 (CRDDC'2022, 6 países, clase D40 = bache) además de SVRDD y nuestras fotos;
  * validación también en vistas de calle (SVRDD val + una parte de RDD2022 que no se entrena);
  * resolución 1024 (los baches lejanos son pequeños), modelo más grande (YOLO11l), más aumentos;
  * inferencia probada en el mismo dominio: normal, TTA y por recortes (tipo SAHI);
  * pseudoetiquetado: el mejor detector etiqueta las imágenes de prueba de RDD2022 (sin anotaciones) y se reentrena.

    python -m modal run training/modal_detector_v2.py::preparar     # descarga SVRDD (Zenodo) y RDD2022 (figshare) al volumen
    python -m modal run training/modal_detector_v2.py::dataset      # arma las particiones
    python -m modal run training/modal_detector_v2.py::detector     # entrena las variantes (A100, en paralelo)
    python -m modal run training/modal_detector_v2.py::inferencia   # normal / TTA / recortes en val y prueba de calle
    python -m modal run training/modal_detector_v2.py::pseudo       # ronda de pseudoetiquetado sobre la mejor variante
    python -m modal run training/modal_detector_v2.py::descargar    # baja solo pesos y métricas a training/detector_v2/

Licencias: SVRDD CC BY 4.0 + términos de Baidu Maps (solo investigación); RDD2022 publicado por los organizadores de
CRDDC'2022 para investigación. Ninguna imagen sale del volumen «bachescan-det2»; solo se bajan pesos y métricas.
"""
import os

import modal

AQUI = os.path.dirname(os.path.abspath(__file__))
FUENTES = {
    "svrdd": ("https://zenodo.org/api/records/10100129/files/SVRDD_YOLO.zip/content", "4b897aa7081e8d0fa07f3d330e86e936"),
    "rdd2022": ("https://ndownloader.figshare.com/files/38030910", "b62bd51d2ffcfaa76c60f234f0cc2bb3"),
}

imagen = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "unzip", "p7zip-full")
    .pip_install("torch==2.7.1", "torchvision==0.22.1", "ultralytics==8.4.162", "opencv-python-headless",
                 "requests", "pandas")
    .add_local_dir(os.path.join(AQUI, "data", "pothole_seg"), "/root/pothole_seg")
)
volumen = modal.Volume.from_name("bachescan-det2", create_if_missing=True)
app = modal.App("bachescan-det2", image=imagen)
D = "/datos"


# ---------------------------------------------------------------------------------------------------------------------
# 1) Descarga (con verificación MD5) e inspección
def _md5(path):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extraer(z, dst):
    """zipfile de Python (soporta zip64); si falla (p. ej. deflate64) se usa 7-Zip."""
    import subprocess, zipfile
    try:
        with zipfile.ZipFile(z) as zf:
            zf.extractall(dst)
    except Exception as e:
        print(f"zipfile falló con {os.path.basename(z)} ({e}); se usa 7z", flush=True)
        subprocess.run(["7z", "x", "-y", f"-o{dst}", z], check=True, stdout=subprocess.DEVNULL)


def _bajar(nombre):
    import requests
    url, md5_ok = FUENTES[nombre]
    dst = f"{D}/{nombre}"
    if os.path.exists(f"{dst}/.ok"):
        return
    os.makedirs(dst, exist_ok=True)
    z = f"{dst}/archivo.zip"
    if not (os.path.exists(z) and _md5(z) == md5_ok):
        with requests.get(url, stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(z, "wb") as f:
                for chunk in r.iter_content(16 << 20):
                    f.write(chunk)
        if _md5(z) != md5_ok:
            raise RuntimeError(f"{nombre}: MD5 distinto")
        volumen.commit()
    _extraer(z, f"{dst}/raw")
    os.remove(z)
    for _ in range(3):                      # zips anidados (RDD2022 trae un zip por país)
        anid = [os.path.join(r, f) for r, _, fs in os.walk(f"{dst}/raw") for f in fs if f.lower().endswith(".zip")]
        if not anid:
            break
        for a in anid:
            _extraer(a, os.path.dirname(a))
            os.remove(a)
    open(f"{dst}/.ok", "w").write("ok")
    volumen.commit()


@app.function(cpu=4, memory=8192, volumes={D: volumen}, timeout=4 * 3600)
def preparar_remoto(nombre: str) -> dict:
    _bajar(nombre)
    info = []
    for root, dirs, files in os.walk(f"{D}/{nombre}/raw"):
        depth = root.count(os.sep) - f"{D}/{nombre}/raw".count(os.sep)
        if depth <= 4:
            info.append(f"{root} : {len(dirs)} dirs, {len(files)} files, ej. {sorted(files)[:2]}")
    return {"fuente": nombre, "arbol": info[:80]}


@app.local_entrypoint()
def preparar():
    import json
    for r in preparar_remoto.map(list(FUENTES)):
        print(json.dumps(r, indent=1, ensure_ascii=False))


# ---------------------------------------------------------------------------------------------------------------------
# 2) Particiones. Solo clase bache: SVRDD clase 3, RDD2022 D40. Se excluye China_Drone (vista aérea).
#    RDD2022 se parte por bloques de 50 fotos consecutivas de cada país (las fotos vecinas son casi iguales; así no se
#    filtran entre entrenamiento y prueba): 80 % entrenamiento, 10 % validación, 10 % prueba.
#    train      = nuestro train + SVRDD train (con bache + 1500 sin bache) + RDD2022 80 % (con bache + igual nº sin bache)
#    val        = nuestro val + val_calle            (con él elige ultralytics la mejor época)
#    val_calle  = SVRDD val + RDD2022 10 %           (con bache + igual nº sin bache)  -> se elige la variante
#    test_calle = SVRDD test + RDD2022 10 %          (con bache + igual nº sin bache)  -> se reporta una vez
#    pool       = imágenes de prueba de RDD2022 sin anotaciones -> pseudoetiquetado
SVRDD_POTHOLE = 3
LADO_MAX = 1280             # las fotos de Noruega miden 3650 px: se reducen al copiarlas (las cajas son normalizadas)


def _poly_a_caja(line):
    v = [float(x) for x in line.split()[1:]]
    xs, ys = v[0::2], v[1::2]
    x1, x2, y1, y2 = max(0, min(xs)), min(1, max(xs)), max(0, min(ys)), min(1, max(ys))
    return f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def _rdd_xml(path):
    import xml.etree.ElementTree as ET
    r = ET.parse(path).getroot()
    w = float(r.find("size/width").text); h = float(r.find("size/height").text)
    out = []
    for o in r.findall("object"):
        if o.find("name").text.strip() != "D40":
            continue
        b = o.find("bndbox")
        x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0, min(x1, x2)), min(w, max(x1, x2)); y1, y2 = max(0, min(y1, y2)), min(h, max(y1, y2))
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            out.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return out


@app.function(cpu=8, memory=16384, volumes={D: volumen}, timeout=3 * 3600)
def dataset_remoto() -> dict:
    import glob, random, shutil, collections
    import cv2
    from concurrent.futures import ThreadPoolExecutor
    base = f"{D}/det"
    shutil.rmtree(base, ignore_errors=True)
    stats = collections.defaultdict(dict)
    tareas = []

    def poner(src_img, dst, lines, nombre):
        tareas.append((src_img, dst, lines, nombre))

    def copiar(t):
        src, dst, lines, nombre = t
        img = cv2.imread(src)
        if img is None:
            return False
        h, w = img.shape[:2]
        if max(h, w) > LADO_MAX:
            s = LADO_MAX / max(h, w)
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(f"{base}/{dst}/images/{nombre}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if lines is not None:
            open(f"{base}/{dst}/labels/{nombre}.txt", "w").write("\n".join(lines) + ("\n" if lines else ""))
        return True

    for s in ("train", "ours_val", "val_calle", "test_calle", "ours_test", "pool"):
        os.makedirs(f"{base}/{s}/images", exist_ok=True); os.makedirs(f"{base}/{s}/labels", exist_ok=True)

    # nuestro dataset
    for split, dst in (("train", "train"), ("val", "ours_val"), ("test", "ours_test")):
        imgs = sorted(glob.glob(f"/root/pothole_seg/images/{split}/*"))
        for img in imgs:
            stem = os.path.splitext(os.path.basename(img))[0]
            lab = f"/root/pothole_seg/labels/{split}/{stem}.txt"
            lines = [_poly_a_caja(l) for l in open(lab).read().splitlines() if len(l.split()) >= 7] if os.path.exists(lab) else []
            poner(img, dst, lines, "ours_" + stem)
        stats["ours"][split] = len(imgs)

    rng = random.Random(0)
    # SVRDD (partición oficial)
    raw = glob.glob(f"{D}/svrdd/raw/**/train.txt", recursive=True)[0].rsplit("/", 1)[0]
    for split, dst in (("train", "train"), ("val", "val_calle"), ("test", "test_calle")):
        pos, neg = [], []
        for rel in [l.strip().replace("\\", "/") for l in open(f"{raw}/{split}.txt") if l.strip()]:
            img = f"{raw}/{rel}"
            lab = img.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            rows = [l.split() for l in open(lab).read().splitlines() if l.strip()] if os.path.exists(lab) else []
            boxes = ["0 " + " ".join(r[1:5]) for r in rows if int(r[0]) == SVRDD_POTHOLE]
            (pos if boxes else neg).append((img, boxes))
        rng.shuffle(neg)
        neg = neg[:1500] if split == "train" else neg[:len(pos)]
        for img, b in pos + neg:
            poner(img, dst, b, f"sv{split}_" + os.path.splitext(os.path.basename(img))[0])
        stats["svrdd"][split] = {"con_bache": len(pos), "sin_bache": len(neg), "cajas": sum(len(b) for _, b in pos)}

    # RDD2022
    xmls = [x for x in glob.glob(f"{D}/rdd2022/raw/**/*.xml", recursive=True) if "drone" not in x.lower()]
    por_pais = collections.defaultdict(list)
    for x in sorted(xmls):
        partes = x.split("/")
        pais = next((p for p in partes if p in ("Japan", "India", "Czech", "Norway", "United_States", "China_MotorBike")), "otro")
        img_dir = os.path.dirname(os.path.dirname(x)) if os.path.basename(os.path.dirname(x)) == "xmls" else os.path.dirname(x)
        img_dir = img_dir.replace("/annotations", "")
        img = os.path.join(img_dir, "images", os.path.splitext(os.path.basename(x))[0] + ".jpg")
        if os.path.exists(img):
            por_pais[pais].append((img, _rdd_xml(x)))
    for pais, items in sorted(por_pais.items()):
        bloques = [items[i:i + 50] for i in range(0, len(items), 50)]
        idx = list(range(len(bloques))); random.Random(pais).shuffle(idx)
        n = len(bloques); corte = {"train": idx[:int(0.8 * n)], "val_calle": idx[int(0.8 * n):int(0.9 * n)], "test_calle": idx[int(0.9 * n):]}
        st = {}
        for dst, ids in corte.items():
            sel = [it for i in ids for it in bloques[i]]
            pos = [it for it in sel if it[1]]; neg = [it for it in sel if not it[1]]
            rng.shuffle(neg); neg = neg[:len(pos)]
            for img, b in pos + neg:
                poner(img, dst, b, f"rdd_{pais}_" + os.path.splitext(os.path.basename(img))[0])
            st[dst] = {"con_bache": len(pos), "sin_bache": len(neg), "cajas": sum(len(b) for _, b in pos)}
        stats["rdd2022"][pais] = st
    # pool sin anotar: carpetas test/images de RDD2022 (sin xml)
    pool = [p for p in glob.glob(f"{D}/rdd2022/raw/**/test/images/*.jpg", recursive=True) if "drone" not in p.lower()]
    for p in pool:
        poner(p, "pool", None, "pool_" + p.split("/")[-4 if "/test/images/" in p else -1] + "_" + os.path.splitext(os.path.basename(p))[0])
    stats["pool"] = len(pool)

    with ThreadPoolExecutor(16) as ex:
        ok = sum(ex.map(copiar, tareas))
    stats["copiadas"] = ok; stats["tareas"] = len(tareas)

    def yaml(nombre, train, val):
        open(f"{base}/{nombre}.yaml", "w").write(f"path: {base}\ntrain: {train}\nval: {val}\nnames:\n  0: pothole\n")
    yaml("mix2", "[train/images]", "[ours_val/images, val_calle/images]")
    for s in ("ours_val", "val_calle", "test_calle", "ours_test"):
        yaml(s, f"{s}/images", f"{s}/images")
    for s in ("train", "ours_val", "val_calle", "test_calle", "ours_test", "pool"):
        stats["total"][s] = len(os.listdir(f"{base}/{s}/images"))
    volumen.commit()
    return stats


@app.local_entrypoint()
def dataset():
    import json
    r = dataset_remoto.remote()
    os.makedirs(os.path.join(AQUI, "detector_v2"), exist_ok=True)
    json.dump(r, open(os.path.join(AQUI, "detector_v2", "dataset.json"), "w"), indent=1)
    print(json.dumps(r, indent=1))


# ---------------------------------------------------------------------------------------------------------------------
# 3) Variantes. «time» (horas) acota el costo: ultralytics ajusta las épocas para terminar a tiempo.
#    m640  -> efecto de los datos nuevos (mismo modelo y tamaño que v1)
#    m1024 -> + resolución
#    l1024 -> + modelo más grande y aumentos más fuertes (escala, mixup, copy-paste no aplica a cajas)
VARIANTES = {
    "m640": dict(model="yolo11m.pt", imgsz=640, batch=32, time=0.8),
    "m1024": dict(model="yolo11m.pt", imgsz=1024, batch=16, time=1.4),
    "l1024": dict(model="yolo11l.pt", imgsz=1024, batch=16, time=1.6, scale=0.7, mixup=0.1, degrees=3.0),
}
COMUNES = dict(optimizer="MuSGD", lr0=0.01, momentum=0.9, epochs=80, patience=20, seed=0, workers=8, cos_lr=True, close_mosaic=10, plots=False, verbose=False)


@app.function(gpu="A100-40GB", cpu=8, memory=32768, volumes={D: volumen}, timeout=3 * 3600)
def entrenar(nombre: str, data: str = "mix2", base: str = "", extra: dict = None) -> dict:
    import time
    from ultralytics import YOLO
    cfg = dict(VARIANTES.get(nombre, {}), **(extra or {}))
    modelo = base or cfg.pop("model")
    cfg.pop("model", None)
    proj = f"{D}/runs"
    if not os.path.exists(f"{proj}/{nombre}/listo"):
        last = f"{proj}/{nombre}/weights/last.pt"
        t0 = time.time()
        if os.path.exists(last):
            # «optimizer=auto» elige según las iteraciones que faltan: al reanudar tras una interrupción elegiría otro
            # optimizador y no podría cargar su estado. Se fija el original y se acota el tiempo a lo que falta.
            import torch
            ck = torch.load(last, map_location="cpu", weights_only=False)
            ta = ck["train_args"]
            if ta.get("optimizer", "auto") == "auto":
                ta["optimizer"] = "MuSGD"
            if ta.get("time"):
                hecho = (ck.get("epoch", 0) + 1) / max(1, ta.get("epochs", 1))
                ta["time"] = round(max(0.1, float(cfg.get("time", ta["time"])) * (1 - hecho)), 3)
            torch.save(ck, last)
            YOLO(last).train(resume=True)
        else:
            YOLO(modelo).train(data=f"{D}/det/{data}.yaml", project=proj, name=nombre, exist_ok=True, **{**COMUNES, **cfg})
        open(f"{proj}/{nombre}/listo", "w").write(f"{(time.time() - t0) / 3600:.3f}")
        volumen.commit()
    return {"variante": nombre, "horas_gpu": float(open(f"{proj}/{nombre}/listo").read() or 0)}


@app.local_entrypoint()
def detector(solo: str = ""):
    import json
    nombres = solo.split(",") if solo else list(VARIANTES)
    res = list(entrenar.map(nombres, return_exceptions=True))
    print(json.dumps([r if isinstance(r, dict) else repr(r) for r in res], indent=1))


# ---------------------------------------------------------------------------------------------------------------------
# 4) Evaluación de cajas en el dominio calle. Para cada detector y modo de inferencia (normal, TTA, recortes) se elige el
#    umbral con mejor F1 en val_calle; el modo y la variante se eligen en val_calle; test_calle y nuestra prueba se
#    reportan una vez. Se incluyen como referencia el detector v1 y los modelos del prototipo.
MODELOS_LOCALES = os.path.join(os.path.dirname(AQUI), "models")
imagen_eval = (imagen.add_local_file(os.path.join(MODELOS_LOCALES, "pothole_yolo11_det.pt"), "/root/m/v1.pt")
               .add_local_file(os.path.join(MODELOS_LOCALES, "pothole_yolo11n_seg.pt"), "/root/m/yolo11n.pt")
               .add_local_file(os.path.join(MODELOS_LOCALES, "pothole_mask_rcnn_v1.pt"), "/root/m/maskrcnn.pt")
               .add_local_file(os.path.join(os.path.dirname(AQUI), "inference", "box_fusion.py"), "/root/box_fusion.py"))


def _ap(rows, ngt, thr):
    import numpy as np
    rows = sorted(rows, key=lambda r: -r[0]); tps = []; used = {}
    for sc, i, ious in rows:
        u = used.setdefault(i, set()); j = None; best = thr
        for jj, v in enumerate(ious):
            if jj not in u and v >= best:
                best, j = v, jj
        tps.append(j is not None)
        if j is not None:
            u.add(j)
    if not rows or not ngt:
        return 0.0, tps
    tp = np.array(tps); rec = np.cumsum(tp) / ngt; prec = np.cumsum(tp) / (np.arange(len(tp)) + 1)
    for k in range(len(prec) - 2, -1, -1):
        prec[k] = max(prec[k], prec[k + 1])
    idx = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
    return float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx])), tps


def _metricas(rows, gts, conf):
    import numpy as np
    ngt = sum(len(g) for g in gts)
    op = [r for r in rows if r[0] >= conf]
    _, tps = _ap(op, ngt, 0.5)
    tp = sum(tps); P = tp / len(op) if op else 0.0; R = tp / ngt if ngt else 0.0
    return {"conf": float(conf), "P": P, "R": R, "F1": 2 * P * R / (P + R) if P + R else 0.0,
            "AP50": _ap(rows, ngt, 0.5)[0], "AP50_95": float(np.mean([_ap(rows, ngt, t)[0] for t in np.arange(0.5, 0.96, 0.05)])),
            "FP_en_imagenes_sin_bache": sum(1 for r in op if len(gts[r[1]]) == 0)}


@app.function(image=imagen_eval, gpu="A100-40GB", cpu=8, memory=32768, volumes={D: volumen}, timeout=3 * 3600)
def evaluar_remoto(detectores: list, modos: list) -> dict:
    import glob, sys, time
    import cv2, numpy as np, torch
    from ultralytics import YOLO
    from torchvision.ops import box_iou
    sys.path.insert(0, "/root")
    from box_fusion import merge_tiled, tile_windows, weighted_box_fusion
    mrcnn = None
    if any(m.startswith("wbf") for m in modos):
        from torchvision.models import resnet50
        from torchvision.models.detection import MaskRCNN
        from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
        from torchvision.ops import misc as misc_nn_ops
        mrcnn = MaskRCNN(_resnet_fpn_extractor(resnet50(weights=None, norm_layer=misc_nn_ops.FrozenBatchNorm2d), 3),
                         num_classes=2, min_size=640, max_size=640)
        for m in mrcnn.modules():
            if isinstance(m, misc_nn_ops.FrozenBatchNorm2d):
                m.eps = 0.0
        mrcnn.load_state_dict(torch.load("/root/m/maskrcnn.pt", map_location="cpu", weights_only=True))
        mrcnn = mrcnn.cuda().eval()

    def cajas_mrcnn(img):
        x = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255).cuda()
        with torch.no_grad():
            o = mrcnn([x])[0]
        k = o["scores"] >= 0.05
        return [(float(s), tuple(float(v) for v in b)) for b, s in zip(o["boxes"][k].cpu().numpy(), o["scores"][k].cpu().numpy())]

    def cargar(split):
        imgs = sorted(glob.glob(f"{D}/det/{split}/images/*"))
        gts = []
        for f in imgs:
            h, w = cv2.imread(f).shape[:2]
            lab = f.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            b = [list(map(float, l.split()[1:5])) for l in open(lab).read().splitlines() if l.strip()]
            gts.append(torch.tensor([[(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h] for x, y, bw, bh in b]).reshape(-1, 4))
        return imgs, gts

    datos = {s: cargar(s) for s in ("val_calle", "test_calle", "ours_val", "ours_test")}

    def pesos(n):
        return {"v1": "/root/m/v1.pt", "yolo11n_seg": "/root/m/yolo11n.pt"}.get(n, f"{D}/runs/{n}/weights/best.pt")

    def predecir(model, img, imgsz, modo):
        def una(im, dx=0, dy=0):
            r = model.predict(im, conf=0.05, imgsz=imgsz, augment=modo.startswith("tta"), verbose=False)[0]
            return [(float(c), (float(b[0]) + dx, float(b[1]) + dy, float(b[2]) + dx, float(b[3]) + dy))
                    for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]
        out = una(img)
        if modo == "recortes":
            h, w = img.shape[:2]
            for x1, y1, x2, y2 in tile_windows(w, h, imgsz if max(h, w) > imgsz else max(h, w) // 2 + 1):
                out += una(img[y1:y2, x1:x2], x1, y1)
            out = merge_tiled(out)
        if modo.endswith("wbf"):
            out = weighted_box_fusion([out, cajas_mrcnn(img)])
        return out

    res = {}
    for det in detectores:
        model = YOLO(pesos(det))
        imgsz = int(model.ckpt.get("train_args", {}).get("imgsz", 640)) if getattr(model, "ckpt", None) else 640
        for modo in modos:
            filas, ms = {}, 0.0
            for split, (imgs, gts) in datos.items():
                rows = []; t0 = time.time()
                for i, f in enumerate(imgs):
                    dets = predecir(model, cv2.imread(f), imgsz, modo)
                    if dets:
                        bx = torch.tensor([b for _, b in dets]); sc = [s for s, _ in dets]
                        ious = box_iou(bx, gts[i]).numpy() if len(gts[i]) else np.zeros((len(bx), 0))
                        rows += [(sc[k], i, list(ious[k])) for k in range(len(sc))]
                if split == "test_calle":
                    ms = 1000 * (time.time() - t0) / len(imgs)
                filas[split] = (rows, gts)
            grid = np.round(np.arange(0.05, 0.91, 0.05), 2)
            c_calle = max(grid, key=lambda c: _metricas(*filas["val_calle"], c)["F1"])
            c_ours = max(grid, key=lambda c: _metricas(*filas["ours_val"], c)["F1"])
            res[f"{det}|{modo}"] = {
                "imgsz": imgsz, "ms_por_imagen_A100": round(ms, 1),
                "val_calle": _metricas(*filas["val_calle"], c_calle), "test_calle": _metricas(*filas["test_calle"], c_calle),
                "ours_val": _metricas(*filas["ours_val"], c_ours), "ours_test": _metricas(*filas["ours_test"], c_ours)}
            r = res[f"{det}|{modo}"]
            print(f"{det:10s} {modo:9s} val_calle F1={r['val_calle']['F1']:.3f} test_calle F1={r['test_calle']['F1']:.3f} "
                  f"AP50={r['test_calle']['AP50']:.3f} | ours_test F1={r['ours_test']['F1']:.3f} AP50={r['ours_test']['AP50']:.3f}", flush=True)
    n = {s: {"imagenes": len(v[0]), "baches": int(sum(len(g) for g in v[1]))} for s, v in datos.items()}
    return {"particiones": n, "resultados": res}


@app.local_entrypoint()
def inferencia(detectores: str = "v1,yolo11n_seg,m640,m1024,l1024", modos: str = "normal,tta,recortes,wbf,tta_wbf", salida: str = "evaluacion_calle.json"):
    import json
    r = evaluar_remoto.remote(detectores.split(","), modos.split(","))
    os.makedirs(os.path.join(AQUI, "detector_v2"), exist_ok=True)
    json.dump(r, open(os.path.join(AQUI, "detector_v2", salida), "w"), indent=1)
    print(json.dumps(r["particiones"], indent=1))


# ---------------------------------------------------------------------------------------------------------------------
# 5) Pseudoetiquetado: la mejor variante etiqueta el «pool» (prueba de RDD2022 sin anotaciones). Se aceptan solo
#    imágenes cuyas cajas son todas seguras (>= alto) o claramente vacías (nada >= bajo); las dudosas se descartan.
#    Luego se ajusta desde esa variante con train + pseudoetiquetas.
@app.function(gpu="A100-40GB", cpu=8, memory=32768, volumes={D: volumen}, timeout=3600)
def pseudoetiquetar(base: str, alto: float = 0.6, bajo: float = 0.2, max_neg: int = 1500) -> dict:
    import glob, random, shutil
    from ultralytics import YOLO
    model = YOLO(f"{D}/runs/{base}/weights/best.pt")
    imgsz = int(model.ckpt.get("train_args", {}).get("imgsz", 640))
    dst = f"{D}/det/pseudo"
    shutil.rmtree(dst, ignore_errors=True); os.makedirs(f"{dst}/images"); os.makedirs(f"{dst}/labels")
    pos, neg, dud = 0, [], 0
    imgs = sorted(glob.glob(f"{D}/det/pool/images/*"))
    for i in range(0, len(imgs), 32):
        for f, r in zip(imgs[i:i + 32], model.predict(imgs[i:i + 32], conf=bajo, imgsz=imgsz, verbose=False)):
            c = r.boxes.conf.cpu().numpy()
            if len(c) == 0:
                neg.append(f); continue
            if (c >= alto).all():
                stem = os.path.splitext(os.path.basename(f))[0]
                shutil.copy(f, f"{dst}/images/{stem}.jpg")
                open(f"{dst}/labels/{stem}.txt", "w").write("".join(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for x, y, w, h in r.boxes.xywhn.cpu().numpy()))
                pos += 1
            else:
                dud += 1
    random.Random(0).shuffle(neg)
    for f in neg[:min(max_neg, max(pos, 1))]:
        stem = os.path.splitext(os.path.basename(f))[0]
        shutil.copy(f, f"{dst}/images/{stem}.jpg"); open(f"{dst}/labels/{stem}.txt", "w").write("")
    open(f"{D}/det/pseudo.yaml", "w").write(f"path: {D}/det\ntrain: [train/images, pseudo/images]\nval: [ours_val/images, val_calle/images]\nnames:\n  0: pothole\n")
    volumen.commit()
    return {"pool": len(imgs), "pseudo_con_bache": pos, "pseudo_sin_bache": min(len(neg), max_neg, max(pos, 1)), "descartadas_dudosas": dud}


@app.local_entrypoint()
def pseudo(base: str = "m1024"):
    import json
    st = pseudoetiquetar.remote(base)
    print(json.dumps(st, indent=1))
    cfg = {k: v for k, v in VARIANTES[base].items() if k != "model"}
    cfg.update(time=0.8, epochs=40, lr0=0.002, warmup_epochs=1)
    r = entrenar.remote(f"{base}_pseudo", data="pseudo", base=f"{D}/runs/{base}/weights/best.pt", extra=cfg)
    print(json.dumps({**r, **st}, indent=1))


# ---------------------------------------------------------------------------------------------------------------------
# 6) Solo pesos y métricas salen del volumen
@app.local_entrypoint()
def descargar(nombres: str = "m640,m1024,l1024"):
    import subprocess, sys
    dst = os.path.join(AQUI, "detector_v2")
    os.makedirs(dst, exist_ok=True)
    for n in nombres.split(","):
        subprocess.run([sys.executable, "-m", "modal", "volume", "get", "--force", "bachescan-det2",
                        f"runs/{n}/weights/best.pt", os.path.join(dst, f"det_{n}.pt")], check=True)
        subprocess.run([sys.executable, "-m", "modal", "volume", "get", "--force", "bachescan-det2",
                        f"runs/{n}/results.csv", os.path.join(dst, f"results_{n}.csv")], check=False)
    print(sorted(os.listdir(dst)))


# ---------------------------------------------------------------------------------------------------------------------
# 7) Barrido del IoU del NMS en vistas de calle (mismo algoritmo que el cliente WebGPU, training/nms_sweep.py).
#    Candidatos sin NMS (iou=1.0 no suprime nada), confianza ≥ 0,05; se elige IoU y confianza en val_calle.
imagen_nms = imagen.add_local_file(os.path.join(AQUI, "nms_sweep.py"), "/root/nms_sweep.py")


@app.function(image=imagen_nms, gpu="A100-40GB", cpu=8, memory=32768, volumes={D: volumen}, timeout=3600)
def nms_calle_remoto(det: str = "m1024") -> dict:
    import glob, sys
    import cv2, numpy as np
    from ultralytics import YOLO
    sys.path.insert(0, "/root")
    import nms_sweep as S
    model = YOLO(f"{D}/runs/{det}/weights/best.pt")

    def cargar(split):
        out = []
        files = sorted(glob.glob(f"{D}/det/{split}/images/*"))
        for i in range(0, len(files), 32):
            for f, r in zip(files[i:i + 32], model.predict(files[i:i + 32], conf=0.05, iou=1.0, max_det=3000, imgsz=1024, verbose=False)):
                h, w = r.orig_shape
                lab = f.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
                g = [list(map(float, l.split()[1:5])) for l in open(lab).read().splitlines() if l.strip()]
                gt = np.array([[(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h] for x, y, bw, bh in g]).reshape(-1, 4)
                out.append({"boxes": r.boxes.xyxy.cpu().numpy(), "scores": r.boxes.conf.cpu().numpy(), "gt": gt})
        return out

    val, test = cargar("val_calle"), cargar("test_calle")
    rows = S.sweep(val, test)
    best = max(rows, key=lambda r: (round(r["val"]["F1"], 3), r["val"]["AP50_95"]))
    ref = {round(r["nms_iou"], 2): r for r in rows}
    comps = {}
    for k in (0.5, 0.7):
        a, b = ref[k], best
        comps[f"vs_iou_{k}"] = {"dF1": b["test"]["F1"] - a["test"]["F1"],
                                "ci95": S.boot_diff(S.counts(a["_t"], a["val"]["conf"]), S.counts(b["_t"], b["val"]["conf"]))}
    return {"detector": det, "n": {"val_calle": len(val), "test_calle": len(test)},
            "barrido": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
            "elegido": {"nms_iou": best["nms_iou"], "conf": best["val"]["conf"], "test": best["test"], **comps}}


@app.local_entrypoint()
def nms_calle(det: str = "m1024"):
    import json
    r = nms_calle_remoto.remote(det)
    json.dump(r, open(os.path.join(AQUI, "detector_v2", "nms_calle.json"), "w"), indent=1)
    for x in r["barrido"]:
        v, t = x["val"], x["test"]
        print(f"IoU {x['nms_iou']:.2f} | conf {v['conf']:.2f} F1 val {v['F1']:.3f} | P {t['P']:.3f} R {t['R']:.3f} F1 test {t['F1']:.3f} "
              f"AP50 {t['AP50']:.3f} AP50:95 {t['AP50_95']:.3f} cajas/img {t['dets_per_image']:.2f}")
    print(json.dumps(r["elegido"], indent=1))
