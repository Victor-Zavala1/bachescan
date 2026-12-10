"""YOLO (cajas) + SAM 2.1 (máscaras) para BacheScan, entrenado en Modal.

Pasos (cada uno es una función; los datos quedan en el volumen «bachescan-yolosam»):

    python -m modal run training/modal_yolo_sam.py::preparar        # descarga SVRDD (Zenodo, 2,9 GB) y lo inspecciona
    python -m modal run training/modal_yolo_sam.py::dataset         # arma el dataset de detección (nuestro + SVRDD)
    python -m modal run training/modal_yolo_sam.py::detector        # entrena los YOLO11 de detección (A100)
    python -m modal run training/modal_yolo_sam.py::sam             # ajusta el decodificador de máscaras de SAM 2.1 (A100)
    python -m modal run training/modal_yolo_sam.py::descargar       # baja los pesos a training/yolosam/
    python training/evaluar_yolosam.py                              # elige en val, evalúa en prueba (RTX 3060) e instala

SVRDD: Ren et al., Scientific Data 11, 2024 (doi 10.1038/s41597-024-03263-7), CC BY 4.0. Las imágenes son de Baidu
street view y su uso debe respetar los términos de Baidu Maps Open Platform: aquí solo se usan para investigación
y nunca se redistribuyen (no salen del volumen de Modal).

«modal run» crea una app efímera que se detiene sola al terminar; no queda ningún contenedor encendido.
"""
import os

import modal

AQUI = os.path.dirname(os.path.abspath(__file__))
SVRDD_URL = "https://zenodo.org/api/records/10100129/files/SVRDD_YOLO.zip/content"
SVRDD_MD5 = "4b897aa7081e8d0fa07f3d330e86e936"

imagen = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "unzip")
    .pip_install("torch==2.7.1", "torchvision==0.22.1", "ultralytics==8.4.162", "transformers==5.12.1",
                 "safetensors==0.8.0", "opencv-python-headless", "requests", "pandas")
    .add_local_dir(os.path.join(AQUI, "data", "pothole_seg"), "/root/pothole_seg")
)
volumen = modal.Volume.from_name("bachescan-yolosam", create_if_missing=True)
app = modal.App("bachescan-yolosam", image=imagen)
D = "/datos"


@app.function(cpu=4, memory=8192, volumes={D: volumen}, timeout=3 * 3600)
def preparar_remoto() -> dict:
    import glob, hashlib, subprocess, collections
    import requests

    os.makedirs(f"{D}/svrdd", exist_ok=True)
    z = f"{D}/svrdd/SVRDD_YOLO.zip"
    if not os.path.exists(f"{D}/svrdd/.ok"):
        md5 = hashlib.md5()
        with requests.get(SVRDD_URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(z, "wb") as f:
                for chunk in r.iter_content(8 << 20):
                    f.write(chunk); md5.update(chunk)
        if md5.hexdigest() != SVRDD_MD5:
            raise RuntimeError(f"MD5 distinto: {md5.hexdigest()}")
        subprocess.run(["unzip", "-q", "-o", z, "-d", f"{D}/svrdd/raw"], check=True)
        os.remove(z)
        open(f"{D}/svrdd/.ok", "w").write("ok")
        volumen.commit()

    # inspección: árbol, archivos de clases y conteo de etiquetas por clase
    info = {"tree": [], "yaml": {}, "class_counts": {}, "n_images": {}}
    for root, dirs, files in os.walk(f"{D}/svrdd/raw"):
        depth = root.count(os.sep) - f"{D}/svrdd/raw".count(os.sep)
        if depth <= 3:
            info["tree"].append(f"{root} : {len(dirs)} dirs, {len(files)} files, ej. {sorted(files)[:3]}")
    for y in glob.glob(f"{D}/svrdd/raw/**/*.yaml", recursive=True) + glob.glob(f"{D}/svrdd/raw/**/classes*.txt", recursive=True):
        info["yaml"][y] = open(y, encoding="utf8", errors="replace").read()[:1500]
    for lab_dir in sorted({os.path.dirname(p) for p in glob.glob(f"{D}/svrdd/raw/**/*.txt", recursive=True)}):
        c = collections.Counter(); n = 0
        for p in glob.glob(f"{lab_dir}/*.txt"):
            if os.path.basename(p).startswith("classes"):
                continue
            n += 1
            for line in open(p).read().splitlines():
                if line.strip():
                    c[line.split()[0]] += 1
        info["class_counts"][lab_dir] = {"files": n, **dict(sorted(c.items()))}
    for img_dir in sorted({os.path.dirname(p) for p in glob.glob(f"{D}/svrdd/raw/**/*.jpg", recursive=True) + glob.glob(f"{D}/svrdd/raw/**/*.png", recursive=True)}):
        info["n_images"][img_dir] = len(os.listdir(img_dir))
    return info


@app.local_entrypoint()
def preparar():
    import json
    print(json.dumps(preparar_remoto.remote(), indent=1, ensure_ascii=False))


# ---------------------------------------------------------------------------------------------------------------------
# 2) Dataset de detección: nuestras cajas (desde los polígonos) + baches de SVRDD (clase 3) + negativos de SVRDD
SVRDD_POTHOLE = 3           # orden del artículo: LC, TC, AC, pothole, LP, TP, manhole cover
N_NEGATIVOS = 1500          # imágenes de SVRDD sin baches (grietas, parches, tapas): enseñan qué NO es un bache


def _poly_a_caja(line):
    v = [float(x) for x in line.split()[1:]]
    xs, ys = v[0::2], v[1::2]
    x1, x2, y1, y2 = max(0, min(xs)), min(1, max(xs)), max(0, min(ys)), min(1, max(ys))
    return f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


@app.function(cpu=4, memory=8192, volumes={D: volumen}, timeout=3600)
def dataset_remoto() -> dict:
    import glob, random, shutil
    base = f"{D}/det"
    shutil.rmtree(base, ignore_errors=True)
    stats = {}

    def enlazar(src_img, dst_split, lines, prefix):
        os.makedirs(f"{base}/{dst_split}/images", exist_ok=True); os.makedirs(f"{base}/{dst_split}/labels", exist_ok=True)
        name = prefix + os.path.basename(src_img)
        shutil.copy(src_img, f"{base}/{dst_split}/images/{name}")
        open(f"{base}/{dst_split}/labels/{os.path.splitext(name)[0]}.txt", "w").write("\n".join(lines) + ("\n" if lines else ""))

    # nuestro dataset (misma partición limpia que el paper)
    for split in ("train", "val", "test"):
        n = 0
        for img in sorted(glob.glob(f"/root/pothole_seg/images/{split}/*")):
            lab = f"/root/pothole_seg/labels/{split}/{os.path.splitext(os.path.basename(img))[0]}.txt"
            lines = [_poly_a_caja(l) for l in open(lab).read().splitlines() if len(l.split()) >= 7] if os.path.exists(lab) else []
            enlazar(img, f"ours_{split}", lines, "ours_"); n += 1
        stats[f"ours_{split}"] = n

    # SVRDD: partición oficial (train.txt / val.txt / test.txt, rutas relativas con «\»)
    raw = f"{D}/svrdd/raw/SVRDD_YOLO"
    rng = random.Random(0)
    for split in ("train", "val", "test"):
        rels = [l.strip().replace("\\", "/") for l in open(f"{raw}/{split}.txt") if l.strip()]
        pos, neg = [], []
        for rel in rels:
            img = f"{raw}/{rel}"
            lab = img.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            rows = [l.split() for l in open(lab).read().splitlines() if l.strip()] if os.path.exists(lab) else []
            boxes = ["0 " + " ".join(r[1:5]) for r in rows if int(r[0]) == SVRDD_POTHOLE]
            (pos if boxes else neg).append((img, boxes))
        rng.shuffle(neg)
        keep_neg = neg[:N_NEGATIVOS] if split == "train" else neg[:len(pos)]
        dst = "svrdd_train" if split in ("train", "val") else "svrdd_test"   # su val se usa para entrenar; elegimos en nuestro val
        for img, boxes in pos + keep_neg:
            enlazar(img, dst, boxes, f"sv{split}_")
        stats[f"svrdd_{split}"] = {"con_bache": len(pos), "negativos": len(keep_neg), "cajas": sum(len(b) for _, b in pos)}

    for nombre, train in {"ours": ["ours_train"], "mix": ["ours_train", "svrdd_train"]}.items():
        open(f"{base}/{nombre}.yaml", "w").write(
            f"path: {base}\ntrain: [{', '.join(t + '/images' for t in train)}]\nval: ours_val/images\ntest: ours_test/images\n"
            "names:\n  0: pothole\n")
    open(f"{base}/svrdd_test.yaml", "w").write(f"path: {base}\ntrain: svrdd_test/images\nval: svrdd_test/images\nnames:\n  0: pothole\n")
    volumen.commit()
    return stats


@app.local_entrypoint()
def dataset():
    import json
    print(json.dumps(dataset_remoto.remote(), indent=1))


# ---------------------------------------------------------------------------------------------------------------------
# 3) Detectores YOLO11 (solo cajas). Se elige en NUESTRO val; la prueba final del pipeline completo se hace en local.
VARIANTES = {"yolo11s_ours": ("yolo11s.pt", "ours"), "yolo11s_mix": ("yolo11s.pt", "mix"), "yolo11m_mix": ("yolo11m.pt", "mix")}


@app.function(gpu="A100-40GB", cpu=8, memory=32768, volumes={D: volumen}, timeout=4 * 3600)
def entrenar_detector(nombre: str) -> dict:
    from ultralytics import YOLO
    pesos, data = VARIANTES[nombre]
    proj = f"{D}/runs"
    last = f"{proj}/{nombre}/weights/last.pt"
    if os.path.exists(f"{proj}/{nombre}/weights/best.pt") and os.path.exists(f"{proj}/{nombre}/listo"):
        model = YOLO(f"{proj}/{nombre}/weights/best.pt")
    else:
        model = YOLO(last) if os.path.exists(last) else YOLO(pesos)
        model.train(data=f"{D}/det/{data}.yaml", epochs=120, patience=30, imgsz=640, batch=32, seed=0, workers=8,
                    project=proj, name=nombre, exist_ok=True, resume=os.path.exists(last), cos_lr=True, close_mosaic=15,
                    plots=False, verbose=False)
        open(f"{proj}/{nombre}/listo", "w").write("ok")
        volumen.commit()
        model = YOLO(f"{proj}/{nombre}/weights/best.pt")
    out = {}
    for tag, yaml, split in (("ours_val", f"{D}/det/{data}.yaml", "val"), ("ours_test", f"{D}/det/{data}.yaml", "test"),
                             ("svrdd_test", f"{D}/det/svrdd_test.yaml", "val")):
        m = model.val(data=yaml, split=split, imgsz=640, batch=32, plots=False, verbose=False)
        out[tag] = {"P": float(m.box.mp), "R": float(m.box.mr), "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map)}
    return {"variante": nombre, **out}


@app.local_entrypoint()
def detector(solo: str = ""):
    import json
    nombres = [solo] if solo else list(VARIANTES)
    res = list(entrenar_detector.map(nombres))
    os.makedirs(os.path.join(AQUI, "yolosam"), exist_ok=True)
    json.dump(res, open(os.path.join(AQUI, "yolosam", "detectores.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------------------------------------------------------------
# 4) SAM 2.1 (hiera base+): se congela el codificador de imagen y se ajustan el codificador de indicaciones y el
#    decodificador de máscaras con NUESTRAS máscaras, usando como indicación la caja del bache con ruido (simula el
#    error del detector). Se elige la época con mejor IoU medio en val; la época 0 es SAM sin ajustar (zero-shot).
SAM_ID = "facebook/sam2.1-hiera-base-plus"


@app.function(gpu="A100-40GB", cpu=8, memory=32768, volumes={D: volumen}, timeout=4 * 3600)
def ajustar_sam(epocas: int = 25, lr: float = 5e-5) -> dict:
    import glob, random, shutil, time
    import cv2, numpy as np, torch
    import torch.nn.functional as F
    from transformers import Sam2Model, Sam2Processor

    dev = "cuda"
    proc = Sam2Processor.from_pretrained(SAM_ID, cache_dir=f"{D}/hf")
    model = Sam2Model.from_pretrained(SAM_ID, cache_dir=f"{D}/hf").to(dev)
    entrenables = []
    for n, p in model.named_parameters():
        p.requires_grad = not n.startswith("vision_encoder")
        if p.requires_grad:
            entrenables.append(p)

    def cargar(split):
        items = []
        for f in sorted(glob.glob(f"/root/pothole_seg/images/{split}/*")):
            img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            lab = f"/root/pothole_seg/labels/{split}/{os.path.splitext(os.path.basename(f))[0]}.txt"
            polys = [np.array(l.split()[1:], float).reshape(-1, 2) for l in open(lab).read().splitlines() if len(l.split()) >= 7] if os.path.exists(lab) else []
            if polys:
                items.append((img, polys))
        return items

    def gt(polys, w, h):
        masks, boxes = [], []
        for p in polys:
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [(p * [w, h]).round().astype(np.int32)], 1)
            ys, xs = np.nonzero(m)
            if xs.size < 4:
                continue
            masks.append(m); boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
        return masks, boxes

    def jitter(b, w, h, rng, s=0.1):
        bw, bh = b[2] - b[0], b[3] - b[1]
        d = [rng.uniform(-s, s) * bw, rng.uniform(-s, s) * bh, rng.uniform(-s, s) * bw, rng.uniform(-s, s) * bh]
        return [max(0, b[0] + d[0]), max(0, b[1] + d[1]), min(w, b[2] + d[2]), min(h, b[3] + d[3])]

    def logits(img, boxes):
        inp = proc(images=img, input_boxes=[boxes], return_tensors="pt")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            emb = model.get_image_embeddings(inp["pixel_values"].to(dev))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(image_embeddings=emb, input_boxes=inp["input_boxes"].to(dev), multimask_output=False)
        return o.pred_masks[0, :, 0].float(), inp                     # N x 256 x 256 (imagen redimensionada a 1024²)

    train, val = cargar("train"), cargar("val")

    # comprobación: escalar los logits a HxW debe coincidir con el post-proceso oficial
    img, polys = val[0]; h, w = img.shape[:2]
    _, bx = gt(polys, w, h)
    with torch.no_grad():
        lg, inp = logits(img, [list(map(float, b)) for b in bx])
        mine = F.interpolate(lg[:, None], (h, w), mode="bilinear", align_corners=False)[:, 0] > 0
        ref = proc.post_process_masks(lg[None, :, None].cpu(), inp["original_sizes"])[0][:, 0]
    acuerdo = float((mine.cpu() == ref).float().mean())

    def evaluar(items, ruido, seed=1):
        rng = random.Random(seed); ious = []
        model.eval()
        with torch.no_grad():
            for img, polys in items:
                h, w = img.shape[:2]
                ms, bx = gt(polys, w, h)
                if not ms:
                    continue
                bx = [jitter(b, w, h, rng) if ruido else list(map(float, b)) for b in bx]
                lg, _ = logits(img, bx)
                pr = (F.interpolate(lg[:, None], (h, w), mode="bilinear", align_corners=False)[:, 0] > 0).cpu().numpy()
                for p, g in zip(pr, ms):
                    ious.append(float((p & (g > 0)).sum()) / max(1.0, float((p | (g > 0)).sum())))
        return float(np.mean(ious))

    hist = [{"epoca": 0, "val_iou_caja_exacta": evaluar(val, False), "val_iou_caja_ruido": evaluar(val, True)}]
    print(hist[-1], flush=True)
    best, salida = hist[0]["val_iou_caja_ruido"], f"{D}/sam_ajustado"
    opt = torch.optim.AdamW(entrenables, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epocas * len(train))
    rng = random.Random(0); t0 = time.time()
    for ep in range(1, epocas + 1):
        model.train(); rng.shuffle(train); tot = 0.0
        for img, polys in train:
            if rng.random() < 0.5:
                img = img[:, ::-1].copy(); polys = [np.c_[1 - p[:, 0], p[:, 1]] for p in polys]
            if rng.random() < 0.8:                       # brillo / contraste
                img = np.clip(img.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-25, 25), 0, 255).astype(np.uint8)
            h, w = img.shape[:2]
            ms, bx = gt(polys, w, h)
            if not ms:
                continue
            lg, _ = logits(img, [jitter(b, w, h, rng) for b in bx])
            tgt = torch.from_numpy(np.stack([cv2.resize(m.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA) for m in ms])).to(dev)
            tgt = (tgt > 0.5).float()
            pr = torch.sigmoid(lg)
            dice = 1 - (2 * (pr * tgt).sum((1, 2)) + 1) / (pr.sum((1, 2)) + tgt.sum((1, 2)) + 1)
            loss = F.binary_cross_entropy_with_logits(lg, tgt) + dice.mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(entrenables, 1.0); opt.step(); sched.step()
            tot += float(loss)
        r = {"epoca": ep, "loss": tot / len(train), "val_iou_caja_exacta": evaluar(val, False), "val_iou_caja_ruido": evaluar(val, True)}
        hist.append(r); print(r, flush=True)
        if r["val_iou_caja_ruido"] > best:
            best = r["val_iou_caja_ruido"]
            shutil.rmtree(salida, ignore_errors=True)
            model.save_pretrained(salida); proc.save_pretrained(salida)
            open(f"{salida}/epoca.txt", "w").write(str(ep))
            volumen.commit()
    if not os.path.exists(salida):                      # ninguna época superó al zero-shot: se guarda SAM sin ajustar
        model = Sam2Model.from_pretrained(SAM_ID, cache_dir=f"{D}/hf"); model.save_pretrained(salida); proc.save_pretrained(salida)
        open(f"{salida}/epoca.txt", "w").write("0")
    volumen.commit()
    return {"acuerdo_postproceso": acuerdo, "historial": hist, "mejor_val_iou_ruido": best,
            "epoca_elegida": int(open(f"{salida}/epoca.txt").read()), "minutos": round((time.time() - t0) / 60, 1)}


@app.local_entrypoint()
def sam(epocas: int = 25):
    import json
    r = ajustar_sam.remote(epocas)
    os.makedirs(os.path.join(AQUI, "yolosam"), exist_ok=True)
    json.dump(r, open(os.path.join(AQUI, "yolosam", "sam.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in r.items() if k != "historial"}, indent=1))


# ---------------------------------------------------------------------------------------------------------------------
# 5) Descarga de pesos (solo pesos y métricas: ninguna imagen de SVRDD sale del volumen)
@app.local_entrypoint()
def descargar():
    import subprocess, sys
    dst = os.path.join(AQUI, "yolosam")
    os.makedirs(dst, exist_ok=True)
    for nombre in VARIANTES:
        subprocess.run([sys.executable, "-m", "modal", "volume", "get", "--force", "bachescan-yolosam",
                        f"runs/{nombre}/weights/best.pt", os.path.join(dst, f"det_{nombre}.pt")], check=True)
    subprocess.run([sys.executable, "-m", "modal", "volume", "get", "--force", "bachescan-yolosam", "sam_ajustado", dst], check=True)
    print("Pesos en", dst, ":", sorted(os.listdir(dst)))


# ---------------------------------------------------------------------------------------------------------------------
# 6) Comparación en el dominio street view: cajas de cada modelo en la prueba de SVRDD (75 con bache + 75 sin bache).
#    Solo se pueden medir cajas (SVRDD no tiene máscaras). Umbral de operación de cada modelo = el validado.
imagen_cmp = imagen.add_local_file(os.path.join(os.path.dirname(AQUI), "models", "pothole_yolo11n_seg.pt"), "/root/m/yolo11n.pt") \
                   .add_local_file(os.path.join(os.path.dirname(AQUI), "models", "pothole_mask_rcnn_v1.pt"), "/root/m/maskrcnn.pt")


@app.function(image=imagen_cmp, gpu="A100-40GB", cpu=8, memory=32768, volumes={D: volumen}, timeout=3600)
def comparar_svrdd_remoto() -> dict:
    import glob, cv2, numpy as np, torch
    from ultralytics import YOLO
    from torchvision.models import resnet50
    from torchvision.models.detection import MaskRCNN
    from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
    from torchvision.ops import misc as misc_nn_ops, box_iou

    bb = _resnet_fpn_extractor(resnet50(weights=None, norm_layer=misc_nn_ops.FrozenBatchNorm2d), 3)
    mrcnn = MaskRCNN(bb, num_classes=2, min_size=640, max_size=640)
    for m in mrcnn.modules():
        if isinstance(m, misc_nn_ops.FrozenBatchNorm2d):
            m.eps = 0.0
    mrcnn.load_state_dict(torch.load("/root/m/maskrcnn.pt", map_location="cpu", weights_only=True))
    mrcnn = mrcnn.cuda().eval()
    yolos = {"yolo11n_seg": YOLO("/root/m/yolo11n.pt"), "yolo11s_ours_det": YOLO(f"{D}/runs/yolo11s_ours/weights/best.pt"),
             "yolo11m_mix_det (YOLO+SAM)": YOLO(f"{D}/runs/yolo11m_mix/weights/best.pt")}
    oper = {"yolo11n_seg": 0.35, "maskrcnn": 0.80, "yolo11s_ours_det": 0.40, "yolo11m_mix_det (YOLO+SAM)": 0.40}

    imgs = sorted(glob.glob(f"{D}/det/svrdd_test/images/*"))
    gts = []
    for f in imgs:
        h, w = cv2.imread(f).shape[:2]
        lab = f.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        b = [list(map(float, l.split()[1:5])) for l in open(lab).read().splitlines() if l.strip()]
        gts.append(torch.tensor([[(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h] for x, y, bw, bh in b]).reshape(-1, 4))

    def predict(name, img):
        if name == "maskrcnn":
            x = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255).cuda()
            with torch.no_grad():
                o = mrcnn([x])[0]
            k = o["scores"] >= 0.05
            return o["boxes"][k].cpu(), o["scores"][k].cpu()
        r = yolos[name].predict(img, conf=0.05, imgsz=640, verbose=False)[0]
        return r.boxes.xyxy.cpu(), r.boxes.conf.cpu()

    def ap(rows, ngt, thr):
        rows = sorted(rows, key=lambda r: -r[0]); tps = []
        used = {}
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

    out = {}
    ngt = sum(len(g) for g in gts)
    for name in ["yolo11n_seg", "maskrcnn", "yolo11s_ours_det", "yolo11m_mix_det (YOLO+SAM)"]:
        rows = []
        for i, f in enumerate(imgs):
            bx, sc = predict(name, cv2.imread(f))
            ious = box_iou(bx, gts[i]).numpy() if len(bx) and len(gts[i]) else np.zeros((len(bx), 0))
            rows += [(float(sc[k]), i, list(ious[k])) for k in range(len(bx))]
        ap50, _ = ap(rows, ngt, 0.5)
        ap5095 = float(np.mean([ap(rows, ngt, t)[0] for t in np.arange(0.5, 0.96, 0.05)]))
        op = [r for r in rows if r[0] >= oper[name]]
        _, tps = ap(op, ngt, 0.5)
        tp = sum(tps); P = tp / len(op) if op else 0.0; R = tp / ngt
        out[name] = {"conf": oper[name], "P": P, "R": R, "F1": 2 * P * R / (P + R) if P + R else 0.0, "AP50": ap50, "AP50_95": ap5095,
                     "falsos_positivos_en_imagenes_sin_bache": sum(1 for r in op if len(gts[r[1]]) == 0)}
    return {"n_imagenes": len(imgs), "n_baches": ngt, "resultados": out}


@app.local_entrypoint()
def comparar_svrdd():
    import json
    r = comparar_svrdd_remoto.remote()
    json.dump(r, open(os.path.join(AQUI, "yolosam", "comparacion_svrdd.json"), "w"), indent=1)
    print(json.dumps(r, indent=1))
