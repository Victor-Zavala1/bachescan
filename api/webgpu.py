"""
Browser (WebGPU) inference support.

* GET  /webgpu/manifest         detector(s) exported to ONNX that the browser can run with ONNX Runtime Web + WebGPU, and
                                SAM 2.1 (encoder + fine-tuned decoder, training/exportar_sam_onnx.py) for the outline, in
                                FP16 (GPUs with shader-f16) and FP32.
* Evaluation harness (only when the WEBGPU_EVAL_DIR environment variable points to a YOLO dataset with
  images/<split> and labels/<split>): the page /app/eval_webgpu.html lists the images, runs the detector in the browser
  and posts the raw (pre-NMS) candidates back; training/evaluar_nms_webgpu.py then sweeps the NMS IoU threshold.
  Results go to WEBGPU_EVAL_OUT (default data/eval_webgpu.json). Disabled -> 404, so nothing of the dataset is exposed.
"""
import json
import os
import re
from typing import Any, Dict, List

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import FileResponse

from config.settings import settings

router = APIRouter(tags=["WebGPU"])

WEB_MODELS = [
    # Detector v2 (YOLO11m, 1024 px, SVRDD + RDD2022). conf e iou del NMS elegidos en la validación de calle
    # (training/detector_v2/nms_calle.json); en nuestras fotos (WebGPU, nms_webgpu.json) IoU 0,30-0,50 empatan en F1.
    {"id": "m1024", "file": "pothole_det_m1024.onnx", "label": "YOLO11m detector (1024 px)", "imgsz": 1024,
     "conf": 0.20, "iou": 0.40},
]
# SAM 2.1 hiera-base+ con el decodificador ajustado (models/pothole_sam21_bplus), exportado a ONNX
WEB_SAM = {"id": "sam21", "label": "SAM 2.1 (contorno)", "encoder": "sam_encoder", "decoder": "sam_decoder"}
_NAME = re.compile(r"^[\w.\-]+$")
_SPLITS = ("val", "test")


def _models_dir() -> str:
    return os.path.join(settings.POTHOLE_MODELS_DIR, "web")


@router.get("/webgpu/manifest")
def manifest() -> Dict[str, Any]:
    out = []
    for m in WEB_MODELS:
        p = os.path.join(_models_dir(), m["file"])
        if os.path.exists(p):
            out.append({**m, "url": f"/webmodels/{m['file']}", "size_mb": round(os.path.getsize(p) / 2 ** 20, 1)})
    sam = {}
    for prec, suf in (("fp16", "_fp16"), ("fp32", "")):
        pe = os.path.join(_models_dir(), WEB_SAM["encoder"] + suf + ".onnx")
        pd = os.path.join(_models_dir(), WEB_SAM["decoder"] + suf + ".onnx")
        if os.path.exists(pe) and os.path.exists(pd):
            sam[prec] = {"id": f"{WEB_SAM['id']}_{prec}", "encoder_url": f"/webmodels/{os.path.basename(pe)}",
                         "decoder_url": f"/webmodels/{os.path.basename(pd)}",
                         "size_mb": round((os.path.getsize(pe) + os.path.getsize(pd)) / 2 ** 20, 1)}
    return {"models": out, "sam": {"label": WEB_SAM["label"], **sam} if sam else None, "eval_enabled": bool(_eval_dir())}


def _eval_dir() -> str:
    d = os.environ.get("WEBGPU_EVAL_DIR", "")
    return d if d and os.path.isdir(os.path.join(d, "images")) else ""


def _need_eval() -> str:
    d = _eval_dir()
    if not d:
        raise HTTPException(404, "Evaluación WebGPU desactivada (falta WEBGPU_EVAL_DIR)")
    return d


@router.get("/webgpu/eval/list")
def eval_list() -> List[Dict[str, str]]:
    d = _need_eval()
    out = []
    for split in _SPLITS:
        folder = os.path.join(d, "images", split)
        if os.path.isdir(folder):
            out += [{"split": split, "name": f} for f in sorted(os.listdir(folder))
                    if f.lower().endswith((".jpg", ".jpeg", ".png")) and _NAME.match(f)]
    return out


@router.get("/webgpu/eval/image/{split}/{name}")
def eval_image(split: str, name: str):
    d = _need_eval()
    if split not in _SPLITS or not _NAME.match(name):
        raise HTTPException(400, "nombre inválido")
    p = os.path.join(d, "images", split, name)
    if not os.path.isfile(p):
        raise HTTPException(404, "no existe")
    return FileResponse(p)


@router.post("/webgpu/eval/result")
def eval_result(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    _need_eval()
    out = os.environ.get("WEBGPU_EVAL_OUT", os.path.join("data", "eval_webgpu.json"))
    if payload.get("mode") == "sam":          # contornos de SAM 2.1 (training/evaluar_sam_webgpu.py)
        out = os.path.splitext(out)[0] + "_sam.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf8") as f:
        json.dump(payload, f)
    return {"saved": out, "images": len(payload.get("images", []))}
