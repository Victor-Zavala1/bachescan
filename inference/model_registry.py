"""
Catalogue of the locally trained pothole models and a lazy, thread-safe cache of loaded segmenters.

All weights live in `settings.POTHOLE_MODELS_DIR`; a model is offered only when its file exists. The default confidence
of each model is the threshold chosen on validation in the architecture comparison (paper, Section 5.2), because
confidences are not comparable across architectures.
"""
import logging
import os
import threading
from typing import Any, Dict, List, Optional

from config.settings import settings
from inference.streetview_segmenter import StreetViewPotholeSegmenter, resolve_device

logger = logging.getLogger(__name__)

# mAP@0,5:0,95 de máscara en la partición de prueba (Tabla 9 del paper, media de 2 semillas en una A100).
CATALOG: List[Dict[str, Any]] = [
    {"id": "yolo11n", "file": "pothole_yolo11n_seg.pt", "label": "YOLO11n-seg", "params_M": 2.8, "conf": 0.35,
     "map50_95": 0.197, "note": "Rápido; el más eficiente sin GPU"},
    {"id": "yolo11s", "file": "pothole_yolo11s_seg.pt", "label": "YOLO11s-seg", "params_M": 10.1, "conf": 0.35,
     "map50_95": 0.184, "note": "3,5× más parámetros, sin mejora de exactitud"},
    {"id": "yolo11l", "file": "pothole_yolo11l_seg.pt", "label": "YOLO11l-seg", "params_M": 27.6, "conf": 0.30,
     "map50_95": 0.200, "note": "Grande; exactitud similar a la nano"},
    {"id": "maskrcnn", "file": "pothole_mask_rcnn_v1.pt", "label": "Mask R-CNN R50-FPN", "params_M": 43.9, "conf": 0.80,
     "map50_95": 0.242, "note": "El más exacto; ~2× más lento"},
    # Fusión a nivel de máscara (inference/ensemble.py); su confianza está en la escala de acuerdo, donde 0,5 = umbral
    {"id": "ensemble", "components": ["yolo11n", "maskrcnn"], "label": "Ensamble YOLO11n + Mask R-CNN", "params_M": 46.7,
     "conf": 0.50, "map50_95": None, "note": "Fusiona ambos modelos; más lento que cada uno"},
    # Dos etapas (inference/yolo_sam.py): YOLO11m de detección a 1024 px (cajas; nuestro + SVRDD + RDD2022, detector v2)
    # + SAM 2.1 ajustado (máscaras). Umbral 0,20 e IoU del NMS 0,40 elegidos en la validación de calle (nms_calle.json); en la prueba de calle (868 imágenes de
    # SVRDD y RDD2022, solo cajas) F1 0,592 frente a 0,210 del detector v1 y 0,072 de YOLO11n-seg; AP de máscara 0,202
    # en nuestra prueba (training/detector_v2/, training/modal_detector_v2.py).
    {"id": "yolosam", "file": "pothole_yolo11_det.pt", "sam_dir": "pothole_sam21_bplus", "label": "YOLO11m + SAM 2.1",
     "params_M": 93.4, "conf": 0.20, "iou": 0.40, "imgsz": 1024, "map50_95": 0.202,
     "note": "Detector entrenado con vistas de calle de 6 países (SVRDD + RDD2022) y contorno de SAM 2.1; el mejor en vistas de calle"},
    # Dos etapas con los modelos anteriores (inference/det_crop.py): el mismo detector YOLO11m (cajas y confianza, mismo
    # punto de operación) y, en lugar de SAM, YOLO11-seg o Mask R-CNN aplicados a un recorte alrededor de cada caja.
    # Cajas idénticas a "yolosam"; solo cambia el contorno (training/evaluar_detector_mascaras.py). En nuestra prueba los
    # cuatro dan contornos peores que SAM (F1 0,352-0,468 frente a 0,536): se ofrecen para comparar.
    {"id": "det_yolo11n", "file": "pothole_yolo11_det.pt", "mask_model": "yolo11n", "label": "YOLO11m + YOLO11n-seg",
     "params_M": 22.9, "conf": 0.20, "iou": 0.40, "imgsz": 1024, "map50_95": 0.068,
     "note": "Detector de calle y contorno de YOLO11n-seg en un recorte de cada caja; contornos peores que con SAM"},
    {"id": "det_yolo11s", "file": "pothole_yolo11_det.pt", "mask_model": "yolo11s", "label": "YOLO11m + YOLO11s-seg",
     "params_M": 30.2, "conf": 0.20, "iou": 0.40, "imgsz": 1024, "map50_95": 0.089,
     "note": "Detector de calle y contorno de YOLO11s-seg en un recorte de cada caja; contornos peores que con SAM"},
    {"id": "det_yolo11l", "file": "pothole_yolo11_det.pt", "mask_model": "yolo11l", "label": "YOLO11m + YOLO11l-seg",
     "params_M": 47.7, "conf": 0.20, "iou": 0.40, "imgsz": 1024, "map50_95": 0.092,
     "note": "Detector de calle y contorno de YOLO11l-seg en un recorte de cada caja; contornos peores que con SAM"},
    {"id": "det_maskrcnn", "file": "pothole_yolo11_det.pt", "mask_model": "maskrcnn", "label": "YOLO11m + Mask R-CNN",
     "params_M": 64.0, "conf": 0.20, "iou": 0.40, "imgsz": 1024, "map50_95": 0.112,
     "note": "Detector de calle y contorno de Mask R-CNN en un recorte de cada caja; contornos peores que con SAM"},
]


class ModelRegistry:
    def __init__(self, models_dir: Optional[str] = None):
        self.models_dir = models_dir or settings.POTHOLE_MODELS_DIR
        self._loaded: Dict[str, StreetViewPotholeSegmenter] = {}
        self._locks: Dict[str, threading.Lock] = {}
        self._registry_lock = threading.Lock()

    def path(self, entry: Dict[str, Any]) -> str:
        return os.path.join(self.models_dir, entry["file"])

    def _files(self, entry: Dict[str, Any]) -> List[str]:
        if "components" in entry:
            by_id = {e["id"]: e for e in CATALOG}
            return [self.path(by_id[c]) for c in entry["components"]]
        if "mask_model" in entry:
            by_id = {e["id"]: e for e in CATALOG}
            return [self.path(entry), self.path(by_id[entry["mask_model"]])]
        if "sam_dir" in entry:
            by_id = {e["id"]: e for e in CATALOG}
            fused = [self.path(by_id[entry["fuse_with"]])] if entry.get("fuse_with") else []
            return [self.path(entry), os.path.join(self.models_dir, entry["sam_dir"], "model.safetensors")] + fused
        return [self.path(entry)]

    def available(self) -> List[Dict[str, Any]]:
        return [e for e in CATALOG if all(os.path.exists(f) for f in self._files(e))]

    def default_id(self) -> str:
        ids = [e["id"] for e in self.available()]
        if settings.POTHOLE_SEG_MODEL in ids:
            return settings.POTHOLE_SEG_MODEL
        return ids[0] if ids else "fallback"

    def entry(self, model_id: Optional[str]) -> Dict[str, Any]:
        model_id = model_id or self.default_id()
        for e in self.available():
            if e["id"] == model_id:
                return e
        if model_id == "fallback" or not self.available():
            # No local pothole weights: keep the legacy behaviour (generic weights, flagged as not pothole-specific)
            return {"id": "fallback", "file": settings.POTHOLE_SEG_WEIGHTS, "label": "YOLO11-seg (genérico)",
                    "conf": settings.POTHOLE_SEG_CONF, "note": "Sin pesos de baches en models/"}
        raise KeyError(model_id)

    def get(self, model_id: Optional[str] = None) -> StreetViewPotholeSegmenter:
        e = self.entry(model_id)
        if "components" in e:
            from inference.ensemble import EnsembleSegmenter
            members = [(self.get(c), self.entry(c)["conf"], self.lock(c)) for c in e["components"]]
            with self._registry_lock:
                if e["id"] not in self._loaded:
                    self._loaded[e["id"]] = EnsembleSegmenter(members, conf=e["conf"])
                    self._locks[e["id"]] = threading.Lock()
                return self._loaded[e["id"]]
        if "mask_model" in e:
            from inference.det_crop import DetectorCropSegmenter
            mask_seg, mask_lock = self.get(e["mask_model"]), self.lock(e["mask_model"])   # before the registry lock
            with self._registry_lock:
                if e["id"] not in self._loaded:
                    self._loaded[e["id"]] = DetectorCropSegmenter(self.path(e), mask_seg, mask_lock, conf=e["conf"],
                                                                  iou=e.get("iou", 0.40), imgsz=e.get("imgsz", 1024))
                    self._locks[e["id"]] = threading.Lock()
                return self._loaded[e["id"]]
        # second detector whose boxes are fused with the YOLO boxes (loaded before taking the non-reentrant lock)
        extra = self.get(e["fuse_with"]) if e.get("fuse_with") and e["id"] not in self._loaded else None
        with self._registry_lock:
            seg = self._loaded.get(e["id"])
            if seg is None:
                weights = e["file"] if e["id"] == "fallback" else self.path(e)
                if "sam_dir" in e:
                    from inference.yolo_sam import YoloSamSegmenter
                    seg = YoloSamSegmenter(weights, os.path.join(self.models_dir, e["sam_dir"]), conf=e["conf"], iou=e.get("iou", 0.5),
                                           imgsz=e.get("imgsz", 640), tta=e.get("tta", False), tile=e.get("tile", 0),
                                           extra=extra)
                else:
                    seg = StreetViewPotholeSegmenter(weights=weights, conf=e["conf"])
                self._loaded[e["id"]] = seg
                self._locks[e["id"]] = threading.Lock()
        return seg

    def lock(self, model_id: Optional[str] = None) -> threading.Lock:
        """Ultralytics predictors are not thread-safe: one inference at a time per model."""
        e = self.entry(model_id)
        self.get(e["id"])
        return self._locks[e["id"]]

    def describe(self) -> List[Dict[str, Any]]:
        return [{**{k: e[k] for k in ("id", "label", "params_M", "conf", "map50_95", "note")},
                 "loaded": e["id"] in self._loaded,
                 "size_mb": round(sum(os.path.getsize(f) for f in self._files(e)) / 2 ** 20, 1)} for e in self.available()]


def device_info() -> Dict[str, Any]:
    dev = resolve_device()
    info: Dict[str, Any] = {"device": dev, "cuda": dev.startswith("cuda"), "half": settings.INFERENCE_HALF and dev.startswith("cuda")}
    try:
        import torch
        info["torch"] = torch.__version__
        if info["cuda"]:
            idx = torch.device(dev).index or 0
            p = torch.cuda.get_device_properties(idx)
            info.update(gpu=p.name, vram_gb=round(p.total_memory / 2 ** 30, 1), cuda_version=torch.version.cuda,
                        vram_used_gb=round(torch.cuda.memory_allocated(idx) / 2 ** 30, 2))
    except Exception as e:  # pragma: no cover
        info["error"] = str(e)
    return info


registry = ModelRegistry()
