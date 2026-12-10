"""
Optional false-positive filter: drop detections that are not surrounded by road.

A pretrained urban-scene segmenter (SegFormer fine-tuned on Cityscapes, class 0 = road) labels the road surface. The
inside of a pothole is often NOT labelled as road (broken asphalt, water), so the test looks at a ring around the
detection instead: a real pothole is mostly bordered by road, while detections on facades, sidewalks, vehicles or sky
are not. The minimum road fraction of that ring was chosen on the validation split (training/evaluar_mejoras.py).

The model (~55 MB) is downloaded from the Hugging Face Hub on first use and cached locally.
"""
import logging
import math
import threading
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config.settings import settings
from inference.streetview_segmenter import PotholeSegment, resolve_device

logger = logging.getLogger(__name__)
ROAD_CLASS = 0


def detection_mask(seg: PotholeSegment, width: int, height: int) -> np.ndarray:
    """The detection's own mask when it matches the image, else its rasterised outline."""
    m = seg.extra.get("mask")
    if isinstance(m, np.ndarray) and m.shape == (height, width):
        return m
    out = np.zeros((height, width), np.uint8)
    cv2.fillPoly(out, [np.round(np.array(seg.polygon)).astype(np.int32)], 1)
    return out.astype(bool)


def ring_road_fraction(mask: np.ndarray, road: np.ndarray) -> float:
    """Fraction of a ring around the mask that is road. The ring width grows with the pothole (5 to 40 px)."""
    area = float(mask.sum())
    if area == 0:
        return 0.0
    r = int(min(40, max(5, 0.25 * math.sqrt(area))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    ring = cv2.dilate(mask.astype(np.uint8), k).astype(bool) & ~mask
    n = int(ring.sum())
    return float((ring & road).sum()) / n if n else 0.0


class RoadFilter:
    def __init__(self, model_name: Optional[str] = None, min_fraction: Optional[float] = None, device: Optional[str] = None):
        self.model_name = model_name or settings.ROAD_FILTER_MODEL
        self.min_fraction = settings.ROAD_FILTER_MIN_FRACTION if min_fraction is None else min_fraction
        self.device = resolve_device(device)
        self._model = self._proc = None
        self._lock = threading.Lock()
        self.load_error: Optional[str] = None

    def _load(self) -> bool:
        if self._model is not None:
            return True
        try:
            from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
            self._proc = SegformerImageProcessor.from_pretrained(self.model_name)
            self._model = SegformerForSemanticSegmentation.from_pretrained(self.model_name).to(self.device).eval()
            logger.info(f"Road filter loaded: {self.model_name} on {self.device}")
            return True
        except Exception as e:                       # pragma: no cover - needs the network the first time
            self.load_error = str(e)
            logger.error(f"Road filter unavailable: {e}")
            return False

    def road_mask(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        import torch
        with self._lock:
            if not self._load():
                return None
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            x = self._proc(images=rgb, return_tensors="pt")["pixel_values"].to(self.device)
            with torch.no_grad():
                logits = self._model(pixel_values=x).logits
            up = torch.nn.functional.interpolate(logits, size=image_bgr.shape[:2], mode="bilinear", align_corners=False)
            return (up.argmax(1)[0] == ROAD_CLASS).cpu().numpy()

    def apply(self, image_bgr: np.ndarray, segments: List[PotholeSegment],
              road: Optional[np.ndarray] = None) -> Tuple[List[PotholeSegment], int]:
        """Returns (kept, number removed). If the road model cannot load, nothing is removed."""
        if not segments:
            return segments, 0
        road = self.road_mask(image_bgr) if road is None else road
        if road is None:
            return segments, 0
        h, w = image_bgr.shape[:2]
        kept = []
        for s in segments:
            frac = ring_road_fraction(detection_mask(s, w, h), road)
            s.extra["road_ring"] = round(frac, 3)
            if frac >= self.min_fraction:
                kept.append(s)
        return kept, len(segments) - len(kept)


_filter: Optional[RoadFilter] = None


def get_road_filter() -> RoadFilter:
    global _filter
    if _filter is None:
        _filter = RoadFilter()
    return _filter
