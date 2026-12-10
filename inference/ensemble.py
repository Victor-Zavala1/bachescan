"""
Ensemble of YOLO11n-seg and Mask R-CNN (mask-level fusion).

Confidences of different architectures are not comparable (validated thresholds: 0.35 for YOLO11n-seg, 0.80 for
Mask R-CNN), so each score is first mapped to an "agreement" scale where the model's own validated threshold becomes 0.5:
    n = 0.5 * s / t            if s <  t
    n = 0.5 + 0.5 (s-t)/(1-t)  if s >= t
Detections of both models are matched by mask IoU >= 0.5. The fused confidence is the mean of n over the models, a
missing model counting 0; the fused mask is Mask R-CNN's when present (the more accurate one in the comparison), else
YOLO's. A pothole that both models see above their thresholds always passes 0.5; one seen by a single model only passes
if that model is very sure.
"""
import threading
from contextlib import ExitStack
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from inference.streetview_segmenter import PotholeSegment, StreetViewPotholeSegmenter, ViewGeometry


def normalise(score: float, thr: float) -> float:
    return 0.5 * score / thr if score < thr else 0.5 + 0.5 * (score - thr) / max(1e-6, 1.0 - thr)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    if not inter:
        return 0.0
    return float(inter) / float(np.logical_or(a, b).sum())


class EnsembleSegmenter:
    """Same interface as StreetViewPotholeSegmenter (segment, warmup, model, names, device, half, conf)."""
    kind = "ensemble"

    def __init__(self, members: Sequence[Tuple[StreetViewPotholeSegmenter, float, threading.Lock]], conf: float = 0.5,
                 match_iou: float = 0.5, low_factor: float = 0.5):
        self.members = list(members)            # (segmenter, validated threshold, its lock), mask-preferred last
        self.conf, self.match_iou, self.low_factor = conf, match_iou, low_factor
        self.names = {1: "pothole"}
        self.is_pothole_model = all(m[0].is_pothole_model for m in self.members)
        self.device = self.members[0][0].device
        self.half = False
        errs = [m[0].load_error for m in self.members if m[0].model is None]
        self.load_error = "; ".join(e or "?" for e in errs) or None
        self.model = None if errs else True

    def warmup(self) -> None:
        for seg, _, lock in self.members:
            with lock:
                seg.warmup()

    def _predict(self, image_bgr: np.ndarray) -> List[List[PotholeSegment]]:
        out = []
        with ExitStack() as stack:                # fixed order: no deadlock with single-model requests
            for seg, thr, lock in self.members:
                stack.enter_context(lock)
                out.append(seg.segment(image_bgr, None, conf=max(0.01, thr * self.low_factor)))
        return out

    def segment(self, image_bgr: np.ndarray, geometry: Optional[ViewGeometry] = None,
                conf: Optional[float] = None) -> List[PotholeSegment]:
        h, w = image_bgr.shape[:2]
        per_model = self._predict(image_bgr)
        thr = [m[1] for m in self.members]
        groups: List[List[Optional[PotholeSegment]]] = []
        for mi, dets in enumerate(per_model):
            for d in sorted(dets, key=lambda d: -d.confidence):
                best, best_iou = None, self.match_iou
                for g in groups:
                    if g[mi] is not None:
                        continue
                    ref = next(x for x in g if x is not None)
                    iou = mask_iou(d.extra["mask"], ref.extra["mask"])
                    if iou >= best_iou:
                        best, best_iou = g, iou
                if best is None:
                    best = [None] * len(self.members)
                    groups.append(best)
                best[mi] = d
        fused = []
        threshold = self.conf if conf is None else conf
        for g in groups:
            score = sum(normalise(d.confidence, thr[i]) for i, d in enumerate(g) if d is not None) / len(g)
            if score < threshold:
                continue
            src = next(d for d in reversed(g) if d is not None)      # mask from the most accurate model present
            s = PotholeSegment(bbox=src.bbox, polygon=src.polygon, confidence=float(score), area_px=src.area_px)
            s.extra["mask"] = src.extra["mask"]
            s.extra["votes"] = [None if d is None else round(d.confidence, 3) for d in g]
            if geometry is not None:
                StreetViewPotholeSegmenter._measure(s, src.extra["mask"].astype(np.uint8), geometry)
            fused.append(s)
        return sorted(fused, key=lambda s: -s.confidence)
