"""
Two-stage segmenter with a conventional mask model in place of SAM 2.1.

Stage 1 is the same YOLO11m street-view detector of the YOLO11m + SAM 2.1 model (inference/yolo_sam.py): it gives one
box and the confidence of every pothole. Stage 2 is one of the earlier instance segmentation models (YOLO11n/s/l-seg or
Mask R-CNN, trained only on close-up photographs): it is run on a crop around each box — where the pothole fills most of
the frame, as in its training photos — and the instance that best matches the box (largest IoU between its mask and the
box rectangle) becomes the outline. If no instance matches, the box itself is the outline.

Boxes and confidences are those of the detector, so the operating point (confidence 0.20, NMS IoU 0.40) and the box
metrics on street views are identical to the YOLO11m + SAM 2.1 model; only the masks change.
"""
import logging
import threading
from typing import List, Optional, Tuple

import numpy as np

from inference.yolo_sam import YoloSamSegmenter

logger = logging.getLogger(__name__)

MARGIN = 0.25        # the crop extends the box by 25 % of its width / height on each side
MIN_CROP = 64        # crops never smaller than this (px), so tiny boxes still give the mask model some context
MASK_CONF = 0.05     # low threshold for the mask model: the detector already decided that there is a pothole
MIN_IOU = 0.10       # below this mask/box IoU the mask is ignored and the box is used as the outline


class DetectorCropSegmenter(YoloSamSegmenter):
    def __init__(self, det_weights: str, mask_model, mask_lock: Optional[threading.Lock] = None, conf: float = 0.20,
                 iou: float = 0.40, device: Optional[str] = None, imgsz: int = 1024):
        self.mask_model, self.mask_lock = mask_model, mask_lock or threading.Lock()
        super().__init__(det_weights, sam_dir=None, conf=conf, iou=iou, device=device, imgsz=imgsz)

    def _load(self) -> None:
        # only the detector: the mask model is an already loaded segmenter from the registry
        super(YoloSamSegmenter, self)._load()

    @staticmethod
    def crop_window(box: Tuple[float, float, float, float], w: int, h: int) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        hw = max(bw * (1 + 2 * MARGIN), MIN_CROP) / 2
        hh = max(bh * (1 + 2 * MARGIN), MIN_CROP) / 2
        return (max(0, int(np.floor(cx - hw))), max(0, int(np.floor(cy - hh))),
                min(w, int(np.ceil(cx + hw))), min(h, int(np.ceil(cy + hh))))

    @staticmethod
    def best_mask(cands, box_rect: np.ndarray) -> Optional[np.ndarray]:
        """Mask (in crop pixels) of the candidate with the largest IoU with the box rectangle, or None."""
        best, best_iou = None, MIN_IOU
        area_box = float(box_rect.sum())
        for _, m, _ in cands:
            if m is None:
                continue
            m = m.astype(bool)
            inter = float((m & box_rect).sum())
            iou = inter / max(1.0, float(m.sum()) + area_box - inter)
            if iou > best_iou:
                best, best_iou = m, iou
        return best

    def masks_for_boxes(self, image_bgr: np.ndarray, boxes: List[Tuple[float, float, float, float]]) -> np.ndarray:
        h, w = image_bgr.shape[:2]
        out = np.zeros((len(boxes), h, w), np.uint8)
        for i, box in enumerate(boxes):
            cx1, cy1, cx2, cy2 = self.crop_window(box, w, h)
            crop = image_bgr[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue
            with self.mask_lock:
                cands = self.mask_model._raw(crop, MASK_CONF)
            rect = np.zeros(crop.shape[:2], bool)
            bx1, by1 = int(round(box[0])) - cx1, int(round(box[1])) - cy1
            bx2, by2 = int(round(box[2])) - cx1, int(round(box[3])) - cy1
            rect[max(0, by1):max(0, by2), max(0, bx1):max(0, bx2)] = True
            m = self.best_mask(cands, rect)
            if m is None:
                out[i, max(0, int(box[1])):int(np.ceil(box[3])), max(0, int(box[0])):int(np.ceil(box[2]))] = 1
            else:
                out[i, cy1:cy2, cx1:cx2] = m
        return out
