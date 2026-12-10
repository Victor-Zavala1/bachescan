"""
Two-stage pothole segmenter: a YOLO11 detector proposes boxes and SAM 2.1 turns each box into a mask.

The detector only needs boxes, so it can be trained on large street-level box datasets (SVRDD); SAM 2.1, whose mask
decoder was fine-tuned on the pothole masks (training/modal_yolo_sam.py), draws the outline. The confidence of each
instance is the detector's, so the operating threshold is chosen on validation exactly as for the other models.
"""
import logging
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np

from inference.streetview_segmenter import StreetViewPotholeSegmenter

logger = logging.getLogger(__name__)


class YoloSamSegmenter(StreetViewPotholeSegmenter):
    def __init__(self, det_weights: str, sam_dir: str, conf: float = 0.35, iou: float = 0.5, device: Optional[str] = None,
                 imgsz: int = 640, tta: bool = False, tile: int = 0, extra=None):
        """imgsz: detector input size; tta: flip/scale test-time augmentation; tile > 0: also run the detector on
        overlapping tile x tile windows (small distant potholes); extra: optional second segmenter whose boxes are
        fused with the detector's (weighted box fusion)."""
        self.sam_dir = sam_dir
        self.sam = self.processor = None
        self.imgsz, self.tta, self.tile, self.extra = imgsz, tta, tile, extra
        super().__init__(weights=det_weights, conf=conf, iou=iou, device=device, kind="yolo")

    def _load(self) -> None:
        super()._load()
        if self.model is None:
            return
        try:
            import torch
            from transformers import Sam2Model, Sam2Processor
            dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
            self.processor = Sam2Processor.from_pretrained(self.sam_dir, local_files_only=True)
            self.sam = Sam2Model.from_pretrained(self.sam_dir, local_files_only=True, dtype=dtype).to(self.device).eval()
            logger.info(f"SAM 2.1 loaded from {self.sam_dir} on {self.device}.")
        except Exception as e:  # pragma: no cover - depends on local weights
            logger.error(f"Could not load SAM from '{self.sam_dir}': {e}")
            self.model, self.load_error = None, str(e)

    def _predict(self, image_bgr: np.ndarray, conf: float, dx: int = 0, dy: int = 0):
        r = self.model.predict(source=image_bgr, conf=conf, iou=self.iou, device=self.device, imgsz=self.imgsz,
                               augment=self.tta, quantize=16 if self.half else None, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        out = []
        for b in r.boxes:
            if self.is_pothole_model and "pothole" not in str(r.names[int(b.cls[0])]).lower():
                continue
            x1, y1, x2, y2 = (float(c) for c in b.xyxy[0].cpu().numpy())
            out.append((float(b.conf[0]), (x1 + dx, y1 + dy, x2 + dx, y2 + dy)))
        return out

    def _boxes(self, image_bgr: np.ndarray, conf: float) -> List[Tuple[float, Tuple[float, float, float, float]]]:
        from inference.box_fusion import merge_tiled, tile_windows, weighted_box_fusion
        out = self._predict(image_bgr, conf)
        wins = tile_windows(image_bgr.shape[1], image_bgr.shape[0], self.tile)
        if wins:
            for x1, y1, x2, y2 in wins:
                out += self._predict(image_bgr[y1:y2, x1:x2], conf, x1, y1)
            out = merge_tiled(out)
        if self.extra is not None:
            other = [(sc, b) for sc, _, b in self.extra._raw(image_bgr, conf)]
            out = [d for d in weighted_box_fusion([out, other]) if d[0] >= conf]
        return out

    def masks_for_boxes(self, image_bgr: np.ndarray, boxes: List[Tuple[float, float, float, float]]) -> np.ndarray:
        """SAM 2.1 masks (N x H x W, uint8) for the given xyxy boxes, in the image's pixels."""
        import torch
        h, w = image_bgr.shape[:2]
        if not boxes:
            return np.zeros((0, h, w), np.uint8)
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        inp = self.processor(images=rgb, input_boxes=[[list(b) for b in boxes]], return_tensors="pt")
        dtype = next(self.sam.parameters()).dtype
        with torch.no_grad():
            o = self.sam(pixel_values=inp["pixel_values"].to(self.device, dtype),
                         input_boxes=inp["input_boxes"].to(self.device, dtype), multimask_output=False)
        m = self.processor.post_process_masks(o.pred_masks.float().cpu(), inp["original_sizes"])[0]   # N x 1 x H x W
        return m[:, 0].numpy().astype(np.uint8)

    def _raw(self, image_bgr: np.ndarray, conf: float):
        dets = self._boxes(image_bgr, conf)
        masks = self.masks_for_boxes(image_bgr, [b for _, b in dets])
        return [(sc, masks[i], b) for i, (sc, b) in enumerate(dets)]
