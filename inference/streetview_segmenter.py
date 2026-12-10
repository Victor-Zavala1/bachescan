import logging
import math
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict, Any

import cv2
import numpy as np

from config.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class ViewGeometry:
    """Pose and optics of a rectilinear Street View crop (same convention as the Static API)."""
    width: int
    height: int
    fov: float            # horizontal field of view in degrees
    heading: float        # degrees clockwise from North
    pitch: float          # degrees, positive looking up (Street View convention)
    cam_lat: Optional[float] = None
    cam_lon: Optional[float] = None
    cam_height_m: float = 2.5

    @property
    def fx(self) -> float:
        return (self.width / 2.0) / math.tan(math.radians(self.fov) / 2.0)

    @property
    def fy(self) -> float:
        return self.fx  # square pixels

    @property
    def depression(self) -> float:
        """Downward tilt of the optical axis in radians (alpha = -pitch)."""
        return math.radians(-self.pitch)


def pixel_to_ground(u: float, v: float, g: ViewGeometry) -> Optional[Tuple[float, float]]:
    """
    Exact ray / flat-ground intersection.
    Returns (forward_m, right_m) on the road plane, or None when the ray does not hit the ground.
        t = h / (sin a + y cos a),  F = t (cos a - y sin a),  X = t x
    """
    xn = (u - g.width / 2.0) / g.fx
    yn = (v - g.height / 2.0) / g.fy
    a = g.depression
    down = math.sin(a) + yn * math.cos(a)
    if down <= 1e-3:
        return None
    t = g.cam_height_m / down
    return t * (math.cos(a) - yn * math.sin(a)), t * xn


def ground_to_latlon(forward_m: float, right_m: float, g: ViewGeometry) -> Tuple[float, float]:
    """Rotates the local (forward, right) offset by the heading and applies the local equirectangular step."""
    th = math.radians(g.heading)
    d_north = forward_m * math.cos(th) - right_m * math.sin(th)
    d_east = forward_m * math.sin(th) + right_m * math.cos(th)
    r = settings.EARTH_RADIUS_M
    lat = g.cam_lat + math.degrees(d_north / r)
    lon = g.cam_lon + math.degrees(d_east / (r * math.cos(math.radians(g.cam_lat))))
    return lat, lon


def mask_ground_area_m2(mask: np.ndarray, g: ViewGeometry, max_range_m: float = 30.0) -> Optional[float]:
    """
    Integrates the per-pixel ground footprint a(u,v) = h^2 / (fx fy (sin a + y cos a)^3)
    over a binary mask. Pixels near/above the horizon (or beyond max_range_m) are ignored.
    """
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    a = g.depression
    yn = (ys.astype(np.float64) - g.height / 2.0) / g.fy
    down = math.sin(a) + yn * math.cos(a)
    ok = down > g.cam_height_m / max_range_m
    if not np.any(ok):
        return None
    area = np.sum(g.cam_height_m ** 2 / (g.fx * g.fy * down[ok] ** 3))
    return float(area)


def severity_from_diameter(diameter_m: Optional[float]) -> str:
    """Diameter bands inspired by ASTM D6433 pothole sizes (depth is not observable from a single view)."""
    if diameter_m is None:
        return "UNKNOWN"
    if diameter_m < 0.45:
        return "LOW"
    if diameter_m < 0.75:
        return "MEDIUM"
    return "CRITICAL"


@dataclass
class PotholeSegment:
    bbox: Tuple[float, float, float, float]
    polygon: List[Tuple[float, float]]
    confidence: float
    area_px: float
    area_m2: Optional[float] = None
    diameter_m: Optional[float] = None
    distance_m: Optional[float] = None
    severity: str = "UNKNOWN"
    lat: Optional[float] = None
    lon: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self, width: int, height: int) -> Dict[str, Any]:
        return {
            "bbox": [round(c, 1) for c in self.bbox],
            "bbox_norm": [round(self.bbox[0] / width, 5), round(self.bbox[1] / height, 5),
                          round(self.bbox[2] / width, 5), round(self.bbox[3] / height, 5)],
            "polygon_norm": [[round(x / width, 5), round(y / height, 5)] for x, y in self.polygon],
            "confidence": round(self.confidence, 4),
            "area_px": round(self.area_px, 1),
            "area_m2": None if self.area_m2 is None else round(self.area_m2, 3),
            "diameter_m": None if self.diameter_m is None else round(self.diameter_m, 2),
            "distance_m": None if self.distance_m is None else round(self.distance_m, 2),
            "severity": self.severity,
            "lat": self.lat,
            "lon": self.lon,
        }


def resolve_device(device: Optional[str] = None) -> str:
    """'auto' -> 'cuda:0' when a CUDA GPU is available, otherwise 'cpu'."""
    device = device or settings.INFERENCE_DEVICE
    if device and device != "auto":
        return device
    try:
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover - torch is a hard dependency of ultralytics
        return "cpu"


def build_mask_rcnn_v1(num_classes: int = 2, imgsz: int = 640):
    """
    Same architecture as maskrcnn_resnet50_fpn(weights="DEFAULT") with a 2-class head, built without downloading
    COCO weights: frozen batch-norm with eps = 0 (torchvision applies overwrite_eps for the COCO_V1 checkpoint).
    """
    from torchvision.models import resnet50
    from torchvision.models.detection import MaskRCNN
    from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
    from torchvision.ops import misc as misc_nn_ops
    backbone = _resnet_fpn_extractor(resnet50(weights=None, norm_layer=misc_nn_ops.FrozenBatchNorm2d), 3)
    model = MaskRCNN(backbone, num_classes=num_classes, min_size=imgsz, max_size=imgsz)
    for m in model.modules():
        if isinstance(m, misc_nn_ops.FrozenBatchNorm2d):
            m.eps = 0.0
    return model


class StreetViewPotholeSegmenter:
    """
    Pothole instance segmenter for Street View crops (YOLO11-seg or Mask R-CNN weights).
    Runs on the full frame (no pre-masking) and, when the view geometry is known,
    georeferences each instance and estimates its physical size on the road plane.
    """

    def __init__(self, weights: Optional[str] = None, conf: float = 0.35, iou: float = 0.5,
                 device: Optional[str] = None, kind: Optional[str] = None):
        self.weights = weights or settings.POTHOLE_SEG_WEIGHTS
        self.kind = kind or ("maskrcnn" if "mask_rcnn" in os.path.basename(self.weights).lower() else "yolo")
        self.conf = conf
        self.iou = iou
        self.device = resolve_device(device)
        self.half = settings.INFERENCE_HALF and self.device.startswith("cuda") and self.kind == "yolo"
        self.model = None
        self.names: Dict[int, str] = {}
        self.is_pothole_model = False
        self.load_error: Optional[str] = None
        self._load()

    def _load(self) -> None:
        try:
            if self.kind == "maskrcnn":
                import torch
                model = build_mask_rcnn_v1()
                model.load_state_dict(torch.load(self.weights, map_location="cpu", weights_only=True))
                self.model = model.to(self.device).eval()
                self.names = {1: "pothole"}
                path = self.weights
            else:
                from ultralytics import YOLO
                path = self.weights if os.path.exists(self.weights) else settings.YOLO_MODEL_PATH
                self.model = YOLO(path)
                self.names = dict(self.model.names)
            self.is_pothole_model = any("pothole" in str(n).lower() for n in self.names.values())
            if not self.is_pothole_model:
                logger.warning(f"Weights '{path}' have no pothole class; results will not be meaningful.")
            logger.info(f"Segmenter loaded from {path} on {self.device} (kind={self.kind}, half={self.half}).")
        except Exception as e:  # pragma: no cover - depends on local weights
            logger.error(f"Could not load segmentation weights '{self.weights}': {e}")
            self.model, self.load_error = None, str(e)

    def warmup(self) -> None:
        """One dummy inference so the first real request does not pay CUDA initialisation."""
        if self.model is not None:
            self._raw(np.zeros((640, 640, 3), np.uint8), 0.99)

    def _raw(self, image_bgr: np.ndarray, conf: float) -> List[Tuple[float, Optional[np.ndarray], Tuple[float, float, float, float]]]:
        """Model-specific inference -> [(confidence, binary mask HxW or None, (x1, y1, x2, y2))]."""
        h, w = image_bgr.shape[:2]
        out = []
        if self.kind == "maskrcnn":
            import torch
            x = torch.from_numpy(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255).to(self.device)
            with torch.no_grad():
                o = self.model([x])[0]
            keep = o["scores"] >= conf
            scores = o["scores"][keep].cpu().numpy()
            boxes = o["boxes"][keep].cpu().numpy()
            masks = (o["masks"][keep, 0] > 0.5).cpu().numpy().astype(np.uint8)
            for sc, b, m in zip(scores, boxes, masks):
                out.append((float(sc), m, tuple(float(c) for c in b)))
            return out
        result = self.model.predict(source=image_bgr, conf=conf, iou=self.iou, device=self.device, quantize=16 if self.half else None,
                                    retina_masks=True, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            return out
        masks = result.masks.data.cpu().numpy() if result.masks is not None else None
        for i, box in enumerate(result.boxes):
            if self.is_pothole_model and "pothole" not in str(result.names[int(box.cls[0])]).lower():
                continue
            m = None
            if masks is not None and i < len(masks):
                m = masks[i].astype(np.float32)
                if m.shape != (h, w):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
                m = (m > 0.5).astype(np.uint8)
            out.append((float(box.conf[0]), m, tuple(float(c) for c in box.xyxy[0].cpu().numpy())))
        return out

    def segment(self, image_bgr: np.ndarray, geometry: Optional[ViewGeometry] = None,
                conf: Optional[float] = None) -> List[PotholeSegment]:
        if self.model is None:
            return []
        h, w = image_bgr.shape[:2]
        segments: List[PotholeSegment] = []
        for score, m, (x1, y1, x2, y2) in self._raw(image_bgr, conf or self.conf):
            mask = np.zeros((h, w), np.uint8) if m is None else m
            poly = None
            if m is not None:
                # Outline = largest external contour of the mask (masks.xy can join disconnected parts with chords)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    c = max(contours, key=cv2.contourArea)
                    c = cv2.approxPolyDP(c, 1.0, True)
                    if len(c) >= 3:
                        poly = c.reshape(-1, 2).astype(np.float32)
            if poly is None:
                poly = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
                cv2.fillPoly(mask, [poly.astype(np.int32)], 1)
            seg = PotholeSegment(bbox=(x1, y1, x2, y2), polygon=[(float(x), float(y)) for x, y in poly],
                                 confidence=score, area_px=float(mask.sum()))
            seg.extra["mask"] = mask.astype(bool)          # full-resolution mask, in this image's pixels (not serialised)
            if geometry is not None:
                self._measure(seg, mask, geometry)
            segments.append(seg)
        return segments

    @staticmethod
    def _measure(seg: PotholeSegment, mask: np.ndarray, g: ViewGeometry) -> None:
        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            return
        # Reference point: horizontal mean and vertical median of the mask pixels
        u, v = float(np.mean(xs)), float(np.percentile(ys, 50))
        ground = pixel_to_ground(u, v, g)
        if ground is None:
            return
        seg.distance_m = math.hypot(*ground)
        seg.area_m2 = mask_ground_area_m2(mask, g)
        if seg.area_m2:
            seg.diameter_m = 2.0 * math.sqrt(seg.area_m2 / math.pi)
        seg.severity = severity_from_diameter(seg.diameter_m)
        if g.cam_lat is not None and g.cam_lon is not None:
            seg.lat, seg.lon = ground_to_latlon(ground[0], ground[1], g)


def draw_segments(image_bgr: np.ndarray, segments: List[PotholeSegment]) -> np.ndarray:
    """Renders masks, boxes and labels (used for the annotated frame returned to the client)."""
    colors = {"LOW": (80, 175, 76), "MEDIUM": (0, 152, 255), "CRITICAL": (54, 67, 244), "UNKNOWN": (0, 215, 255)}
    out = image_bgr.copy()
    overlay = image_bgr.copy()
    for s in segments:
        c = colors.get(s.severity, colors["UNKNOWN"])
        pts = np.array(s.polygon, np.int32)
        cv2.fillPoly(overlay, [pts], c)
    out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)
    for s in segments:
        c = colors.get(s.severity, colors["UNKNOWN"])
        x1, y1, x2, y2 = map(int, s.bbox)
        cv2.polylines(out, [np.array(s.polygon, np.int32)], True, c, 2)
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 2)
        label = f"bache {s.confidence:.0%}"
        if s.diameter_m:
            label += f" ~{s.diameter_m:.2f} m"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), c, -1)
        cv2.putText(out, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out
