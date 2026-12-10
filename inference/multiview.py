"""
Detailed analysis: small potholes become large enough for the model by analysing several zoomed sub-views.

* Street View ("zoom virtual"): the view is split into a k x k grid; each cell is requested again from the Static API as a
  narrower view (its own heading, pitch and FOV), which brings real extra resolution from the panorama. Detections are
  measured in their own sub-view (exact geometry) and their outlines are reprojected into the user's view.
* Uploaded images ("tiling"): the image is cut into overlapping k x k tiles that the model upsamples to its input size.

In both cases the full view is analysed too (it catches potholes larger than a cell), detections cut by an inner cell
border are dropped (the overlapping neighbour or the full view sees them whole), and the full view wins when merging.
With `road_only`, cells that lie entirely above the horizon (sky, facades) are skipped.
Camera convention (same as ViewGeometry): heading clockwise from North, pitch positive up, image y pointing down.
"""
import math
from dataclasses import dataclass, replace
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from inference.streetview_segmenter import PotholeSegment, ViewGeometry

GRID = {1: 1, 4: 2, 9: 3}           # detail level (number of sub-views) -> grid size k
OVERLAP = 1.2                       # sub-views / tiles are 20 % larger than their cell, so cells overlap


@dataclass(frozen=True)
class Pose:
    heading: float      # degrees
    pitch: float        # degrees
    fov: float          # horizontal FOV, degrees
    width: int
    height: int

    @property
    def f(self) -> float:
        return (self.width / 2.0) / math.tan(math.radians(self.fov) / 2.0)


def _axes(heading: float, pitch: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Camera right, down and forward unit vectors in (East, North, Up)."""
    th, ph = math.radians(heading), math.radians(pitch)
    fwd = np.array([math.cos(ph) * math.sin(th), math.cos(ph) * math.cos(th), math.sin(ph)])
    right = np.array([math.cos(th), -math.sin(th), 0.0])
    up = np.array([-math.sin(ph) * math.sin(th), -math.sin(ph) * math.cos(th), math.cos(ph)])
    return right, -up, fwd


def pixel_to_dir(pose: Pose, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """World direction (N x 3) of pixels (u, v) of a view."""
    r, d, f = _axes(pose.heading, pose.pitch)
    xn = (np.asarray(u, float) - pose.width / 2.0) / pose.f
    yn = (np.asarray(v, float) - pose.height / 2.0) / pose.f
    return xn[:, None] * r + yn[:, None] * d + f


def dir_to_pixel(pose: Pose, dirs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pixels of world directions in a view; `ok` is False for directions behind the camera."""
    r, d, f = _axes(pose.heading, pose.pitch)
    z = dirs @ f
    ok = z > 1e-6
    zs = np.where(ok, z, 1.0)
    uv = np.stack([pose.width / 2.0 + pose.f * (dirs @ r) / zs, pose.height / 2.0 + pose.f * (dirs @ d) / zs], axis=1)
    return uv, ok


def heading_pitch(direction: np.ndarray) -> Tuple[float, float]:
    e, n, u = direction
    return math.degrees(math.atan2(e, n)) % 360.0, math.degrees(math.atan2(u, math.hypot(e, n)))


def subview_poses(view: Pose, detail: int, road_only: bool = True) -> List[Pose]:
    """Sub-views covering a k x k grid of the view; cells whose lowest edge is at or above the horizon are skipped."""
    k = GRID[detail]
    if k == 1:
        return [view]
    fov = math.degrees(2 * math.atan(math.tan(math.radians(view.fov) / 2) / k * OVERLAP))
    fov = max(10.0, min(120.0, fov))
    poses = []
    for j in range(k):                       # rows, top to bottom
        for i in range(k):
            uc, vc = view.width * (i + 0.5) / k, view.height * (j + 0.5) / k
            if road_only:
                low = pixel_to_dir(view, np.array([uc]), np.array([view.height * (j + 1) / k]))[0]
                if low[2] >= 0:              # the cell's lowest ray does not reach the ground
                    continue
            h, p = heading_pitch(pixel_to_dir(view, np.array([uc]), np.array([vc]))[0])
            poses.append(Pose(h, p, fov, view.width, view.height))
    return poses


def reproject_segment(seg: PotholeSegment, src: Pose, dst: Pose) -> Optional[PotholeSegment]:
    """Outline and box of a sub-view detection, expressed in the user's view. Measurements are kept as measured."""
    pts = np.array(seg.polygon, float)
    uv, ok = dir_to_pixel(dst, pixel_to_dir(src, pts[:, 0], pts[:, 1]))
    if not ok.all():
        return None
    uv[:, 0] = np.clip(uv[:, 0], 0, dst.width - 1)
    uv[:, 1] = np.clip(uv[:, 1], 0, dst.height - 1)
    x1, y1 = uv.min(0)
    x2, y2 = uv.max(0)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    extra = {k: v for k, v in seg.extra.items() if k != "mask"}          # the mask is in the sub-view's pixels
    return replace(seg, polygon=[(float(x), float(y)) for x, y in uv], bbox=(float(x1), float(y1), float(x2), float(y2)),
                   extra=extra)


def tile_boxes(width: int, height: int, detail: int, geometry: Optional[ViewGeometry] = None,
               road_only: bool = True) -> List[Tuple[int, int, int, int]]:
    """Overlapping pixel tiles (x1, y1, x2, y2) of an uploaded image; with a pose, tiles above the horizon are skipped."""
    k = GRID[detail]
    if k == 1:
        return [(0, 0, width, height)]
    tw, th = width / k * OVERLAP, height / k * OVERLAP
    boxes = []
    for j in range(k):
        for i in range(k):
            cx, cy = width * (i + 0.5) / k, height * (j + 0.5) / k
            x1, y1 = int(max(0, cx - tw / 2)), int(max(0, cy - th / 2))
            x2, y2 = int(min(width, cx + tw / 2)), int(min(height, cy + th / 2))
            if road_only and geometry is not None:
                yn = (y2 - 1 - height / 2.0) / geometry.fy
                a = geometry.depression
                if math.sin(a) + yn * math.cos(a) <= 1e-3:      # tile's lowest row does not reach the ground
                    continue
            boxes.append((x1, y1, x2, y2))
    return boxes


def polygon_mask(polygon: Sequence[Tuple[float, float]], width: int, height: int) -> np.ndarray:
    m = np.zeros((height, width), np.uint8)
    cv2.fillPoly(m, [np.round(np.array(polygon)).astype(np.int32)], 1)
    return m


def _iou_contain(a, b) -> Tuple[float, float]:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa, ab = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    union = aa + ab - inter
    return (inter / union if union > 0 else 0.0), (inter / min(aa, ab) if min(aa, ab) > 0 else 0.0)


def cut_by_border(seg: PotholeSegment, width: int, height: int, inner: Tuple[bool, bool, bool, bool] = (True,) * 4,
                  margin: float = 2.0) -> bool:
    """True when the detection touches an inner border (left, top, right, bottom) of its cell: it is probably truncated."""
    x1, y1, x2, y2 = seg.bbox
    return ((inner[0] and x1 <= margin) or (inner[1] and y1 <= margin) or
            (inner[2] and x2 >= width - 1 - margin) or (inner[3] and y2 >= height - 1 - margin))


def merge(segments: Iterable[PotholeSegment], iou_thr: float = 0.3, contain_thr: float = 0.5,
          primary: Iterable[PotholeSegment] = ()) -> List[PotholeSegment]:
    """Greedy suppression across overlapping views. `primary` (full-view detections) are kept first; then the rest by
    confidence, skipping any that overlaps an already kept one."""
    def same(a, b) -> bool:
        iou, contain = _iou_contain(a.bbox, b.bbox)
        return iou >= iou_thr or contain >= contain_thr

    kept: List[PotholeSegment] = []
    for s in sorted(primary, key=lambda s: -s.confidence):
        if not any(same(s, k) for k in kept):
            kept.append(s)
    for s in sorted(segments, key=lambda s: -s.confidence):
        if not any(same(s, k) for k in kept):
            kept.append(s)
    return kept
