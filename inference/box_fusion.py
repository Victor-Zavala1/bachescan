"""Box utilities for the YOLO + SAM detector: tiled (SAHI-style) inference windows, NMS and weighted box fusion."""
from typing import List, Sequence, Tuple

import numpy as np

Box = Tuple[float, float, float, float]
Det = Tuple[float, Box]                     # (score, xyxy)


def tile_windows(w: int, h: int, tile: int, overlap: float = 0.25) -> List[Tuple[int, int, int, int]]:
    """Overlapping square windows (x1, y1, x2, y2) covering the image; empty if the image already fits in one tile."""
    if tile <= 0 or (w <= tile and h <= tile):
        return []
    step = max(1, int(tile * (1 - overlap)))

    def starts(n):
        if n <= tile:
            return [0]
        s = list(range(0, n - tile, step))
        return s + [n - tile]

    return [(x, y, min(w, x + tile), min(h, y + tile)) for y in starts(h) for x in starts(w)]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / np.maximum(1e-9, area(a)[:, None] + area(b)[None, :] - inter)


def ios_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over the smaller box: merges a pothole cut in two by a tile border with the full one."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / np.maximum(1e-9, np.minimum(area(a)[:, None], area(b)[None, :]))


def merge_tiled(dets: Sequence[Det], thr: float = 0.6) -> List[Det]:
    """Greedy NMS by intersection-over-smaller: keeps the highest-scoring box and expands it to cover what it absorbs."""
    if not dets:
        return []
    order = sorted(dets, key=lambda d: -d[0])
    boxes = np.array([d[1] for d in order], float)
    m = ios_matrix(boxes, boxes)
    used = np.zeros(len(order), bool)
    out = []
    for i in range(len(order)):
        if used[i]:
            continue
        grp = [j for j in range(i, len(order)) if not used[j] and m[i, j] >= thr]
        used[grp] = True
        g = boxes[grp]
        out.append((order[i][0], (float(g[:, 0].min()), float(g[:, 1].min()), float(g[:, 2].max()), float(g[:, 3].max()))))
    return out


def weighted_box_fusion(per_model: Sequence[Sequence[Det]], weights: Sequence[float] = None, iou_thr: float = 0.55) -> List[Det]:
    """Weighted box fusion (Solovyev et al., 2021) of several detectors' boxes.

    Boxes of different models that overlap (IoU >= iou_thr) are averaged weighted by score; the fused score is the
    weighted mean score times (models that found it / models), so a box seen by only one model is down-weighted.
    """
    n = len(per_model)
    weights = list(weights or [1.0] * n)
    allb = sorted(((s * weights[k], k, np.array(b, float)) for k, ds in enumerate(per_model) for s, b in ds), key=lambda t: -t[0])
    clusters: List[list] = []
    fused: List[np.ndarray] = []
    for s, k, b in allb:
        best, bj = iou_thr, None
        if fused:
            ious = iou_matrix(b[None], np.array(fused))[0]
            j = int(np.argmax(ious))
            if ious[j] >= best:
                bj = j
        if bj is None:
            clusters.append([(s, k, b)]); fused.append(b.copy())
        else:
            clusters[bj].append((s, k, b))
            sc = np.array([c[0] for c in clusters[bj]])
            fused[bj] = (np.array([c[2] for c in clusters[bj]]) * sc[:, None]).sum(0) / max(1e-9, sc.sum())
    out = []
    for c, b in zip(clusters, fused):
        models = {k for _, k, _ in c}
        score = float(np.mean([s for s, _, _ in c])) * len(models) / n
        out.append((score, tuple(float(v) for v in b)))
    return sorted(out, key=lambda d: -d[0])
