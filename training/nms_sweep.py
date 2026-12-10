"""NMS IoU sweep on pre-NMS candidates (shared by the WebGPU evaluation and the street-view one on Modal).

Greedy NMS keeps the best box and drops the others with IoU > thr (torchvision.ops.nms / ONNX web client). A lower-score
box can never remove a higher one, so "NMS, then confidence filter" equals "filter, then NMS": NMS is run once per IoU
threshold on all candidates and confidence thresholds just filter its output.
"""
import numpy as np

IOU_GRID = np.round(np.arange(0.30, 0.91, 0.05), 2)
CONF_GRID = np.round(np.arange(0.05, 0.91, 0.05), 2)
MATCH_IOUS = np.arange(0.5, 0.96, 0.05)


def iou_matrix(a, b):
    a = np.asarray(a, float).reshape(-1, 4); b = np.asarray(b, float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / np.maximum(1e-9, ar(a)[:, None] + ar(b)[None, :] - inter)


def nms(boxes, scores, thr, max_det=300):
    boxes = np.asarray(boxes, float).reshape(-1, 4); scores = np.asarray(scores, float)
    order = np.argsort(-scores, kind="stable")
    keep, dead = [], np.zeros(len(order), bool)
    m = iou_matrix(boxes[order], boxes[order])
    for i in range(len(order)):
        if dead[i]:
            continue
        keep.append(order[i])
        if len(keep) >= max_det:
            break
        dead |= m[i] > thr
    return np.array(keep, int)


def after_nms(images, thr):
    """images: [{"boxes": Nx4, "scores": N, "gt": Mx4}] -> same with only the kept boxes."""
    out = []
    for im in images:
        k = nms(im["boxes"], im["scores"], thr) if len(im["scores"]) else np.zeros(0, int)
        out.append({"boxes": np.asarray(im["boxes"]).reshape(-1, 4)[k], "scores": np.asarray(im["scores"])[k], "gt": im["gt"]})
    return out


def _greedy_tp(boxes, scores, gt, thr):
    order = np.argsort(-scores, kind="stable")
    m = iou_matrix(boxes[order], gt)
    used, tp = set(), []
    for i in range(len(order)):
        j = None
        if m.shape[1]:
            for jj in np.argsort(-m[i]):
                if jj not in used and m[i, jj] >= thr:
                    j = jj
                    break
        tp.append(j is not None)
        if j is not None:
            used.add(j)
    return scores[order], np.array(tp, bool)


def counts(images, conf, thr=0.5):
    """Per image (tp, n_pred, n_gt) at a confidence threshold (for bootstrap)."""
    c = []
    for im in images:
        k = im["scores"] >= conf
        _, tp = _greedy_tp(im["boxes"][k], im["scores"][k], im["gt"], thr)
        c.append((int(tp.sum()), int(k.sum()), len(im["gt"])))
    return np.array(c).reshape(-1, 3)


def prf(c):
    tp, npred, ngt = c.sum(0)
    p = tp / npred if npred else 0.0
    r = tp / ngt if ngt else 0.0
    return float(p), float(r), float(2 * p * r / (p + r) if p + r else 0.0)


def ap(images, thr):
    sc, tps, ngt = [], [], 0
    for im in images:
        s, tp = _greedy_tp(im["boxes"], im["scores"], im["gt"], thr)
        sc.append(s); tps.append(tp); ngt += len(im["gt"])
    sc = np.concatenate(sc) if sc else np.zeros(0); tp = np.concatenate(tps) if tps else np.zeros(0, bool)
    if not len(sc) or not ngt:
        return 0.0
    o = np.argsort(-sc, kind="stable"); tp = tp[o]
    rec = np.cumsum(tp) / ngt; prec = np.cumsum(tp) / (np.arange(len(tp)) + 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    idx = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
    return float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx]))


def summary(images, conf):
    p, r, f = prf(counts(images, conf))
    return {"conf": float(conf), "P": p, "R": r, "F1": f, "AP50": ap(images, 0.5),
            "AP50_95": float(np.mean([ap(images, t) for t in MATCH_IOUS])),
            "dets_per_image": float(np.mean([(im["scores"] >= conf).sum() for im in images]))}


def sweep(val, test, iou_grid=IOU_GRID, conf_grid=CONF_GRID):
    """For each NMS IoU: best-F1 confidence on val, metrics on val and test at that confidence."""
    rows = []
    for thr in iou_grid:
        v, t = after_nms(val, thr), after_nms(test, thr)
        best = max((summary(v, c) for c in conf_grid), key=lambda s: (round(s["F1"], 4), s["conf"]))
        rows.append({"nms_iou": float(thr), "val": best, "test": summary(t, best["conf"]), "_v": v, "_t": t})
    return rows


def boot_diff(ca, cb, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(ca), len(ca))
        d.append(prf(cb[i])[2] - prf(ca[i])[2])
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]
