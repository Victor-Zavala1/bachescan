"""
Active learning: the user marks each detection as correct or wrong and outlines missed potholes; the corrected view is
written as a YOLO-seg example under FEEDBACK_DIR/<split>/ ("train" for retraining, "test" for a Street View test set).

Every analysis is kept in memory for a short time (image + detections) so that a correction can refer to it by id.
Nothing reaches the disk unless the user saves a correction. Google Street View pixels are never written: for a
Street View analysis only the labels and the view (pano id, heading, pitch, FOV, size) are saved, because the Google
Maps Platform terms restrict storing its imagery; uploaded images are saved with their labels.
"""
import json
import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from config.settings import settings

router = APIRouter(prefix="", tags=["Feedback (active learning)"])

CACHE_SIZE, CACHE_TTL_S = 40, 3600
_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_cache_lock = threading.Lock()
_write_lock = threading.Lock()
_ID_RE = re.compile(r"^[0-9a-f]{32}$")


def remember_analysis(image: Optional[np.ndarray], detections: List[Dict[str, Any]], meta: Dict[str, Any]) -> str:
    """Keeps an analysis for CACHE_TTL_S seconds; returns its id. `image` is None for Street View views."""
    aid = uuid.uuid4().hex
    with _cache_lock:
        _cache[aid] = {"t": time.time(), "image": image, "detections": detections, "meta": meta}
        while len(_cache) > CACHE_SIZE:
            _cache.popitem(last=False)
    return aid


def _get(aid: str) -> Dict[str, Any]:
    with _cache_lock:
        a = _cache.get(aid)
        if a is None or time.time() - a["t"] > CACHE_TTL_S:
            _cache.pop(aid, None)
            raise HTTPException(status_code=404, detail="The analysis expired or does not exist: analyse the view again.")
        return a


Point = List[float]


class FeedbackRequest(BaseModel):
    analysis_id: str
    verdicts: List[Literal["correct", "wrong"]] = Field(..., description="One verdict per detection, in the same order")
    added: List[List[Point]] = Field(default_factory=list, description="Missed potholes: polygons in normalised [0,1] coords")
    split: Literal["train", "test"] = "train"


def _poly_ok(poly: List[Point]) -> bool:
    return len(poly) >= 3 and all(len(p) == 2 and 0.0 <= p[0] <= 1.0 and 0.0 <= p[1] <= 1.0 for p in poly)


def _write_yaml(root: str) -> None:
    with open(os.path.join(root, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: {root}\ntrain: train/images\nval: test/images\ntest: test/images\nnames:\n  0: pothole\n")


@router.post("/feedback")
def save_feedback(req: FeedbackRequest) -> Dict[str, Any]:
    if not _ID_RE.match(req.analysis_id):
        raise HTTPException(status_code=422, detail="Invalid analysis id.")
    a = _get(req.analysis_id)
    dets = a["detections"]
    if len(req.verdicts) != len(dets):
        raise HTTPException(status_code=422, detail=f"Expected {len(dets)} verdicts, got {len(req.verdicts)}.")
    if not all(_poly_ok(p) for p in req.added):
        raise HTTPException(status_code=422, detail="Each added polygon needs 3+ points with coordinates in [0, 1].")

    polys = [d["polygon_norm"] for d, v in zip(dets, req.verdicts) if v == "correct"] + req.added
    root = settings.FEEDBACK_DIR
    split_dir = os.path.join(root, req.split)
    name = req.analysis_id
    meta = {**a["meta"], "analysis_id": name, "split": req.split, "saved_at": datetime.utcnow().isoformat() + "Z",
            "verdicts": req.verdicts, "n_correct": req.verdicts.count("correct"), "n_wrong": req.verdicts.count("wrong"),
            "n_added": len(req.added), "detections": [{k: d[k] for k in ("confidence", "polygon_norm")} for d in dets],
            "image_saved": a["image"] is not None}
    with _write_lock:
        for sub in ("images", "labels", "meta"):
            os.makedirs(os.path.join(split_dir, sub), exist_ok=True)
        # a re-saved analysis replaces its previous copy, wherever it was
        for other in ("train", "test"):
            for sub, ext in (("images", ".jpg"), ("labels", ".txt"), ("meta", ".json")):
                p = os.path.join(root, other, sub, name + ext)
                if os.path.exists(p):
                    os.remove(p)
        with open(os.path.join(split_dir, "labels", name + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join("0 " + " ".join(f"{x:.6f} {y:.6f}" for x, y in p) for p in polys))
        if a["image"] is not None:
            cv2.imwrite(os.path.join(split_dir, "images", name + ".jpg"), a["image"], [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(os.path.join(split_dir, "meta", name + ".json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        _write_yaml(root)
    return {"saved": True, "split": req.split, "labels": len(polys), "image_saved": meta["image_saved"],
            "hard_negative": len(polys) == 0, **feedback_stats()}


@router.get("/feedback/stats")
def feedback_stats() -> Dict[str, Any]:
    out = {}
    for split in ("train", "test"):
        d = os.path.join(settings.FEEDBACK_DIR, split, "meta")
        files = [f for f in os.listdir(d) if f.endswith(".json")] if os.path.isdir(d) else []
        tot = {"views": len(files), "with_image": 0, "correct": 0, "wrong": 0, "added": 0}
        for f in files:
            try:
                m = json.load(open(os.path.join(d, f), encoding="utf-8"))
            except Exception:
                continue
            tot["with_image"] += bool(m.get("image_saved"))
            tot["correct"] += m.get("n_correct", 0); tot["wrong"] += m.get("n_wrong", 0); tot["added"] += m.get("n_added", 0)
        out[split] = tot
    return {"stats": out, "folder": settings.FEEDBACK_DIR}
