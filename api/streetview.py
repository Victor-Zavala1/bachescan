import base64
import json
import logging
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Optional, List, Dict, Any

import cv2
import numpy as np
import requests
from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Header
from pydantic import BaseModel, Field

from config.settings import settings
from inference.model_registry import registry, device_info
from inference.streetview_segmenter import StreetViewPotholeSegmenter, ViewGeometry, draw_segments
from inference import multiview as mv
from inference.road_filter import get_road_filter
from api.feedback import remember_analysis

logger = logging.getLogger(__name__)

router = APIRouter(prefix="", tags=["Interactive Street View Segmentation"])

_store_lock = threading.Lock()


def get_segmenter(model_id: Optional[str] = None) -> StreetViewPotholeSegmenter:
    try:
        return registry.get(model_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Unknown model '{model_id}'. See GET /api/v1/models.")


def static_api_key() -> str:
    key = settings.GOOGLE_STREET_VIEW_API_KEY
    return "" if not key or key.startswith("YOUR_") else key


# A key typed by the user in the web Settings panel travels in this header on each request. The server uses it for
# that request only: it is never stored, logged or echoed back.
SESSION_KEY_HEADER = "X-StreetView-Key"
_KEY_RE = re.compile(r"^AIza[0-9A-Za-z_\-]{35}$")


def resolve_static_key(session_key: Optional[str]) -> str:
    """Session key from the browser (if any) takes precedence over the key in .env."""
    if session_key:
        if not _KEY_RE.match(session_key.strip()):
            raise HTTPException(status_code=422, detail="The session API key does not have the format of a Google API key.")
        return session_key.strip()
    key = static_api_key()
    if not key:
        raise HTTPException(status_code=503, detail="No Street View Static API key: add one in Settings or in .env.")
    return key


def browser_maps_key() -> str:
    key = settings.GOOGLE_MAPS_JS_API_KEY or static_api_key()
    return "" if not key or key.startswith("YOUR_") else key


class StreetViewFrameRequest(BaseModel):
    """Current point of view of the user's Street View panorama."""
    lat: float = Field(..., ge=-90, le=90)
    lng: float = Field(..., ge=-180, le=180)
    pano_id: Optional[str] = None
    heading: float = Field(..., description="Degrees clockwise from North")
    pitch: float = Field(..., ge=-90, le=90, description="Street View pitch (negative = looking down)")
    fov: float = Field(90.0, ge=10, le=120, description="Horizontal field of view in degrees")
    width: int = Field(640, ge=64, le=640)
    height: int = Field(640, ge=64, le=640)
    conf: Optional[float] = Field(None, ge=0.05, le=0.95)
    model: Optional[str] = Field(None, description="Model id from GET /models (default: settings.POTHOLE_SEG_MODEL)")
    detail: int = Field(1, description="1 = one view; 4 or 9 = zoomed sub-views (2x2 or 3x3), one Static API request each")
    road_only: bool = Field(True, description="With detail > 1, skip sub-views entirely above the horizon")
    road_filter: bool = Field(False, description="Experimental: drop detections not bordered by road (SegFormer)")
    save: bool = True
    return_image: bool = True
    return_frame: bool = Field(False, description="Return the raw analysed frame (JPEG data URL) so the browser can show "
                                                  "exactly the image the model saw. It is only sent back, never written to disk")


def fetch_static_frame(req: StreetViewFrameRequest, key: str) -> np.ndarray:
    params = {
        "size": f"{req.width}x{req.height}",
        "heading": f"{req.heading % 360:.2f}",
        "pitch": f"{req.pitch:.2f}",
        "fov": f"{req.fov:.2f}",
        "return_error_code": "true",
        "source": "outdoor",
        "key": key,
    }
    if req.pano_id:
        params["pano"] = req.pano_id
    else:
        params["location"] = f"{req.lat},{req.lng}"
    try:
        resp = requests.get(settings.GSV_STATIC_URL, params=params, timeout=15)
    except requests.RequestException:
        # the exception text contains the request URL, and with it the key: never propagate it
        raise HTTPException(status_code=502, detail="Could not reach the Street View Static API.") from None
    if resp.status_code != 200 or "image" not in resp.headers.get("Content-Type", ""):
        raise HTTPException(status_code=502, detail=f"Street View Static API returned HTTP {resp.status_code}.")
    img = cv2.imdecode(np.frombuffer(resp.content, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=502, detail="Could not decode the Street View frame.")
    return img


def _encode_jpeg(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def _load_store() -> Dict[str, Any]:
    if os.path.exists(settings.DETECTIONS_STORE):
        try:
            with open(settings.DETECTIONS_STORE, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"type": "FeatureCollection", "features": []}


def _save_detections(dets: List[Dict[str, Any]], meta: Dict[str, Any]) -> None:
    feats = []
    for d in dets:
        if d.get("lat") is None:
            continue
        feats.append({
            "type": "Feature",
            "id": str(uuid.uuid4()),
            "geometry": {"type": "Point", "coordinates": [d["lon"], d["lat"]]},
            "properties": {
                "confidence": d["confidence"], "severity_level": d["severity"], "area_m2": d["area_m2"],
                "diameter_m": d["diameter_m"], "distance_m": d["distance_m"], **meta,
                "detected_at": datetime.utcnow().isoformat() + "Z",
            },
        })
    if not feats:
        return
    with _store_lock:
        store = _load_store()
        store["features"].extend(feats)
        os.makedirs(os.path.dirname(settings.DETECTIONS_STORE), exist_ok=True)
        with open(settings.DETECTIONS_STORE, "w", encoding="utf-8") as f:
            json.dump(store, f)


def _model(model_id: Optional[str]):
    seg = get_segmenter(model_id)
    if seg.model is None:
        raise HTTPException(status_code=503, detail=f"Model could not be loaded: {seg.load_error}")
    return seg, registry.entry(model_id)


def _result(segments, w: int, h: int, seg, entry, conf, infer_ms: float, detail: int = 1, views: int = 1) -> Dict[str, Any]:
    return {
        "width": w, "height": h,
        "model": entry["id"], "model_label": entry["label"], "device": seg.device, "half": seg.half,
        "conf_used": conf or seg.conf,
        "model_is_pothole_specific": seg.is_pothole_model,
        "inference_ms": round(infer_ms, 1),
        "detail": detail, "views_analysed": views,
        "detections": [s.to_dict(w, h) for s in segments],
    }


def _check_detail(detail: int) -> int:
    if detail not in mv.GRID:
        raise HTTPException(status_code=422, detail="detail must be 1, 4 or 9.")
    return detail


def _road(img: np.ndarray, segments, enabled: bool):
    if not enabled or not segments:
        return segments, 0
    return get_road_filter().apply(img, segments)


def _run(img: np.ndarray, geometry: Optional[ViewGeometry], conf: Optional[float], return_image: bool,
         model_id: Optional[str] = None, detail: int = 1, road_only: bool = True, road_filter: bool = False,
         meta: Optional[Dict[str, Any]] = None, keep_image: bool = True) -> Dict[str, Any]:
    """Segments one image; with detail 4 or 9 it analyses overlapping tiles (useful for small potholes)."""
    seg, entry = _model(model_id)
    h, w = img.shape[:2]
    boxes = mv.tile_boxes(w, h, detail, geometry, road_only)
    found = []
    with registry.lock(entry["id"]):
        t0 = time.perf_counter()
        full = seg.segment(img, geometry, conf=conf)
        removed = 0
        if detail == 1:
            found, removed = _road(img, full, road_filter)
        else:
            tiles = []
            for x1, y1, x2, y2 in boxes:
                crop = img[y1:y2, x1:x2]
                inner = (x1 > 0, y1 > 0, x2 < w, y2 < h)
                for s in seg.segment(crop, None, conf=conf):
                    if mv.cut_by_border(s, crop.shape[1], crop.shape[0], inner):
                        continue
                    s.extra.pop("mask", None)                       # in the crop's pixels; the outline is offset below
                    s.polygon = [(x + x1, y + y1) for x, y in s.polygon]
                    s.bbox = (s.bbox[0] + x1, s.bbox[1] + y1, s.bbox[2] + x1, s.bbox[3] + y1)
                    mask = mv.polygon_mask(s.polygon, w, h)       # measure on the full image, where the pose is known
                    s.area_px = float(mask.sum())
                    if geometry is not None:
                        StreetViewPotholeSegmenter._measure(s, mask, geometry)
                    tiles.append(s)
            found, removed = _road(img, mv.merge(tiles, primary=full), road_filter)
        infer_ms = (time.perf_counter() - t0) * 1000
    out = _result(found, w, h, seg, entry, conf, infer_ms, detail, len(boxes) + (detail > 1))
    out["road_filtered"] = removed
    out["analysis_id"] = remember_analysis(img if keep_image else None, out["detections"],
                                           {**(meta or {}), "model": entry["id"], "conf": out["conf_used"], "width": w, "height": h})
    if return_image:
        out["annotated_image"] = _encode_jpeg(draw_segments(img, found))
    return out


def _run_streetview_detailed(req: "StreetViewFrameRequest", key: str) -> Dict[str, Any]:
    """Zoom virtual: requests k x k narrower sub-views of the same panorama, segments and measures each one in its own
    geometry, reprojects the outlines into the user's view and removes duplicates from the overlaps."""
    view = mv.Pose(req.heading, req.pitch, req.fov, req.width, req.height)
    poses = [view] + mv.subview_poses(view, req.detail, req.road_only)      # full view first, then the zoomed cells
    seg, entry = _model(req.model)
    t0 = time.perf_counter()
    if poses:
        with ThreadPoolExecutor(max_workers=len(poses)) as ex:
            imgs = list(ex.map(lambda p: fetch_static_frame(req.model_copy(update={"heading": p.heading, "pitch": p.pitch, "fov": p.fov}), key), poses))
    else:
        imgs = []
    fetch_ms = (time.perf_counter() - t0) * 1000
    full, found = [], []
    with registry.lock(entry["id"]):
        t1 = time.perf_counter()
        for n, (pose, img) in enumerate(zip(poses, imgs)):
            src = mv.Pose(pose.heading, pose.pitch, pose.fov, img.shape[1], img.shape[0])
            g = ViewGeometry(width=src.width, height=src.height, fov=src.fov, heading=src.heading, pitch=src.pitch,
                             cam_lat=req.lat, cam_lon=req.lng, cam_height_m=settings.STREETVIEW_CAMERA_HEIGHT_M)
            for s in _road(img, seg.segment(img, g, conf=req.conf), req.road_filter)[0]:
                if n == 0:
                    full.append(s)
                    continue
                if mv.cut_by_border(s, src.width, src.height):      # truncated by the sub-view border
                    continue
                r = mv.reproject_segment(s, src, view)
                if r is not None:
                    found.append(r)
        infer_ms = (time.perf_counter() - t1) * 1000
    out = _result(mv.merge(found, primary=full), req.width, req.height, seg, entry, req.conf, infer_ms, req.detail, len(poses))
    out["fetch_ms"] = round(fetch_ms, 1)
    out["analysis_id"] = remember_analysis(None, out["detections"], _sv_meta(req, entry["id"]))
    if req.return_frame and imgs:
        out["frame_image"] = _encode_jpeg(imgs[0])          # the full view: the outlines are expressed in its frame
    return out


def _sv_meta(req: "StreetViewFrameRequest", model_id: str) -> Dict[str, Any]:
    """View of a Street View analysis kept with a correction (the image itself is never stored)."""
    return {"source": "streetview", "pano_id": req.pano_id, "lat": req.lat, "lng": req.lng, "heading": req.heading,
            "pitch": req.pitch, "fov": req.fov, "width": req.width, "height": req.height, "model": model_id,
            "detail": req.detail}


@router.get("/streetview/status")
def streetview_status() -> Dict[str, Any]:
    seg = get_segmenter()
    return {
        "static_api_configured": bool(static_api_key()),
        "maps_js_configured": bool(browser_maps_key()),
        "model_loaded": seg.model is not None,
        "model_is_pothole_specific": seg.is_pothole_model,
        "classes": seg.names or None,
        "default_model": registry.entry(None)["id"],
        "models": registry.describe(),
        "hardware": device_info(),
    }


@router.get("/models")
def list_models() -> Dict[str, Any]:
    """Locally available pothole models (weights in models/), their default threshold and the inference device."""
    return {"default": registry.entry(None)["id"], "models": registry.describe(), "hardware": device_info()}


@router.post("/models/{model_id}/load")
def load_model(model_id: str) -> Dict[str, Any]:
    """Loads a model on the inference device and runs one dummy inference (called when the user picks it)."""
    seg = get_segmenter(model_id)
    if seg.model is None:
        raise HTTPException(status_code=503, detail=f"Model could not be loaded: {seg.load_error}")
    t0 = time.perf_counter()
    with registry.lock(model_id):
        seg.warmup()
    return {"model": model_id, "device": seg.device, "warmup_ms": round((time.perf_counter() - t0) * 1000, 1)}


@router.post("/streetview/check-key")
def check_session_key(x_streetview_key: Optional[str] = Header(None, alias=SESSION_KEY_HEADER)) -> Dict[str, Any]:
    """
    Checks a key typed in the Settings panel with a Street View metadata request (metadata requests are not billed).
    The key is used for this request only and is not stored.
    """
    if not x_streetview_key:
        raise HTTPException(status_code=422, detail=f"Send the key in the {SESSION_KEY_HEADER} header.")
    key = resolve_static_key(x_streetview_key)
    try:
        resp = requests.get(settings.GSV_METADATA_URL, params={"location": "-12.0560,-77.0845", "key": key}, timeout=10)
        status = resp.json().get("status", f"HTTP {resp.status_code}")
    except (requests.RequestException, ValueError):
        raise HTTPException(status_code=502, detail="Could not reach the Street View metadata API.") from None
    return {"valid": status in ("OK", "ZERO_RESULTS"), "status": status}


@router.post("/streetview/segment")
def segment_streetview_view(req: StreetViewFrameRequest,
                            x_streetview_key: Optional[str] = Header(None, alias=SESSION_KEY_HEADER)) -> Dict[str, Any]:
    """
    Fetches exactly the view the user is looking at in Street View (same pano, heading, pitch and FOV),
    segments potholes, georeferences each instance on the road plane and returns polygons normalised to
    the viewport so the browser can draw them over the panorama.
    """
    _check_detail(req.detail)
    key = resolve_static_key(x_streetview_key)
    if req.detail > 1:
        out = _run_streetview_detailed(req, key)       # no single annotated frame: the outlines go over the viewer
    else:
        t0 = time.perf_counter()
        img = fetch_static_frame(req, key)
        fetch_ms = (time.perf_counter() - t0) * 1000
        geometry = ViewGeometry(width=img.shape[1], height=img.shape[0], fov=req.fov, heading=req.heading,
                                pitch=req.pitch, cam_lat=req.lat, cam_lon=req.lng,
                                cam_height_m=settings.STREETVIEW_CAMERA_HEIGHT_M)
        out = _run(img, geometry, req.conf, req.return_image, req.model, road_filter=req.road_filter,
                   meta=_sv_meta(req, req.model or registry.default_id()), keep_image=False)
        out["fetch_ms"] = round(fetch_ms, 1)
        if req.return_frame:
            out["frame_image"] = _encode_jpeg(img)
    out["view"] = req.model_dump(exclude={"save", "return_image", "return_frame", "conf"})
    if req.save:
        _save_detections(out["detections"], {"source": "streetview", "pano_id": req.pano_id, "heading": req.heading,
                                             "pitch": req.pitch, "model": out["model"]})
    return out


@router.post("/segment/image")
async def segment_uploaded_image(
    file: UploadFile = File(...),
    conf: Optional[float] = Form(None),
    fov: Optional[float] = Form(None),
    pitch: Optional[float] = Form(None),
    heading: Optional[float] = Form(None),
    lat: Optional[float] = Form(None),
    lng: Optional[float] = Form(None),
    cam_height_m: Optional[float] = Form(None),
    model: Optional[str] = Form(None),
    save: bool = Form(False),
    detail: int = Form(1),
    road_only: bool = Form(True),
    road_filter: bool = Form(False),
) -> Dict[str, Any]:
    """
    Segments an uploaded road image (local mode without an API key, dashcam frames, screenshots).
    With `fov` and `pitch` the potholes are also measured on the road plane; adding the camera position
    (`lat`, `lng`) and `heading` georeferences them, and `save=true` adds them to the GeoJSON layer.
    """
    _check_detail(detail)
    data = await file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.")
    if (lat is None) != (lng is None):
        raise HTTPException(status_code=422, detail="Send both lat and lng, or neither.")
    geometry = None
    if fov is not None and pitch is not None:
        if not (10 <= fov <= 120) or not (-90 <= pitch <= 90):
            raise HTTPException(status_code=422, detail="fov must be in [10, 120] and pitch in [-90, 90].")
        geometry = ViewGeometry(width=img.shape[1], height=img.shape[0], fov=fov, heading=(heading or 0.0) % 360,
                                pitch=pitch, cam_lat=lat, cam_lon=lng,
                                cam_height_m=cam_height_m or settings.STREETVIEW_CAMERA_HEIGHT_M)
    meta = {"source": "upload", "file": os.path.basename(file.filename or "imagen")[:120], "fov": fov, "pitch": pitch,
            "heading": heading, "lat": lat, "lng": lng}
    out = _run(img, geometry, conf, True, model, detail, road_only, road_filter, meta=meta)
    if save and geometry is not None and lat is not None:
        _save_detections(out["detections"], {"source": "upload", "file": file.filename, "heading": geometry.heading,
                                             "pitch": pitch, "model": out["model"]})
    return out


@router.get("/streetview/detections")
def list_streetview_detections() -> Dict[str, Any]:
    """GeoJSON FeatureCollection of every pothole georeferenced from the interactive viewer."""
    with _store_lock:
        return _load_store()


@router.delete("/streetview/detections")
def clear_streetview_detections() -> Dict[str, Any]:
    with _store_lock:
        if os.path.exists(settings.DETECTIONS_STORE):
            os.remove(settings.DETECTIONS_STORE)
    return {"status": "cleared"}
