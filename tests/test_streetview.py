import base64
import json
import os
os.environ["TESTING"] = "1"

import math

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from inference.streetview_segmenter import (
    ViewGeometry, pixel_to_ground, ground_to_latlon, mask_ground_area_m2, severity_from_diameter,
)
from main import app

client = TestClient(app)


def _geom(**kw):
    base = dict(width=640, height=640, fov=90.0, heading=0.0, pitch=-35.0, cam_lat=-12.056, cam_lon=-77.0845,
                cam_height_m=2.5)
    base.update(kw)
    return ViewGeometry(**base)


def test_optical_axis_hits_ground_at_h_over_tan_alpha():
    g = _geom()
    fwd, right = pixel_to_ground(320, 320, g)
    assert fwd == pytest.approx(2.5 / math.tan(math.radians(35)), rel=1e-6)
    assert right == pytest.approx(0.0, abs=1e-9)


def test_rays_above_horizon_do_not_hit_ground():
    g = _geom(pitch=0.0)
    assert pixel_to_ground(320, 100, g) is None


def test_projection_roundtrip_with_pinhole():
    """Project a known ground point into the image and back."""
    g = _geom()
    a = math.radians(35)
    F, X = 7.0, 1.2
    # camera frame: forward axis tilted down by a
    zc = F * math.cos(a) + g.cam_height_m * math.sin(a)
    yc = -F * math.sin(a) + g.cam_height_m * math.cos(a)
    u, v = 320 + g.fx * X / zc, 320 + g.fy * yc / zc
    f2, x2 = pixel_to_ground(u, v, g)
    assert f2 == pytest.approx(F, rel=1e-6) and x2 == pytest.approx(X, rel=1e-6)


def test_heading_east_moves_longitude_only():
    g = _geom(heading=90.0)
    lat, lon = ground_to_latlon(10.0, 0.0, g)
    assert lat == pytest.approx(g.cam_lat, abs=1e-9)
    assert lon > g.cam_lon


def test_mask_area_matches_ground_square():
    """A 1 m x 1 m square on the road, rasterised in the image, integrates back to ~1 m2."""
    g = _geom()
    a = math.radians(35)
    pts = []
    for F, X in [(5.0, -0.5), (5.0, 0.5), (6.0, 0.5), (6.0, -0.5)]:
        zc = F * math.cos(a) + g.cam_height_m * math.sin(a)
        yc = -F * math.sin(a) + g.cam_height_m * math.cos(a)
        pts.append([320 + g.fx * X / zc, 320 + g.fy * yc / zc])
    mask = np.zeros((640, 640), np.uint8)
    cv2.fillPoly(mask, [np.round(np.array(pts)).astype(np.int32)], 1)
    assert mask_ground_area_m2(mask, g) == pytest.approx(1.0, rel=0.08)


@pytest.mark.parametrize("d,expected", [(0.3, "LOW"), (0.6, "MEDIUM"), (1.0, "CRITICAL"), (None, "UNKNOWN")])
def test_severity_bands(d, expected):
    assert severity_from_diameter(d) == expected


def test_segment_image_rejects_non_images():
    r = client.post("/api/v1/segment/image", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert r.status_code == 400


def test_segment_image_returns_annotated_frame():
    img = np.full((320, 480, 3), 90, np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    r = client.post("/api/v1/segment/image", files={"file": ("road.jpg", buf.tobytes(), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["width"] == 480 and body["height"] == 320
    assert body["annotated_image"].startswith("data:image/jpeg;base64,")
    assert isinstance(body["detections"], list)


def test_web_config_is_served():
    r = client.get("/app/config.js")
    assert r.status_code == 200 and "APP_CONFIG" in r.text


# ---------------------------------------------------------------- local models (registry, GPU device, uploads with pose)
from inference.model_registry import registry, CATALOG


def test_models_endpoint_lists_local_weights():
    r = client.get("/api/v1/models")
    assert r.status_code == 200
    body = r.json()
    ids = [m["id"] for m in body["models"]]
    assert body["default"] in ids or body["default"] == "fallback"
    assert set(ids) <= {e["id"] for e in CATALOG}
    assert "device" in body["hardware"]


def test_unknown_model_is_rejected():
    img = np.full((64, 64, 3), 90, np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    r = client.post("/api/v1/segment/image", files={"file": ("road.jpg", buf.tobytes(), "image/jpeg")}, data={"model": "nope"})
    assert r.status_code == 404


@pytest.mark.parametrize("model_id", [e["id"] for e in registry.available()])
def test_every_local_model_segments_the_sample(model_id):
    with open(os.path.join(os.path.dirname(__file__), "..", "web", "sample.jpg"), "rb") as f:
        data = f.read()
    r = client.post("/api/v1/segment/image", files={"file": ("sample.jpg", data, "image/jpeg")}, data={"model": model_id})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model"] == model_id and len(body["detections"]) >= 1
    assert all(0 <= x <= 1 for d in body["detections"] for p in d["polygon_norm"] for x in p)


def test_upload_with_pose_is_measured_and_georeferenced(tmp_path, monkeypatch):
    from config.settings import settings
    monkeypatch.setattr(settings, "DETECTIONS_STORE", str(tmp_path / "det.geojson"))
    with open(os.path.join(os.path.dirname(__file__), "..", "web", "sample.jpg"), "rb") as f:
        data = f.read()
    form = {"pitch": "-25", "fov": "90", "heading": "90", "lat": "-12.056", "lng": "-77.0845", "save": "true"}
    r = client.post("/api/v1/segment/image", files={"file": ("sample.jpg", data, "image/jpeg")}, data=form)
    assert r.status_code == 200, r.text
    dets = [d for d in r.json()["detections"] if d["lat"] is not None]
    assert dets and all(d["diameter_m"] > 0 and d["lon"] > -77.0845 for d in dets)   # heading east -> larger longitude
    fc = client.get("/api/v1/streetview/detections").json()
    assert len(fc["features"]) == len(dets) and fc["features"][0]["properties"]["source"] == "upload"


def test_upload_rejects_half_a_position():
    img = np.full((64, 64, 3), 90, np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    r = client.post("/api/v1/segment/image", files={"file": ("r.jpg", buf.tobytes(), "image/jpeg")},
                    data={"pitch": "-20", "fov": "90", "lat": "-12.0"})
    assert r.status_code == 422


def test_model_load_endpoint_warms_up_on_device():
    mid = registry.default_id()
    r = client.post(f"/api/v1/models/{mid}/load")
    assert r.status_code == 200 and r.json()["model"] == mid
    assert client.post("/api/v1/models/nope/load").status_code == 404


# ---------------------------------------------------------------- session API keys (Settings panel): never call Google here
import requests as _requests
import api.streetview as sv

FAKE_KEY = "AIza" + "A" * 35


class _Resp:
    def __init__(self, status=200, content=b"", ctype="image/jpeg", js=None):
        self.status_code, self.content, self.headers, self._js = status, content, {"Content-Type": ctype}, js
    def json(self):
        return self._js


def _view():
    return {"lat": -12.056, "lng": -77.0845, "pano_id": "abc", "heading": 10, "pitch": -20, "fov": 90,
            "width": 320, "height": 320, "save": False, "return_image": False}


def test_session_key_header_is_used_for_the_static_api(monkeypatch):
    seen = {}
    ok, buf = cv2.imencode(".jpg", np.full((320, 320, 3), 90, np.uint8))
    def fake_get(url, params=None, timeout=None):
        seen.update(params); return _Resp(content=buf.tobytes())
    monkeypatch.setattr(sv.requests, "get", fake_get)
    monkeypatch.setattr(sv.settings, "GOOGLE_STREET_VIEW_API_KEY", "")
    r = client.post("/api/v1/streetview/segment", json=_view(), headers={"X-StreetView-Key": FAKE_KEY})
    assert r.status_code == 200, r.text
    assert seen["key"] == FAKE_KEY and FAKE_KEY not in r.text      # used, but never echoed back


def test_without_any_key_the_view_endpoint_asks_for_one(monkeypatch):
    monkeypatch.setattr(sv.settings, "GOOGLE_STREET_VIEW_API_KEY", "")
    r = client.post("/api/v1/streetview/segment", json=_view())
    assert r.status_code == 503


def test_malformed_session_key_is_rejected_before_calling_google(monkeypatch):
    def boom(*a, **k): raise AssertionError("Google must not be called")
    monkeypatch.setattr(sv.requests, "get", boom)
    r = client.post("/api/v1/streetview/segment", json=_view(), headers={"X-StreetView-Key": "not-a-key"})
    assert r.status_code == 422


def test_network_errors_do_not_leak_the_key(monkeypatch):
    def fail(url, params=None, timeout=None):
        raise _requests.ConnectionError(f"failed {url}?key={params['key']}")
    monkeypatch.setattr(sv.requests, "get", fail)
    r = client.post("/api/v1/streetview/segment", json=_view(), headers={"X-StreetView-Key": FAKE_KEY})
    assert r.status_code == 502 and FAKE_KEY not in r.text


@pytest.mark.parametrize("status,valid", [("OK", True), ("ZERO_RESULTS", True), ("REQUEST_DENIED", False)])
def test_check_key_uses_free_metadata_request(monkeypatch, status, valid):
    seen = {}
    def fake_get(url, params=None, timeout=None):
        seen["url"], seen["key"] = url, params["key"]; return _Resp(ctype="application/json", js={"status": status})
    monkeypatch.setattr(sv.requests, "get", fake_get)
    r = client.post("/api/v1/streetview/check-key", headers={"X-StreetView-Key": FAKE_KEY})
    assert r.status_code == 200 and r.json() == {"valid": valid, "status": status}
    assert "metadata" in seen["url"] and seen["key"] == FAKE_KEY and FAKE_KEY not in r.text


def test_check_key_requires_the_header():
    assert client.post("/api/v1/streetview/check-key").status_code == 422


# ---------------------------------------------------------------- detailed analysis (zoomed sub-views / tiles)
from inference import multiview as mv
from inference.streetview_segmenter import PotholeSegment


def test_subview_centres_fall_on_their_cell_centres():
    v = mv.Pose(30, -20, 90, 640, 480)
    poses = mv.subview_poses(v, 4, road_only=False)
    assert len(poses) == 4
    centres = sorted(tuple(np.round(mv.dir_to_pixel(v, mv.pixel_to_dir(p, np.array([320.]), np.array([240.])))[0][0], 3)) for p in poses)
    assert centres == [(160.0, 120.0), (160.0, 360.0), (480.0, 120.0), (480.0, 360.0)]
    assert all(p.fov < v.fov for p in poses)


def test_road_only_skips_cells_above_the_horizon():
    assert len(mv.subview_poses(mv.Pose(0, 10, 90, 640, 640), 4, road_only=True)) == 2
    assert len(mv.subview_poses(mv.Pose(0, 10, 90, 640, 640), 4, road_only=False)) == 4
    assert len(mv.subview_poses(mv.Pose(0, -30, 90, 640, 640), 9)) == 9


def test_merge_keeps_the_most_confident_copy():
    a = PotholeSegment(bbox=(10, 10, 50, 50), polygon=[(10, 10), (50, 10), (50, 50)], confidence=0.6, area_px=1)
    b = PotholeSegment(bbox=(12, 12, 52, 52), polygon=[(12, 12), (52, 12), (52, 52)], confidence=0.9, area_px=1)
    c = PotholeSegment(bbox=(200, 200, 240, 240), polygon=[(200, 200), (240, 200), (240, 240)], confidence=0.5, area_px=1)
    kept = mv.merge([a, b, c])
    assert [k.confidence for k in kept] == [0.9, 0.5]


def test_detailed_streetview_requests_one_subview_per_cell(monkeypatch):
    calls = []
    ok, buf = cv2.imencode(".jpg", np.full((320, 320, 3), 90, np.uint8))
    def fake_get(url, params=None, timeout=None):
        calls.append((float(params["heading"]), float(params["pitch"]), float(params["fov"]))); return _Resp(content=buf.tobytes())
    monkeypatch.setattr(sv.requests, "get", fake_get)
    body = {**_view(), "pitch": -30, "detail": 4}
    r = client.post("/api/v1/streetview/segment", json=body, headers={"X-StreetView-Key": FAKE_KEY})
    assert r.status_code == 200, r.text
    assert len(calls) == 5 and calls[0][2] == 90 and all(c[2] < 90 for c in calls[1:])   # full view + 4 zoomed cells
    assert r.json()["views_analysed"] == 5
    assert client.post("/api/v1/streetview/segment", json={**_view(), "detail": 5},
                       headers={"X-StreetView-Key": FAKE_KEY}).status_code == 422


def test_detailed_upload_tiles_and_measures_on_the_full_image():
    with open(os.path.join(os.path.dirname(__file__), "..", "web", "sample.jpg"), "rb") as f:
        data = f.read()
    r = client.post("/api/v1/segment/image", files={"file": ("sample.jpg", data, "image/jpeg")},
                    data={"detail": "4", "pitch": "-45", "fov": "90", "cam_height_m": "1.3"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["detail"] == 4 and body["views_analysed"] >= 1 and body["detections"]
    assert all(0 <= x <= 1 for d in body["detections"] for p in d["polygon_norm"] for x in p)
    assert all(d["diameter_m"] is not None for d in body["detections"])


def test_detections_cut_by_an_inner_border_are_dropped():
    s = PotholeSegment(bbox=(100, 0, 200, 80), polygon=[(100, 0), (200, 0), (200, 80)], confidence=0.9, area_px=1)
    assert mv.cut_by_border(s, 320, 320) is True                       # touches the top edge of an inner cell
    assert mv.cut_by_border(s, 320, 320, inner=(True, False, True, True)) is False   # top edge is the image border


def test_full_view_wins_over_tiles_when_merging():
    big = PotholeSegment(bbox=(100, 100, 400, 300), polygon=[(100, 100), (400, 100), (400, 300)], confidence=0.6, area_px=1)
    piece = PotholeSegment(bbox=(120, 120, 250, 250), polygon=[(120, 120), (250, 120), (250, 250)], confidence=0.9, area_px=1)
    small = PotholeSegment(bbox=(500, 400, 530, 420), polygon=[(500, 400), (530, 400), (530, 420)], confidence=0.7, area_px=1)
    kept = mv.merge([piece, small], primary=[big])
    assert kept == [big, small]


# ---------------------------------------------------------------- precision: ensemble, road filter, feedback
from inference.ensemble import normalise, EnsembleSegmenter
from inference.road_filter import ring_road_fraction
import api.feedback as fb
import threading


def test_agreement_scale_puts_each_validated_threshold_at_one_half():
    assert normalise(0.35, 0.35) == pytest.approx(0.5) and normalise(0.80, 0.80) == pytest.approx(0.5)
    assert normalise(1.0, 0.80) == pytest.approx(1.0) and normalise(0.0, 0.35) == 0.0


class _FakeSeg:
    is_pothole_model, device, model, load_error = True, "cpu", True, None
    def __init__(self, dets): self.dets = dets
    def segment(self, img, geometry=None, conf=None): return [d for d in self.dets if d.confidence >= conf]
    def warmup(self): pass


def _det(conf, x1, y1, x2, y2, size=100):
    m = np.zeros((size, size), bool); m[y1:y2, x1:x2] = True
    s = PotholeSegment(bbox=(x1, y1, x2, y2), polygon=[(x1, y1), (x2, y1), (x2, y2), (x1, y2)], confidence=conf, area_px=float(m.sum()))
    s.extra["mask"] = m
    return s


def test_ensemble_keeps_agreements_and_drops_weak_single_votes():
    yolo = _FakeSeg([_det(0.40, 10, 10, 40, 40), _det(0.30, 60, 60, 90, 90)])      # second one: YOLO only, below its threshold
    mrcnn = _FakeSeg([_det(0.85, 12, 12, 40, 40)])
    ens = EnsembleSegmenter([(yolo, 0.35, threading.Lock()), (mrcnn, 0.80, threading.Lock())])
    out = ens.segment(np.zeros((100, 100, 3), np.uint8))
    assert len(out) == 1 and out[0].confidence > 0.5 and out[0].bbox == (12, 12, 40, 40)   # Mask R-CNN mask kept


def test_ring_road_fraction():
    road = np.zeros((100, 100), bool); road[:, :] = True; road[40:60, 40:60] = False          # pothole interior is not road
    mask = np.zeros((100, 100), bool); mask[40:60, 40:60] = True
    assert ring_road_fraction(mask, road) == pytest.approx(1.0)
    assert ring_road_fraction(mask, np.zeros((100, 100), bool)) == 0.0


@pytest.fixture
def feedback_dir(tmp_path, monkeypatch):
    from config.settings import settings
    monkeypatch.setattr(settings, "FEEDBACK_DIR", str(tmp_path / "feedback"))
    return tmp_path / "feedback"


def _analyse_sample():
    with open(os.path.join(os.path.dirname(__file__), "..", "web", "sample.jpg"), "rb") as f:
        r = client.post("/api/v1/segment/image", files={"file": ("sample.jpg", f.read(), "image/jpeg")})
    assert r.status_code == 200
    return r.json()


def test_feedback_writes_a_yolo_seg_example(feedback_dir):
    a = _analyse_sample()
    n = len(a["detections"])
    added = [[[0.1, 0.1], [0.2, 0.1], [0.2, 0.2]]]
    r = client.post("/api/v1/feedback", json={"analysis_id": a["analysis_id"], "verdicts": ["correct"] * n, "added": added, "split": "test"})
    assert r.status_code == 200, r.text
    lab = (feedback_dir / "test" / "labels" / (a["analysis_id"] + ".txt")).read_text().splitlines()
    assert len(lab) == n + 1 and all(l.startswith("0 ") for l in lab)
    assert (feedback_dir / "test" / "images" / (a["analysis_id"] + ".jpg")).exists()
    assert (feedback_dir / "data.yaml").exists() and r.json()["stats"]["test"]["views"] == 1
    # saving again into train moves it, it is not duplicated
    r = client.post("/api/v1/feedback", json={"analysis_id": a["analysis_id"], "verdicts": ["wrong"] * n, "split": "train"})
    assert r.json()["hard_negative"] is True and r.json()["stats"]["test"]["views"] == 0 and r.json()["stats"]["train"]["views"] == 1


def test_feedback_validates_its_input(feedback_dir):
    a = _analyse_sample()
    n = len(a["detections"])
    bad = [
        {"analysis_id": a["analysis_id"], "verdicts": ["correct"] * (n + 1)},                       # wrong count
        {"analysis_id": a["analysis_id"], "verdicts": ["maybe"] * n},                                # bad verdict
        {"analysis_id": a["analysis_id"], "verdicts": ["correct"] * n, "added": [[[0.1, 0.1], [2, 0.1], [0.2, 0.2]]]},
        {"analysis_id": "../../etc", "verdicts": []},
    ]
    for body in bad:
        assert client.post("/api/v1/feedback", json=body).status_code == 422, body
    assert client.post("/api/v1/feedback", json={"analysis_id": "0" * 32, "verdicts": []}).status_code == 404


def test_streetview_feedback_never_stores_google_pixels(feedback_dir, monkeypatch):
    ok, buf = cv2.imencode(".jpg", np.full((320, 320, 3), 90, np.uint8))
    monkeypatch.setattr(sv.requests, "get", lambda url, params=None, timeout=None: _Resp(content=buf.tobytes()))
    r = client.post("/api/v1/streetview/segment", json=_view(), headers={"X-StreetView-Key": FAKE_KEY})
    a = r.json()
    r = client.post("/api/v1/feedback", json={"analysis_id": a["analysis_id"], "verdicts": ["correct"] * len(a["detections"]),
                                              "added": [[[0.1, 0.5], [0.3, 0.5], [0.2, 0.7]]]})
    assert r.status_code == 200 and r.json()["image_saved"] is False
    assert not (feedback_dir / "train" / "images").exists() or not any((feedback_dir / "train" / "images").iterdir())
    meta = json.loads((feedback_dir / "train" / "meta" / (a["analysis_id"] + ".json")).read_text(encoding="utf-8"))
    assert meta["source"] == "streetview" and meta["pano_id"] == "abc" and FAKE_KEY not in json.dumps(meta)


def test_web_client_is_always_revalidated():
    for path in ("/app/", "/app/app.js", "/app/styles.css", "/app/config.js"):
        r = client.get(path)
        assert r.status_code == 200 and r.headers.get("cache-control") == "no-cache", path


@pytest.mark.parametrize("detail", [1, 4])
def test_streetview_returns_the_analysed_frame_only_on_request(detail, feedback_dir, monkeypatch, tmp_path):
    from config.settings import settings
    monkeypatch.setattr(settings, "DETECTIONS_STORE", str(tmp_path / "det.geojson"))
    ok, buf = cv2.imencode(".jpg", np.full((320, 480, 3), 90, np.uint8))
    monkeypatch.setattr(sv.requests, "get", lambda url, params=None, timeout=None: _Resp(content=buf.tobytes()))
    base = {**_view(), "width": 480, "height": 320, "detail": detail, "road_only": False}
    r = client.post("/api/v1/streetview/segment", json=base, headers={"X-StreetView-Key": FAKE_KEY})
    assert r.status_code == 200 and "frame_image" not in r.json()
    r = client.post("/api/v1/streetview/segment", json={**base, "return_frame": True}, headers={"X-StreetView-Key": FAKE_KEY})
    body = r.json()
    assert r.status_code == 200 and body["frame_image"].startswith("data:image/jpeg;base64,")
    img = cv2.imdecode(np.frombuffer(base64.b64decode(body["frame_image"].split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (320, 480)                  # same frame the polygons are normalised to
    assert "return_frame" not in body["view"]
    assert not feedback_dir.exists()                    # the frame is only sent back, never written to disk


def test_yolo_sam_uses_detector_boxes_and_sam_masks():
    from inference.yolo_sam import YoloSamSegmenter
    seg = YoloSamSegmenter.__new__(YoloSamSegmenter)            # no weights needed: both stages are stubbed
    seg.model, seg.conf = object(), 0.35
    seg._boxes = lambda img, conf: [(0.9, (10.0, 20.0, 50.0, 60.0)), (0.4, (100.0, 100.0, 120.0, 130.0))]

    def masks(img, boxes):
        out = np.zeros((len(boxes), img.shape[0], img.shape[1]), np.uint8)
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            out[i, int(y1) + 5:int(y2) - 5, int(x1) + 5:int(x2) - 5] = 1      # SAM outline lies inside its box
        return out
    seg.masks_for_boxes = masks
    found = seg.segment(np.zeros((200, 200, 3), np.uint8), None, conf=0.3)
    assert [round(s.confidence, 2) for s in found] == [0.9, 0.4]
    assert found[0].bbox == (10.0, 20.0, 50.0, 60.0) and found[0].area_px == 30 * 30
    xs = [x for x, _ in found[0].polygon]
    assert min(xs) >= 15 and max(xs) <= 45                     # the polygon comes from the mask, not from the box


def test_yolo_sam_is_offered_only_with_both_weights(tmp_path):
    from inference.model_registry import ModelRegistry
    reg = ModelRegistry(models_dir=str(tmp_path))
    assert "yolosam" not in [e["id"] for e in reg.available()]
    (tmp_path / "pothole_yolo11_det.pt").write_bytes(b"x")
    assert "yolosam" not in [e["id"] for e in reg.available()]
    (tmp_path / "pothole_sam21_bplus").mkdir(); (tmp_path / "pothole_sam21_bplus" / "model.safetensors").write_bytes(b"x")
    assert "yolosam" in [e["id"] for e in reg.available()]
