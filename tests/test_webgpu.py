import os
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training"))


@pytest.fixture()
def client(monkeypatch, tmp_path):
    monkeypatch.delenv("WEBGPU_EVAL_DIR", raising=False)
    from main import app
    return TestClient(app)


def test_manifest_lists_the_onnx_detector_with_validated_nms(client):
    m = client.get("/api/v1/webgpu/manifest").json()
    assert m["eval_enabled"] is False
    if m["models"]:                                      # only when models/web/*.onnx is present
        d = m["models"][0]
        assert d["url"].startswith("/webmodels/") and d["imgsz"] == 1024
        assert (d["conf"], d["iou"]) == (0.20, 0.40)


def test_eval_endpoints_are_disabled_without_eval_dir(client):
    assert client.get("/api/v1/webgpu/eval/list").status_code == 404
    assert client.post("/api/v1/webgpu/eval/result", json={"images": []}).status_code == 404


def test_eval_image_rejects_path_traversal(monkeypatch, tmp_path):
    (tmp_path / "images" / "val").mkdir(parents=True)
    (tmp_path / "images" / "val" / "a.jpg").write_bytes(b"x")
    monkeypatch.setenv("WEBGPU_EVAL_DIR", str(tmp_path))
    from main import app
    c = TestClient(app)
    assert c.get("/api/v1/webgpu/eval/list").json() == [{"split": "val", "name": "a.jpg"}]
    assert c.get("/api/v1/webgpu/eval/image/val/a.jpg").status_code == 200
    assert c.get("/api/v1/webgpu/eval/image/val/..%2F..%2Fsecret.txt").status_code in (400, 404)
    assert c.get("/api/v1/webgpu/eval/image/train/a.jpg").status_code == 400


def test_nms_matches_torchvision():
    torch = pytest.importorskip("torch")
    from torchvision.ops import nms as tv_nms
    import nms_sweep as S
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 500, (200, 2)); wh = rng.uniform(10, 120, (200, 2))
    boxes = np.c_[xy, xy + wh]; scores = rng.uniform(0, 1, 200)
    for thr in (0.3, 0.5, 0.7):
        ref = tv_nms(torch.tensor(boxes, dtype=torch.float64), torch.tensor(scores), thr).numpy()
        assert list(S.nms(boxes, scores, thr, max_det=1000)) == list(ref)


def test_sweep_picks_confidence_on_validation_only():
    import nms_sweep as S
    gt = np.array([[0, 0, 10, 10]], float)
    im = {"boxes": np.array([[0, 0, 10, 10], [0, 0, 10, 9.5], [50, 50, 60, 60]], float), "scores": np.array([0.9, 0.8, 0.3]), "gt": gt}
    rows = S.sweep([im], [im], iou_grid=[0.5, 0.99], conf_grid=[0.2, 0.5])
    by = {r["nms_iou"]: r for r in rows}
    assert by[0.5]["val"]["F1"] == 1.0 and by[0.5]["val"]["conf"] == 0.5       # duplicate removed, false box filtered
    assert by[0.99]["test"]["P"] < 1.0                                          # duplicate survives a loose NMS


def test_manifest_offers_sam_in_both_precisions_when_exported(client):
    sam = client.get("/api/v1/webgpu/manifest").json()["sam"]
    if sam:                                              # only when models/web/sam_*.onnx is present
        for prec in ("fp16", "fp32"):
            if prec in sam:
                assert sam[prec]["encoder_url"].startswith("/webmodels/sam_encoder")
                assert sam[prec]["decoder_url"].startswith("/webmodels/sam_decoder")


def test_sam_eval_result_goes_to_its_own_file(monkeypatch, tmp_path):
    (tmp_path / "images" / "test").mkdir(parents=True)
    out = tmp_path / "res.json"
    monkeypatch.setenv("WEBGPU_EVAL_DIR", str(tmp_path)); monkeypatch.setenv("WEBGPU_EVAL_OUT", str(out))
    from main import app
    c = TestClient(app)
    assert c.post("/api/v1/webgpu/eval/result", json={"mode": "sam", "images": []}).json()["saved"].endswith("res_sam.json")
    assert c.post("/api/v1/webgpu/eval/result", json={"images": []}).json()["saved"] == str(out)


def test_static_demo_uses_the_same_browser_inference_code():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    demo = os.path.join(root, "demo", "webgpu.js")
    if os.path.exists(demo):
        assert open(demo, encoding="utf8").read() == open(os.path.join(root, "web", "webgpu.js"), encoding="utf8").read()
