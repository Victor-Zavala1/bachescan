import os
os.environ["TESTING"] = "1"

import uuid
from datetime import date, datetime
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from geoalchemy2.elements import WKTElement

from main import app
from database.session import get_db
from database.models import Pothole

client = TestClient(app)


@pytest.fixture(autouse=True)
def override_db():
    """
    Overrides get_db dependency with an in-memory mock session
    allowing instantaneous API testing without requiring an active PostgreSQL daemon.
    """
    mock_session = MagicMock()
    
    # Create sample pothole
    sample_pothole = Pothole(
        pothole_id=uuid.uuid4(),
        pano_id="mock_pano_001",
        confidence=0.89,
        area_m2=0.52,
        dci_score=0.75,
        severity_level="CRITICAL",
        capture_date=date(2024, 5, 10),
        detected_at=datetime.utcnow(),
        location=WKTElement("POINT(-77.0845 -12.0560)", srid=4326)
    )

    # Setup mock query chain
    mock_query = MagicMock()
    mock_query.filter.return_value = mock_query
    mock_query.order_by.return_value = mock_query
    mock_query.offset.return_value = mock_query
    mock_query.limit.return_value = mock_query
    mock_query.count.return_value = 1
    mock_query.all.return_value = [sample_pothole]
    mock_query.first.return_value = sample_pothole
    mock_query.scalar.return_value = 0.75

    mock_session.query.return_value = mock_query
    
    def _refresh(obj):
        if not getattr(obj, "pothole_id", None):
            obj.pothole_id = uuid.uuid4()
        if not getattr(obj, "detected_at", None):
            obj.detected_at = datetime.utcnow()

    mock_session.refresh.side_effect = _refresh

    app.dependency_overrides[get_db] = lambda: mock_session
    yield mock_session
    app.dependency_overrides.clear()


def test_root_endpoint():
    """Verify system info endpoint returns 200 with optics and project metadata."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "project" in data
    assert data["optics_parameters"]["fov"] == 90.0
    assert data["optics_parameters"]["pitch"] == -35.0


def test_health_endpoint():
    """Verify healthcheck endpoint returns status 200."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data


def test_get_potholes_geojson():
    """Verify /api/v1/potholes returns GeoJSON FeatureCollection."""
    response = client.get("/api/v1/potholes?min_lat=-13&min_lon=-78&max_lat=-11&max_lon=-76")
    assert response.status_code == 200
    data = response.json()
    assert data["type"] == "FeatureCollection"
    assert "features" in data
    assert isinstance(data["features"], list)
    assert len(data["features"]) >= 1
    feature = data["features"][0]
    assert feature["type"] == "Feature"
    assert feature["geometry"]["type"] == "Point"
    assert feature["properties"]["severity_level"] == "CRITICAL"


def test_get_potholes_stats():
    """Verify /api/v1/potholes/stats returns statistical aggregations."""
    response = client.get("/api/v1/potholes/stats")
    assert response.status_code == 200
    data = response.json()
    assert "total_detected" in data
    assert "critical_severity_count" in data
    assert "avg_dci_score" in data


def test_inspect_point_pipeline():
    """Verify synchronous point inspection pipeline generates valid detections."""
    payload = {
        "lat": -12.0560,
        "lon": -77.0845,
        "heading": 45.0
    }
    response = client.post("/api/v1/pipeline/inspect-point", json=payload)
    assert response.status_code == 201
    data = response.json()
    assert data["status"] == "SUCCESS"
    assert "pano_id" in data
    assert "features" in data
    assert data["potholes_found"] >= 1
