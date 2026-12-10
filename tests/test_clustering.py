import pytest
from geospatial.clustering import SpatialDeduplicator


def test_dbscan_clustering_merges_nearby_detections():
    """
    Two detections within 1.0 meter (< 1.5m epsilon) must be clustered
    and deduplicated into a single centroid record.
    """
    deduplicator = SpatialDeduplicator(eps_meters=1.5)

    # 1 meter corresponds to ~9e-6 degrees latitude
    det1 = {
        "latitude": -12.0560000,
        "longitude": -77.0845000,
        "confidence": 0.85,
        "dci_score": 0.65,
        "severity_level": "MEDIUM",
        "area_m2": 0.40,
        "pano_id": "pano_frame_1",
    }
    # ~0.8 meters offset
    det2 = {
        "latitude": -12.0560070,
        "longitude": -77.0845000,
        "confidence": 0.92,
        "dci_score": 0.72,
        "severity_level": "CRITICAL",
        "area_m2": 0.45,
        "pano_id": "pano_frame_2",
    }

    results = deduplicator.cluster_and_deduplicate([det1, det2])

    assert len(results) == 1
    consolidated = results[0]
    assert consolidated["confidence"] == 0.92  # max confidence
    assert consolidated["dci_score"] == 0.72    # max DCI
    assert consolidated["severity_level"] == "CRITICAL"
    assert consolidated["cluster_size"] == 2
    assert "pano_frame_1" in consolidated["pano_ids"]
    assert "pano_frame_2" in consolidated["pano_ids"]


def test_dbscan_clustering_keeps_distant_detections():
    """
    Detections separated by 10 meters (> 1.5m epsilon) must remain
    separate unique pothole records.
    """
    deduplicator = SpatialDeduplicator(eps_meters=1.5)

    det1 = {
        "latitude": -12.0560000,
        "longitude": -77.0845000,
        "confidence": 0.80,
        "dci_score": 0.50,
        "severity_level": "MEDIUM",
        "area_m2": 0.30,
        "pano_id": "pano_1",
    }
    # ~11 meters offset (0.0001 deg)
    det2 = {
        "latitude": -12.0561000,
        "longitude": -77.0845000,
        "confidence": 0.88,
        "dci_score": 0.60,
        "severity_level": "MEDIUM",
        "area_m2": 0.35,
        "pano_id": "pano_2",
    }

    results = deduplicator.cluster_and_deduplicate([det1, det2])
    assert len(results) == 2
