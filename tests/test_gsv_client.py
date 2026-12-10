import pytest
import numpy as np
from ingestion.gsv_client import GSVDownloader
from ingestion.osm_sampler import sample_trajectory_points, haversine_distance_m


def test_gsv_downloader_mock_mode():
    """Verify GSVDownloader in simulation mode generates expected metadata and frame resolution."""
    downloader = GSVDownloader(api_key=None, mock_mode_if_no_key=True)
    
    # 1. Metadata check
    meta = downloader.get_metadata(lat=-12.0560, lon=-77.0845)
    assert meta.is_available is True
    assert meta.pano_id is not None
    assert meta.status == "OK"

    # 2. Frame download
    frame = downloader.download_image(lat=-12.0560, lon=-77.0845, heading=90.0)
    assert frame is not None
    assert isinstance(frame, np.ndarray)
    assert frame.shape == (640, 640, 3)

    # 3. Single frame record
    record = downloader.fetch_single_frame(lat=-12.0560, lon=-77.0845, heading=45.0, save_to_disk=False)
    assert record is not None
    assert record.pano_id == meta.pano_id
    assert record.heading == 45.0
    assert record.pitch == -35.0
    assert record.fov == 90.0


def test_sample_trajectory_points_equidistant():
    """Verify OSM trajectory interpolation produces ~10m equidistant points."""
    # A short path of ~30 meters
    start_pt = (-12.05600, -77.08450)
    end_pt = (-12.05627, -77.08450)

    total_dist = haversine_distance_m(start_pt[0], start_pt[1], end_pt[0], end_pt[1])
    assert total_dist > 25.0

    sampled = sample_trajectory_points([start_pt, end_pt], step_meters=10.0)
    assert len(sampled) >= 3

    # Check spacing between first two consecutive points
    d01 = haversine_distance_m(sampled[0]["lat"], sampled[0]["lon"], sampled[1]["lat"], sampled[1]["lon"])
    assert pytest.approx(d01, rel=0.1) == 10.0
