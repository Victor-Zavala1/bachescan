import math
import pytest
from geospatial.projections import (
    calculate_optical_focal_length,
    pixel_to_latlon,
    polygon_pixel_to_geopolygon,
    estimate_depth_from_pitch,
)


def test_calculate_optical_focal_length():
    """Verify horizontal focal length for 640px image and 90 deg FOV."""
    fx = calculate_optical_focal_length(image_width=640, fov_degrees=90.0)
    # fx = 320 / tan(45 deg) = 320.0
    assert pytest.approx(fx, rel=1e-3) == 320.0


def test_pixel_to_latlon_heading_north():
    """
    When heading is 0 deg (North) and pixel is at optical center (cx=320, cy=320):
    Lateral offset x_metro = 0.
    delta_north = depth_m, delta_east = 0.
    Latitude increases, Longitude remains constant.
    """
    cam_lat = -12.0560
    cam_lon = -77.0845
    depth_m = 10.0
    heading = 0.0

    lat_pothole, lon_pothole = pixel_to_latlon(
        pixel_x=320,
        pixel_y=320,
        depth_m=depth_m,
        cam_lat=cam_lat,
        cam_lon=cam_lon,
        heading=heading,
        image_width=640,
        image_height=640,
        fov=90.0,
        earth_radius=6371000.0
    )

    # Latitude should be strictly greater than camera latitude (heading north)
    assert lat_pothole > cam_lat
    # Longitude should be unchanged
    assert pytest.approx(lon_pothole, rel=1e-6) == cam_lon

    # Verify exact displacement formula
    expected_delta_lat = (depth_m / 6371000.0) * (180.0 / math.pi)
    assert pytest.approx(lat_pothole - cam_lat, rel=1e-5) == expected_delta_lat


def test_pixel_to_latlon_heading_east():
    """
    When heading is 90 deg (East) and pixel is at optical center:
    delta_north = 0, delta_east = depth_m.
    Latitude remains constant, Longitude increases.
    """
    cam_lat = -12.0560
    cam_lon = -77.0845
    depth_m = 15.0
    heading = 90.0

    lat_pothole, lon_pothole = pixel_to_latlon(
        pixel_x=320,
        pixel_y=320,
        depth_m=depth_m,
        cam_lat=cam_lat,
        cam_lon=cam_lon,
        heading=heading,
        image_width=640,
        image_height=640,
        fov=90.0,
        earth_radius=6371000.0
    )

    assert pytest.approx(lat_pothole, rel=1e-6) == cam_lat
    assert lon_pothole > cam_lon


def test_polygon_pixel_to_geopolygon():
    """Verify conversion of 2D pixel contour to a valid Shapely WGS-84 Polygon."""
    pixel_polygon = [
        (300.0, 300.0),
        (340.0, 300.0),
        (340.0, 340.0),
        (300.0, 340.0),
    ]
    poly = polygon_pixel_to_geopolygon(
        pixel_polygon=pixel_polygon,
        depth_m=8.0,
        cam_lat=-12.0560,
        cam_lon=-77.0845,
        heading=45.0
    )
    assert poly is not None
    assert poly.is_valid
    assert poly.geom_type == "Polygon"
    assert len(poly.exterior.coords) >= 4
