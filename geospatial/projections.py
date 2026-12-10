import math
from typing import Tuple, List, Optional
from shapely.geometry import Polygon

from config.settings import settings


def calculate_optical_focal_length(
    image_width: int = 640,
    fov_degrees: float = 90.0
) -> float:
    """
    Computes horizontal focal length fx in pixel units using pinhole model:
    fx = (W / 2) / tan(FOV_rad / 2)
    For 640px and 90 deg FOV, fx = 320 / tan(45 deg) = 320.0
    """
    fov_rad = math.radians(fov_degrees)
    return (image_width / 2.0) / math.tan(fov_rad / 2.0)


def estimate_depth_from_pitch(
    pixel_y: float,
    cam_height_m: float = 2.0,
    pitch_degrees: float = -35.0,
    image_height: int = 640,
    fov_degrees: float = 90.0,
    min_depth: float = 0.5,
    max_depth: float = 50.0
) -> float:
    """
    Estimates optical ground distance Z_metro when monocular depth map is uncalibrated,
    using camera elevation h_cam, camera pitch tilt alpha, and pixel ray angle:
    ray_angle_y = arctan((pixel_y - cy) / fy)
    ground_angle = -pitch - ray_angle_y
    Z_ground = cam_height_m / tan(ground_angle)
    """
    fy = calculate_optical_focal_length(image_height, fov_degrees)
    cy = image_height / 2.0
    
    # Angular deviation from optical axis (positive downwards)
    delta_alpha = math.atan((pixel_y - cy) / fy)
    
    # Camera pitch is negative downward, so downward angle is -pitch_degrees
    total_downward_angle = math.radians(-pitch_degrees) + delta_alpha
    
    # Avoid zero or negative angles (rays parallel or pointing to sky)
    if total_downward_angle <= 0.05:
        return max_depth
    
    depth = cam_height_m / math.sin(total_downward_angle)
    return max(min_depth, min(depth, max_depth))


def pixel_to_latlon(
    pixel_x: float,
    pixel_y: float,
    depth_m: float,
    cam_lat: float,
    cam_lon: float,
    heading: float,
    pitch: float = -35.0,
    image_width: int = 640,
    image_height: int = 640,
    fov: float = 90.0,
    earth_radius: float = 6371000.0
) -> Tuple[float, float]:
    """
    Converts 2D image coordinates (pixel_x, pixel_y) and optical depth (depth_m)
    to real geographic coordinates (lat_pothole, lon_pothole) using local planar
    equirectangular projection equations defined in UNMSM specification Section 3.3.

    Mathematical formulation:
    1. fx = (W / 2) / tan(FOV / 2)
    2. x_metro = ((pixel_x - cx) * depth_m) / fx
    3. For points with py != cy, ground plane projection adjusts forward distance:
       delta_z = ((cy - pixel_y) * depth_m) / (fy * sin(-pitch))
       z_effective = depth_m + delta_z
    4. theta = heading * (pi / 180)
    5. Delta_N = z_effective * cos(theta) - x_metro * sin(theta)
    6. Delta_E = z_effective * sin(theta) + x_metro * cos(theta)
    7. Lat_pothole = Lat_cam + (Delta_N / R_tierra) * (180 / pi)
    8. Lon_pothole = Lon_cam + (Delta_E / (R_tierra * cos(Lat_cam * pi / 180))) * (180 / pi)

    Args:
        pixel_x: Horizontal pixel coordinate [0, image_width - 1]
        pixel_y: Vertical pixel coordinate [0, image_height - 1]
        depth_m: Distance along optical axis in meters
        cam_lat: Camera latitude in decimal degrees (WGS84)
        cam_lon: Camera longitude in decimal degrees (WGS84)
        heading: Vehicle heading in degrees [0, 360) (0 = North, 90 = East)
        pitch: Camera vertical pitch tilt in degrees (default -35.0)
        image_width: Image width in pixels (default 640)
        image_height: Image height in pixels (default 640)
        fov: Field of view in degrees (default 90.0)
        earth_radius: Earth mean radius in meters (default 6,371,000 m)

    Returns:
        Tuple[float, float]: (lat_pothole, lon_pothole) in decimal degrees WGS84
    """
    # Optical center
    cx = image_width / 2.0
    cy = image_height / 2.0

    # Horizontal and vertical focal length in pixels
    fx = calculate_optical_focal_length(image_width, fov)
    fy = calculate_optical_focal_length(image_height, fov)

    # Lateral metric offset (positive to the right of camera)
    x_metro = ((pixel_x - cx) * depth_m) / fx

    # Forward ground projection delta along optical ray elevation
    pitch_rad = math.radians(abs(pitch))
    sin_pitch = math.sin(pitch_rad) if math.sin(pitch_rad) > 0.05 else math.sin(math.radians(35.0))
    delta_z = ((cy - pixel_y) * depth_m) / (fy * sin_pitch)
    z_effective = max(0.1, depth_m + delta_z)

    # Vehicle heading in radians
    theta = math.radians(heading)

    # Local planar displacements (North and East in meters)
    delta_north = (z_effective * math.cos(theta)) - (x_metro * math.sin(theta))
    delta_east = (z_effective * math.sin(theta)) + (x_metro * math.cos(theta))

    # Geodesic delta translations
    lat_rad = math.radians(cam_lat)
    delta_lat = (delta_north / earth_radius) * (180.0 / math.pi)
    delta_lon = (delta_east / (earth_radius * math.cos(lat_rad))) * (180.0 / math.pi)

    lat_pothole = cam_lat + delta_lat
    lon_pothole = cam_lon + delta_lon

    return lat_pothole, lon_pothole


def polygon_pixel_to_geopolygon(
    pixel_polygon: List[Tuple[float, float]],
    depth_m: float,
    cam_lat: float,
    cam_lon: float,
    heading: float,
    pitch: float = -35.0,
    image_width: int = 640,
    image_height: int = 640,
    fov: float = 90.0,
    earth_radius: float = 6371000.0
) -> Optional[Polygon]:
    """
    Projects a 2D contour polygon (list of pixel tuples [(x1, y1), (x2, y2), ...])
    into a real-world WGS-84 Polygon (Shapely) with coordinates [(lon, lat), ...].
    """
    if len(pixel_polygon) < 3:
        return None

    geo_coords = []
    for px, py in pixel_polygon:
        lat, lon = pixel_to_latlon(
            pixel_x=px,
            pixel_y=py,
            depth_m=depth_m,
            cam_lat=cam_lat,
            cam_lon=cam_lon,
            heading=heading,
            pitch=pitch,
            image_width=image_width,
            image_height=image_height,
            fov=fov,
            earth_radius=earth_radius
        )
        # Shapely & GeoJSON standard uses [lon, lat]
        geo_coords.append((lon, lat))

    # Ensure closed polygon
    if geo_coords[0] != geo_coords[-1]:
        geo_coords.append(geo_coords[0])

    try:
        poly = Polygon(geo_coords)
        if not poly.is_valid:
            poly = poly.buffer(0)
        return poly
    except Exception:
        return None
