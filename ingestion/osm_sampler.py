import math
from typing import List, Dict, Tuple, Any, Optional
import requests
import logging

from config.settings import settings

logger = logging.getLogger(__name__)


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Computes great-circle distance between two points on Earth in meters."""
    r = settings.EARTH_RADIUS_M
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (math.sin(delta_phi / 2.0) ** 2) + \
        math.cos(phi1) * math.cos(phi2) * (math.sin(delta_lambda / 2.0) ** 2)
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return r * c


def calculate_bearing_degrees(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Computes forward compass azimuth/heading from point 1 to point 2 in degrees [0, 360)."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_lambda = math.radians(lon2 - lon1)

    y = math.sin(delta_lambda) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(delta_lambda)
    bearing_rad = math.atan2(y, x)
    bearing_deg = (math.degrees(bearing_rad) + 360.0) % 360.0
    return bearing_deg


def sample_trajectory_points(
    waypoints: List[Tuple[float, float]],
    step_meters: float = 10.0
) -> List[Dict[str, float]]:
    """
    Interpolates a sequence of GPS coordinates (lat, lon) at fixed equidistant intervals
    (default 10 meters, complying with UNMSM section 3.1) and computes the camera heading.

    Args:
        waypoints: List of (latitude, longitude) tuples.
        step_meters: Sampling distance interval in meters (default 10.0m).

    Returns:
        List of dicts: [{'lat': float, 'lon': float, 'heading': float, 'distance_m': float}]
    """
    if not waypoints:
        return []

    if len(waypoints) == 1:
        return [{"lat": waypoints[0][0], "lon": waypoints[0][1], "heading": 0.0, "distance_m": 0.0}]

    sampled_points: List[Dict[str, float]] = []
    total_accumulated_distance = 0.0

    for i in range(len(waypoints) - 1):
        lat_start, lon_start = waypoints[i]
        lat_end, lon_end = waypoints[i + 1]

        segment_length = haversine_distance_m(lat_start, lon_start, lat_end, lon_end)
        heading = calculate_bearing_degrees(lat_start, lon_start, lat_end, lon_end)

        if segment_length <= 0.0:
            continue

        num_steps = max(1, int(math.floor(segment_length / step_meters)))

        for step in range(num_steps):
            fraction = (step * step_meters) / segment_length
            interp_lat = lat_start + fraction * (lat_end - lat_start)
            interp_lon = lon_start + fraction * (lon_end - lon_start)

            sampled_points.append({
                "lat": round(interp_lat, 7),
                "lon": round(interp_lon, 7),
                "heading": round(heading, 2),
                "distance_m": round(total_accumulated_distance + (step * step_meters), 2),
            })

        total_accumulated_distance += segment_length

    # Append destination waypoint
    last_lat, last_lon = waypoints[-1]
    last_heading = sampled_points[-1]["heading"] if sampled_points else 0.0
    sampled_points.append({
        "lat": round(last_lat, 7),
        "lon": round(last_lon, 7),
        "heading": round(last_heading, 2),
        "distance_m": round(total_accumulated_distance, 2),
    })

    return sampled_points


class OSMSampler:
    """OpenStreetMap Road Network Query and Trajectory Generator."""

    def __init__(self, overpass_url: str = "https://overpass-api.de/api/interpreter"):
        self.overpass_url = overpass_url

    def fetch_road_segment(
        self,
        min_lat: float,
        min_lon: float,
        max_lat: float,
        max_lon: float,
        timeout: int = 15
    ) -> List[List[Tuple[float, float]]]:
        """
        Queries Overpass API for paved roadway ways within a bounding box.
        Returns a list of coordinate lines [[(lat, lon), ...]].
        """
        query = f"""
        [out:json][timeout:{timeout}];
        (
          way["highway"~"primary|secondary|tertiary|residential"]
             ({min_lat},{min_lon},{max_lat},{max_lon});
        );
        out geom;
        """
        try:
            resp = requests.post(self.overpass_url, data={"data": query}, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            lines = []
            for element in data.get("elements", []):
                geometry = element.get("geometry", [])
                if len(geometry) >= 2:
                    line = [(pt["lat"], pt["lon"]) for pt in geometry]
                    lines.append(line)
            return lines
        except Exception as e:
            logger.warning(f"Could not fetch OSM roadway segment from Overpass: {e}")
            # Fallback to straight line connecting opposite corners of the bbox
            return [[(min_lat, min_lon), (max_lat, max_lon)]]
