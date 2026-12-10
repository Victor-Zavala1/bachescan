import os
import io
import logging
from typing import Optional, Dict, Any, List, Union
from dataclasses import dataclass
from datetime import datetime, date

import requests
import numpy as np
import cv2
from PIL import Image

from config.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class GSVMetadata:
    """Metadata response from Google Street View Metadata API."""
    status: str
    pano_id: Optional[str] = None
    lat: Optional[float] = None
    lon: Optional[float] = None
    date: Optional[str] = None
    copyright: Optional[str] = None
    is_available: bool = False
    raw_response: Optional[Dict[str, Any]] = None


@dataclass
class GSVImageRecord:
    """Complete image package downloaded from Google Street View."""
    pano_id: str
    image: np.ndarray  # OpenCV BGR format (H, W, 3)
    cam_lat: float
    cam_lon: float
    heading: float
    pitch: float
    fov: float
    capture_date: Optional[date]
    file_path: Optional[str] = None


class GSVDownloader:
    """
    Client for Google Street View Metadata & Static Image APIs.
    Downloads street pavement images with optimized camera optics:
    size=640x640, pitch=-35 degrees, fov=90 degrees.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        cache_dir: Optional[str] = None,
        image_size: str = "640x640",
        pitch: float = -35.0,
        fov: float = 90.0,
        timeout: int = 15,
        mock_mode_if_no_key: bool = True
    ):
        self.api_key = api_key or settings.GOOGLE_STREET_VIEW_API_KEY
        self.cache_dir = cache_dir or settings.DOWNLOAD_CACHE_DIR
        self.image_size = image_size
        self.pitch = pitch
        self.fov = fov
        self.timeout = timeout
        self.mock_mode = mock_mode_if_no_key and (not self.api_key or self.api_key.startswith("YOUR_"))

        os.makedirs(self.cache_dir, exist_ok=True)
        if self.mock_mode:
            logger.info("GSVDownloader running in simulation/mock mode (no valid API key detected).")

    def get_metadata(
        self,
        lat: float,
        lon: float,
        search_radius_m: int = 50
    ) -> GSVMetadata:
        """
        Validates availability of Street View imagery and retrieves pano_id.
        Endpoint: https://maps.googleapis.com/maps/api/streetview/metadata
        """
        if self.mock_mode:
            # Deterministic mock metadata for local testing and CI/CD pipelines
            pano_mock = f"mock_pano_{abs(hash((lat, lon))) % 1000000:06d}"
            return GSVMetadata(
                status="OK",
                pano_id=pano_mock,
                lat=lat,
                lon=lon,
                date="2024-05",
                copyright="© Google (Simulation Mode)",
                is_available=True,
                raw_response={"status": "OK", "pano_id": pano_mock}
            )

        params = {
            "location": f"{lat},{lon}",
            "radius": search_radius_m,
            "key": self.api_key,
        }

        try:
            response = requests.get(
                settings.GSV_METADATA_URL,
                params=params,
                timeout=self.timeout
            )
            response.raise_for_status()
            data = response.json()
            status = data.get("status", "UNKNOWN")

            if status == "OK":
                location_info = data.get("location", {})
                return GSVMetadata(
                    status="OK",
                    pano_id=data.get("pano_id"),
                    lat=location_info.get("lat", lat),
                    lon=location_info.get("lng", lon),
                    date=data.get("date"),
                    copyright=data.get("copyright"),
                    is_available=True,
                    raw_response=data
                )
            else:
                logger.warning(f"GSV Metadata returned status '{status}' for ({lat}, {lon})")
                return GSVMetadata(
                    status=status,
                    is_available=False,
                    raw_response=data
                )

        except requests.RequestException as e:
            logger.error(f"Error querying GSV Metadata API for ({lat}, {lon}): {e}")
            return GSVMetadata(
                status="REQUEST_FAILED",
                is_available=False,
                raw_response={"error": str(e)}
            )

    def download_image(
        self,
        lat: float,
        lon: float,
        heading: float = 0.0,
        pano_id: Optional[str] = None
    ) -> Optional[np.ndarray]:
        """
        Downloads a single static image targeting the asphalt pavement.
        Applies size=640x640, pitch=-35, fov=90.
        Returns OpenCV BGR numpy array or None on failure.
        """
        if self.mock_mode:
            return self._generate_synthetic_road_image()

        params = {
            "size": self.image_size,
            "pitch": int(self.pitch),
            "fov": int(self.fov),
            "heading": int(heading % 360),
            "key": self.api_key,
        }

        if pano_id:
            params["pano"] = pano_id
        else:
            params["location"] = f"{lat},{lon}"

        try:
            response = requests.get(
                settings.GSV_STATIC_URL,
                params=params,
                timeout=self.timeout
            )
            response.raise_for_status()

            # Verify response is an image
            content_type = response.headers.get("Content-Type", "")
            if "image" not in content_type:
                logger.error(f"GSV Static API returned non-image Content-Type: {content_type}")
                return None

            image_bytes = np.frombuffer(response.content, np.uint8)
            bgr_image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
            return bgr_image

        except requests.RequestException as e:
            logger.error(f"Error downloading GSV image for ({lat}, {lon}): {e}")
            return None

    def fetch_single_frame(
        self,
        lat: float,
        lon: float,
        heading: float = 0.0,
        save_to_disk: bool = True
    ) -> Optional[GSVImageRecord]:
        """
        Validates metadata and fetches the pavement frame in one call.
        """
        meta = self.get_metadata(lat, lon)
        if not meta.is_available or not meta.pano_id:
            logger.info(f"No Street View imagery available at ({lat}, {lon})")
            return None

        actual_lat = meta.lat or lat
        actual_lon = meta.lon or lon

        image_bgr = self.download_image(
            lat=actual_lat,
            lon=actual_lon,
            heading=heading,
            pano_id=meta.pano_id
        )

        if image_bgr is None:
            return None

        # Parse capture date
        parsed_date: Optional[date] = None
        if meta.date:
            try:
                # Dates from GSV are often 'YYYY-MM' or 'YYYY-MM-DD'
                parts = meta.date.split("-")
                year = int(parts[0])
                month = int(parts[1]) if len(parts) > 1 else 1
                day = int(parts[2]) if len(parts) > 2 else 1
                parsed_date = date(year, month, day)
            except Exception:
                parsed_date = None

        file_path = None
        if save_to_disk:
            filename = f"{meta.pano_id}_{int(heading)}deg.jpg"
            file_path = os.path.join(self.cache_dir, filename)
            cv2.imwrite(file_path, image_bgr)

        return GSVImageRecord(
            pano_id=meta.pano_id,
            image=image_bgr,
            cam_lat=actual_lat,
            cam_lon=actual_lon,
            heading=heading,
            pitch=self.pitch,
            fov=self.fov,
            capture_date=parsed_date,
            file_path=file_path
        )

    def download_trajectory(
        self,
        trajectory_points: List[Dict[str, float]],
        save_to_disk: bool = True
    ) -> List[GSVImageRecord]:
        """
        Iterates over a sampled trajectory (list of dicts with 'lat', 'lon', 'heading')
        and downloads frames for all valid panorama positions.
        """
        records: List[GSVImageRecord] = []
        for idx, pt in enumerate(trajectory_points):
            lat = pt["lat"]
            lon = pt["lon"]
            heading = pt.get("heading", 0.0)
            logger.info(f"Processing trajectory point {idx + 1}/{len(trajectory_points)}: ({lat}, {lon})")
            
            record = self.fetch_single_frame(
                lat=lat,
                lon=lon,
                heading=heading,
                save_to_disk=save_to_disk
            )
            if record:
                records.append(record)

        return records

    def _generate_synthetic_road_image(self) -> np.ndarray:
        """
        Generates a realistic synthetic road frame with asphalt texture and simulated potholes
        for test execution and simulation when no active Google Maps API key is provided.
        """
        h, w = settings.GSV_IMAGE_HEIGHT, settings.GSV_IMAGE_WIDTH
        
        # Asphalt dark grey background with texture noise
        road = np.full((h, w, 3), 75, dtype=np.uint8)
        noise = np.random.randint(-15, 15, (h, w, 3), dtype=np.int16)
        road = np.clip(road.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Upper region: horizon / sidewalk
        cv2.line(road, (0, int(h * 0.2)), (w, int(h * 0.2)), (140, 140, 140), 2)
        cv2.rectangle(road, (0, 0), (w, int(h * 0.2)), (180, 180, 180), -1)

        # Lane markings
        cv2.line(road, (int(w * 0.5), int(h * 0.2)), (int(w * 0.5), h), (255, 255, 255), 4)

        # Simulated pothole at center-bottom: dark irregular ellipse
        center = (int(w * 0.45), int(h * 0.70))
        axes = (55, 35)
        angle = 20
        cv2.ellipse(road, center, axes, angle, 0, 360, (30, 28, 25), -1)
        # Inner depth shadow
        cv2.ellipse(road, (center[0] - 5, center[1] + 2), (axes[0] - 15, axes[1] - 10), angle, 0, 360, (15, 15, 15), -1)

        return road
