import logging
from typing import List, Dict, Any, Optional

import numpy as np

from config.settings import settings
from ingestion.gsv_client import GSVImageRecord
from .roi_filter import AsphaltROIFilter
from .detector import YOLOv11Detector, PotholeDetection
from .depth_estimator import Monodepth2Estimator
from geospatial.projections import pixel_to_latlon, polygon_pixel_to_geopolygon
from geospatial.dci import default_dci_calculator

logger = logging.getLogger(__name__)


class InferencePipeline:
    """
    End-to-End Deep Learning & Spatial Pipeline Coordinator.
    Sequentially executes:
      1. Asphalt Road ROI Segmentation (Lightweight U-Net)
      2. Pothole Instance Detection (YOLOv11-seg)
      3. Metric Depth Estimation (Monodepth2)
      4. Damage Criticality Index (DCI) & Severity Classification
      5. Georeferencing (Pixel -> Real WGS-84 Lat/Lon & Polygon)
    """

    def __init__(
        self,
        roi_filter: Optional[AsphaltROIFilter] = None,
        detector: Optional[YOLOv11Detector] = None,
        depth_estimator: Optional[Monodepth2Estimator] = None,
    ):
        self.roi_filter = roi_filter or AsphaltROIFilter()
        self.detector = detector or YOLOv11Detector()
        self.depth_estimator = depth_estimator or Monodepth2Estimator(
            cam_height_m=settings.GSV_CAMERA_HEIGHT_M,
            pitch_degrees=settings.GSV_PITCH,
            fov_degrees=settings.GSV_FOV
        )
        self.dci_calculator = default_dci_calculator

    def process_frame(self, record: GSVImageRecord) -> List[Dict[str, Any]]:
        """
        Processes a single GSV frame through the full inference pipeline.

        Args:
            record: GSVImageRecord containing image and metadata

        Returns:
            List[Dict[str, Any]]: Georeferenced pothole candidate records
        """
        image_bgr = record.image
        h, w = image_bgr.shape[:2]

        # Step 1: Asphalt ROI Segmentation (Lightweight U-Net)
        asphalt_mask, total_asphalt_pixels = self.roi_filter.segment_asphalt(image_bgr)
        logger.debug(f"Pano {record.pano_id}: Asphalt ROI pixel count = {total_asphalt_pixels}")

        # Step 2: YOLOv11 Instance Detection inside Asphalt ROI
        detections = self.detector.detect(image_bgr, asphalt_roi_mask=asphalt_mask)
        if not detections:
            logger.debug(f"Pano {record.pano_id}: No potholes detected.")
            return []

        results: List[Dict[str, Any]] = []

        for det in detections:
            cx, cy = det.centroid

            # Step 3: Metric Depth Estimation
            depth_m = self.depth_estimator.get_pothole_depth(
                centroid=(cx, cy),
                polygon_pixels=det.polygon_pixels,
                image_shape=(h, w)
            )

            # Step 4: DCI Score & Severity Assessment
            eval_metrics = self.dci_calculator.evaluate(
                pothole_pixel_area=det.pixel_area,
                asphalt_roi_pixel_area=float(total_asphalt_pixels),
                confidence=det.confidence,
                depth_m=depth_m,
                image_width=w,
                fov_degrees=record.fov
            )

            # Step 5: Georeferencing (Pixel -> Real WGS-84 Lat/Lon)
            pothole_lat, pothole_lon = pixel_to_latlon(
                pixel_x=cx,
                pixel_y=cy,
                depth_m=depth_m,
                cam_lat=record.cam_lat,
                cam_lon=record.cam_lon,
                heading=record.heading,
                image_width=w,
                image_height=h,
                fov=record.fov,
                earth_radius=settings.EARTH_RADIUS_M
            )

            # Project polygon boundary to WGS-84
            geo_polygon = polygon_pixel_to_geopolygon(
                pixel_polygon=det.polygon_pixels,
                depth_m=depth_m,
                cam_lat=record.cam_lat,
                cam_lon=record.cam_lon,
                heading=record.heading,
                image_width=w,
                image_height=h,
                fov=record.fov,
                earth_radius=settings.EARTH_RADIUS_M
            )

            candidate = {
                "pano_id": record.pano_id,
                "latitude": pothole_lat,
                "longitude": pothole_lon,
                "confidence": det.confidence,
                "area_m2": eval_metrics["area_m2"],
                "dci_score": eval_metrics["dci_score"],
                "severity_level": eval_metrics["severity_level"],
                "depth_m": depth_m,
                "capture_date": record.capture_date,
                "bounding_polygon": geo_polygon,
                "pixel_centroid": (cx, cy),
            }
            results.append(candidate)

        logger.info(f"Pano {record.pano_id}: {len(results)} pothole(s) detected and georeferenced.")
        return results
