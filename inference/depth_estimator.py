import logging
import math
from typing import Optional, Tuple, List

import numpy as np
import cv2
import torch
import torch.nn as nn

from config.settings import settings
from geospatial.projections import estimate_depth_from_pitch

logger = logging.getLogger(__name__)


class Monodepth2Estimator:
    """
    Monocular Depth Estimator for Street View Pavement Images.
    Produces dense metric depth maps Z(u, v) calibrated with camera mount height
    and optical pitch tilt (-35 degrees).
    """

    def __init__(
        self,
        cam_height_m: float = 2.0,
        pitch_degrees: float = -35.0,
        fov_degrees: float = 90.0,
        device: Optional[str] = None
    ):
        self.cam_height_m = cam_height_m
        self.pitch_degrees = pitch_degrees
        self.fov_degrees = fov_degrees
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.torch_model = None

    def predict_depth_map(self, image_bgr: np.ndarray) -> np.ndarray:
        """
        Computes metric depth map Z_metro for every pixel (H, W).
        Uses ground plane optical geometry calibrated with camera height and pitch.
        """
        h, w = image_bgr.shape[:2]
        depth_map = np.zeros((h, w), dtype=np.float32)

        # Precompute vertical pixel depths based on ground intersection geometry
        for y in range(h):
            row_depth = estimate_depth_from_pitch(
                pixel_y=float(y),
                cam_height_m=self.cam_height_m,
                pitch_degrees=self.pitch_degrees,
                image_height=h,
                fov_degrees=self.fov_degrees
            )
            depth_map[y, :] = row_depth

        return depth_map

    def get_pothole_depth(
        self,
        centroid: Tuple[float, float],
        polygon_pixels: Optional[List[Tuple[float, float]]] = None,
        image_shape: Tuple[int, int] = (640, 640)
    ) -> float:
        """
        Extracts the metric optical depth Z_metro in meters for a detected pothole.

        Args:
            centroid: (cx, cy) in pixel coordinates
            polygon_pixels: List of contour points [(x, y), ...]
            image_shape: (height, width)

        Returns:
            float: Estimated optical depth Z_metro in meters
        """
        cx, cy = centroid
        h, w = image_shape

        # When a polygon is available, compute the robust median depth of its pixels
        if polygon_pixels and len(polygon_pixels) >= 3:
            pts_y = [pt[1] for pt in polygon_pixels]
            median_y = float(np.median(pts_y))
            target_y = median_y
        else:
            target_y = cy

        depth = estimate_depth_from_pitch(
            pixel_y=target_y,
            cam_height_m=self.cam_height_m,
            pitch_degrees=self.pitch_degrees,
            image_height=h,
            fov_degrees=self.fov_degrees
        )

        return round(float(depth), 2)
