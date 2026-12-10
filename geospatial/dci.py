import math
from typing import Tuple, Dict, Any, Literal
from config.settings import settings
from .projections import calculate_optical_focal_length

SeverityLevel = Literal["LOW", "MEDIUM", "CRITICAL"]


class DCICalculator:
    """
    Damage Condition Index (DCI) and Road Deterioration Severity Calculator.
    Implements the UNMSM mathematical formulation:
    DCI = w1 * (A_pothole_pixels / A_asphalt_pixels) + w2 * Confidence
    """

    def __init__(
        self,
        weight_area: float = 0.60,
        weight_confidence: float = 0.40,
        low_threshold: float = 0.35,
        critical_threshold: float = 0.70,
    ):
        self.w1 = weight_area
        self.w2 = weight_confidence
        self.low_threshold = low_threshold
        self.critical_threshold = critical_threshold

    def calculate_dci(
        self,
        pothole_pixel_area: float,
        asphalt_roi_pixel_area: float,
        confidence: float
    ) -> float:
        """
        Calculates raw and normalized DCI score bounded in [0.0, 1.0].
        
        Args:
            pothole_pixel_area: Total pixels belonging to the pothole segmentation mask.
            asphalt_roi_pixel_area: Total pixels identified as asphalt roadway by U-Net ROI.
            confidence: YOLOv11 model confidence score [0.0, 1.0].

        Returns:
            float: DCI score in range [0.0, 1.0].
        """
        # Guard against zero division
        if asphalt_roi_pixel_area <= 0:
            asphalt_roi_pixel_area = float(settings.GSV_IMAGE_WIDTH * settings.GSV_IMAGE_HEIGHT)

        # Relative damage area ratio
        area_ratio = min(1.0, max(0.0, pothole_pixel_area / asphalt_roi_pixel_area))
        conf_clamped = min(1.0, max(0.0, confidence))

        raw_dci = (self.w1 * area_ratio) + (self.w2 * conf_clamped)
        return min(1.0, max(0.0, raw_dci))

    def classify_severity(self, dci_score: float) -> SeverityLevel:
        """
        Maps a continuous DCI score to an operational severity category:
        - LOW: [0.0, 0.35)
        - MEDIUM: [0.35, 0.70)
        - CRITICAL: [0.70, 1.00]
        """
        if dci_score < self.low_threshold:
            return "LOW"
        elif dci_score < self.critical_threshold:
            return "MEDIUM"
        else:
            return "CRITICAL"

    def estimate_physical_area_m2(
        self,
        pothole_pixel_area: float,
        depth_m: float,
        image_width: int = 640,
        fov_degrees: float = 90.0
    ) -> float:
        """
        Estimates the physical surface area of the pothole in square meters (m²)
        using pinhole camera geometry and optical depth:
        pixel_pitch_m = depth_m / fx
        area_m2 = pothole_pixel_area * (pixel_pitch_m ** 2)
        """
        fx = calculate_optical_focal_length(image_width, fov_degrees)
        meters_per_pixel = depth_m / fx
        area_m2 = pothole_pixel_area * (meters_per_pixel ** 2)
        return max(0.01, round(area_m2, 2))

    def evaluate(
        self,
        pothole_pixel_area: float,
        asphalt_roi_pixel_area: float,
        confidence: float,
        depth_m: float,
        image_width: int = 640,
        fov_degrees: float = 90.0
    ) -> Dict[str, Any]:
        """Complete evaluation returning dci_score, severity_level, and physical area_m2."""
        dci = self.calculate_dci(pothole_pixel_area, asphalt_roi_pixel_area, confidence)
        severity = self.classify_severity(dci)
        area_m2 = self.estimate_physical_area_m2(
            pothole_pixel_area, depth_m, image_width, fov_degrees
        )
        return {
            "dci_score": round(dci, 2),
            "severity_level": severity,
            "area_m2": area_m2,
        }


# Global default instance
default_dci_calculator = DCICalculator(
    weight_area=settings.DCI_WEIGHT_AREA,
    weight_confidence=settings.DCI_WEIGHT_CONFIDENCE,
    low_threshold=settings.DCI_LOW_THRESHOLD,
    critical_threshold=settings.DCI_CRITICAL_THRESHOLD,
)


def calculate_dci(pothole_pixel_area: float, asphalt_roi_pixel_area: float, confidence: float) -> float:
    return default_dci_calculator.calculate_dci(pothole_pixel_area, asphalt_roi_pixel_area, confidence)


def classify_severity(dci_score: float) -> SeverityLevel:
    return default_dci_calculator.classify_severity(dci_score)
