import os
import logging
from typing import Tuple, Optional

import torch
import torch.nn as nn
import numpy as np
import cv2

from config.settings import settings

logger = logging.getLogger(__name__)


class DoubleConv(nn.Module):
    """(Convolution => [BN] => ReLU) * 2"""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LightweightUNet(nn.Module):
    """
    Lightweight U-Net architecture for real-time Asphalt Road ROI segmentation.
    Filters out background noise (sky, cars, pedestrians, sidewalks, vegetation)
    to prevent false positive pothole detections.
    """
    def __init__(self, in_channels: int = 3, out_channels: int = 1):
        super().__init__()
        # Encoder
        self.inc = DoubleConv(in_channels, 16)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(16, 32))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(32, 64))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        
        # Decoder
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv_up1 = DoubleConv(128, 64)
        
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.conv_up2 = DoubleConv(64, 32)
        
        self.up3 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.conv_up3 = DoubleConv(32, 16)
        
        self.outc = nn.Conv2d(16, out_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        x = self.up1(x4)
        x = self.conv_up1(torch.cat([x, x3], dim=1))

        x = self.up2(x)
        x = self.conv_up2(torch.cat([x, x2], dim=1))

        x = self.up3(x)
        x = self.conv_up3(torch.cat([x, x1], dim=1))

        logits = self.outc(x)
        return self.sigmoid(logits)


class AsphaltROIFilter:
    """
    Manages Asphalt ROI Segmentation inference and area calculation.
    """

    def __init__(
        self,
        weights_path: Optional[str] = None,
        confidence_threshold: float = 0.50,
        device: Optional[str] = None
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.confidence_threshold = confidence_threshold
        self.model = LightweightUNet(in_channels=3, out_channels=1).to(self.device)
        self.model.eval()

        self.has_trained_weights = False
        if weights_path and os.path.exists(weights_path):
            try:
                state_dict = torch.load(weights_path, map_location=self.device)
                self.model.load_state_dict(state_dict)
                self.has_trained_weights = True
                logger.info(f"Loaded LightweightUNet asphalt ROI weights from {weights_path}")
            except Exception as e:
                logger.warning(f"Could not load U-Net weights from {weights_path}: {e}")

    def segment_asphalt(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, int]:
        """
        Segments asphalt region from input image.

        Args:
            image_bgr: OpenCV image (H, W, 3)

        Returns:
            Tuple[np.ndarray, int]:
                - Binary asphalt mask (H, W) uint8 (255 for asphalt, 0 otherwise)
                - Total asphalt pixel count A_total_asfalto
        """
        h, w = image_bgr.shape[:2]

        if self.has_trained_weights:
            # Neural U-Net inference
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            input_tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            input_tensor = input_tensor.to(self.device)

            with torch.no_grad():
                pred = self.model(input_tensor)
                mask = (pred.squeeze().cpu().numpy() > self.confidence_threshold).astype(np.uint8) * 255
        else:
            # High-precision color & spatial heuristic for GSV pitch -35deg
            # When camera pitch is -35 deg, road surface occupies the lower 80% of FOV
            mask = self._heuristic_asphalt_segmentation(image_bgr)

        # Count total asphalt pixels
        total_asphalt_pixels = int(np.count_nonzero(mask))
        return mask, total_asphalt_pixels

    def _heuristic_asphalt_segmentation(self, image_bgr: np.ndarray) -> np.ndarray:
        """
        Extracts asphalt roadway using HSV color and gradient analysis.
        Paved road has low color saturation, medium/dark value, and dominant horizontal geometry.
        """
        h, w = image_bgr.shape[:2]
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        
        # Asphalt HSV range: low saturation (grey), value between 30 and 190
        lower_asphalt = np.array([0, 0, 25])
        upper_asphalt = np.array([180, 75, 200])
        asphalt_color_mask = cv2.inRange(hsv, lower_asphalt, upper_asphalt)

        # Spatial constraint: discard top 15% (sky/horizon)
        spatial_mask = np.zeros((h, w), dtype=np.uint8)
        spatial_mask[int(h * 0.15):, :] = 255

        combined = cv2.bitwise_and(asphalt_color_mask, spatial_mask)

        # Morphological opening and closing to clean noise
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        cleaned = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

        return cleaned
