import numpy as np
from typing import List, Dict, Any, Optional
from sklearn.cluster import DBSCAN
from shapely.geometry import Polygon

from config.settings import settings


class SpatialDeduplicator:
    """
    DBSCAN-based geospatial clustering and deduplication engine.
    Merges duplicate detections of the same pothole from consecutive GSV frames
    using the Haversine distance metric with an epsilon radius of 1.5 meters.
    """

    def __init__(
        self,
        eps_meters: float = 1.5,
        min_samples: int = 1,
        earth_radius_m: float = 6371000.0,
    ):
        self.eps_meters = eps_meters
        self.min_samples = min_samples
        self.earth_radius_m = earth_radius_m
        # Epsilon in radians for sklearn's haversine metric: eps / R
        self.eps_radians = self.eps_meters / self.earth_radius_m

    def cluster_and_deduplicate(
        self,
        detections: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Deduplicates candidate detections.

        Args:
            detections: List of dicts, each containing:
                - 'latitude': float
                - 'longitude': float
                - 'confidence': float
                - 'dci_score': float
                - 'severity_level': str ('LOW', 'MEDIUM', 'CRITICAL')
                - 'area_m2': float
                - 'pano_id': str
                - 'capture_date': date or str
                - 'bounding_polygon': Optional[Polygon or dict]

        Returns:
            List[Dict[str, Any]]: Consolidated deduplicated pothole records
        """
        if not detections:
            return []

        if len(detections) == 1:
            return [detections[0]]

        # Prepare (lat, lon) matrix in radians for haversine
        coords_deg = np.array([
            [d["latitude"], d["longitude"]] for d in detections
        ], dtype=np.float64)
        coords_rad = np.radians(coords_deg)

        # Execute DBSCAN with haversine distance
        db = DBSCAN(
            eps=self.eps_radians,
            min_samples=self.min_samples,
            metric="haversine",
            algorithm="ball_tree"
        )
        labels = db.fit_predict(coords_rad)

        unique_labels = set(labels)
        consolidated: List[Dict[str, Any]] = []

        for label in unique_labels:
            # Cluster indices
            cluster_indices = np.where(labels == label)[0]
            cluster_items = [detections[i] for i in cluster_indices]

            if len(cluster_items) == 1:
                consolidated.append(cluster_items[0])
                continue

            # Compute centroid weighted by detection confidence
            confidences = np.array([max(0.01, item.get("confidence", 0.5)) for item in cluster_items])
            total_weight = np.sum(confidences)
            
            lats = np.array([item["latitude"] for item in cluster_items])
            lons = np.array([item["longitude"] for item in cluster_items])
            
            centroid_lat = float(np.sum(lats * confidences) / total_weight)
            centroid_lon = float(np.sum(lons * confidences) / total_weight)

            # Max confidence and DCI score
            best_item = max(cluster_items, key=lambda x: x.get("confidence", 0.0))
            max_confidence = float(max(item.get("confidence", 0.0) for item in cluster_items))
            max_dci = float(max(item.get("dci_score", 0.0) for item in cluster_items))

            # Average area in m2
            areas = [item.get("area_m2") for item in cluster_items if item.get("area_m2") is not None]
            avg_area = float(np.mean(areas)) if areas else None

            # Collect unique pano_ids
            pano_ids = list({item.get("pano_id") for item in cluster_items if item.get("pano_id")})
            primary_pano = best_item.get("pano_id", pano_ids[0] if pano_ids else "unknown")

            consolidated_record = {
                "latitude": centroid_lat,
                "longitude": centroid_lon,
                "confidence": round(max_confidence, 4),
                "dci_score": round(max_dci, 2),
                "severity_level": best_item.get("severity_level", "MEDIUM"),
                "area_m2": round(avg_area, 2) if avg_area is not None else None,
                "pano_id": primary_pano,
                "pano_ids": pano_ids,
                "capture_date": best_item.get("capture_date"),
                "bounding_polygon": best_item.get("bounding_polygon"),
                "cluster_size": len(cluster_items),
            }
            consolidated.append(consolidated_record)

        return consolidated


def cluster_potholes_dbscan(
    detections: List[Dict[str, Any]],
    eps_meters: float = 1.5
) -> List[Dict[str, Any]]:
    """Convenience wrapper for DBSCAN deduplication."""
    deduplicator = SpatialDeduplicator(
        eps_meters=eps_meters,
        earth_radius_m=settings.EARTH_RADIUS_M
    )
    return deduplicator.cluster_and_deduplicate(detections)
