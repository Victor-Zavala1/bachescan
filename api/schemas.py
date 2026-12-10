from typing import List, Optional, Dict, Any, Tuple
from pydantic import BaseModel, Field
from datetime import date, datetime


class PointInspectionRequest(BaseModel):
    """Request payload to trigger inspection on a single coordinate."""
    lat: float = Field(..., ge=-90.0, le=90.0, description="Latitude in decimal degrees (WGS-84)")
    lon: float = Field(..., ge=-180.0, le=180.0, description="Longitude in decimal degrees (WGS-84)")
    heading: float = Field(0.0, ge=0.0, lt=360.0, description="Vehicle camera heading in degrees [0, 360)")


class TrajectoryInspectionRequest(BaseModel):
    """Request payload to trigger inspection over a trajectory/corridor."""
    waypoints: List[Tuple[float, float]] = Field(
        ...,
        min_length=2,
        description="List of (lat, lon) waypoints along the road network"
    )
    step_meters: float = Field(
        10.0,
        ge=5.0,
        le=50.0,
        description="Sampling interval along trajectory (default 10m)"
    )


class GeoJSONGeometry(BaseModel):
    """GeoJSON Geometry Object."""
    type: str = "Point"
    coordinates: List[float]  # [lon, lat]


class GeoJSONFeatureProperties(BaseModel):
    """Properties payload of a Pothole GeoJSON Feature."""
    pothole_id: str
    pano_id: str
    confidence: Optional[float]
    area_m2: Optional[float]
    dci_score: Optional[float]
    severity_level: str
    capture_date: Optional[str]
    detected_at: Optional[str]
    bounding_polygon: Optional[Dict[str, Any]] = None


class GeoJSONFeature(BaseModel):
    """Standard GeoJSON Feature."""
    type: str = "Feature"
    id: str
    geometry: GeoJSONGeometry
    properties: GeoJSONFeatureProperties


class GeoJSONFeatureCollection(BaseModel):
    """Standard GeoJSON FeatureCollection consumed by Google Maps JS API."""
    type: str = "FeatureCollection"
    features: List[GeoJSONFeature]
    total_count: int


class PotholeStatsResponse(BaseModel):
    """Aggregated pothole statistics."""
    total_detected: int
    low_severity_count: int
    medium_severity_count: int
    critical_severity_count: int
    avg_dci_score: float
    total_damaged_area_m2: float


class TaskStatusResponse(BaseModel):
    """Celery background task status response."""
    task_id: str
    status: str
    result: Optional[Dict[str, Any]] = None
