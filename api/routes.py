import logging
import uuid
from typing import Optional, List, Dict, Any
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query, status, BackgroundTasks
from sqlalchemy.orm import Session
from sqlalchemy import func, text, desc
from geoalchemy2.elements import WKTElement
from geoalchemy2.shape import to_shape, from_shape
from shapely.geometry import Point

from database.session import get_db
from database.models import Pothole
from config.settings import settings
from .schemas import (
    GeoJSONFeatureCollection,
    GeoJSONFeature,
    PointInspectionRequest,
    TrajectoryInspectionRequest,
    PotholeStatsResponse,
    TaskStatusResponse
)
from ingestion.gsv_client import GSVDownloader
from ingestion.osm_sampler import sample_trajectory_points
from inference.pipeline import InferencePipeline
from geospatial.clustering import SpatialDeduplicator

logger = logging.getLogger(__name__)

router = APIRouter(prefix="", tags=["Potholes & Geospatial Pipeline"])

# Shared singleton instances for inference and ingestion
gsv_downloader = GSVDownloader()
inference_pipeline = InferencePipeline()
deduplicator = SpatialDeduplicator(eps_meters=settings.DBSCAN_EPS_METERS)


@router.get("/potholes", response_model=GeoJSONFeatureCollection)
def get_potholes(
    min_lat: Optional[float] = Query(None, ge=-90.0, le=90.0, description="Bounding Box Min Latitude"),
    min_lon: Optional[float] = Query(None, ge=-180.0, le=180.0, description="Bounding Box Min Longitude"),
    max_lat: Optional[float] = Query(None, ge=-90.0, le=90.0, description="Bounding Box Max Latitude"),
    max_lon: Optional[float] = Query(None, ge=-180.0, le=180.0, description="Bounding Box Max Longitude"),
    bbox: Optional[str] = Query(None, description="Standard GeoJSON BBox: 'min_lon,min_lat,max_lon,max_lat'"),
    severity: Optional[str] = Query(None, pattern="^(LOW|MEDIUM|CRITICAL)$", description="Filter by severity level"),
    min_confidence: Optional[float] = Query(0.0, ge=0.0, le=1.0, description="Minimum confidence filter"),
    min_dci: Optional[float] = Query(0.0, ge=0.0, le=1.0, description="Minimum DCI score filter"),
    limit: int = Query(200, ge=1, le=1000, description="Max features returned"),
    offset: int = Query(0, ge=0, description="Offset pagination"),
    db: Session = Depends(get_db)
):
    """
    Retrieves detected potholes filtered by geographic Bounding Box in standardized
    GeoJSON FeatureCollection format. Ready for direct consumption by Google Maps JS API.
    """
    # Parse bbox parameter if provided as comma-separated string
    if bbox:
        try:
            parts = [float(p.strip()) for p in bbox.split(",")]
            if len(parts) == 4:
                min_lon, min_lat, max_lon, max_lat = parts
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid bbox format. Expected 'min_lon,min_lat,max_lon,max_lat'")

    query = db.query(Pothole)

    # Apply PostGIS spatial bounding box query if coordinates are supplied
    has_bbox = all(v is not None for v in [min_lat, min_lon, max_lat, max_lon])
    if has_bbox:
        try:
            # PostGIS ST_MakeEnvelope(xmin, ymin, xmax, ymax, srid) => (min_lon, min_lat, max_lon, max_lat, 4326)
            envelope = func.ST_MakeEnvelope(min_lon, min_lat, max_lon, max_lat, 4326)
            query = query.filter(func.ST_Within(Pothole.location, envelope))
        except Exception as e:
            logger.warning(f"Spatial query fallback: {e}")

    # Attribute filtering
    if severity:
        query = query.filter(Pothole.severity_level == severity)
    if min_confidence and min_confidence > 0.0:
        query = query.filter(Pothole.confidence >= min_confidence)
    if min_dci and min_dci > 0.0:
        query = query.filter(Pothole.dci_score >= min_dci)

    # Order by severity criticality and timestamp
    query = query.order_by(desc(Pothole.dci_score), desc(Pothole.detected_at))

    total_count = query.count()
    records = query.offset(offset).limit(limit).all()

    features = [r.to_geojson_feature() for r in records]

    return {
        "type": "FeatureCollection",
        "features": features,
        "total_count": total_count,
    }


@router.get("/potholes/stats", response_model=PotholeStatsResponse)
def get_pothole_stats(db: Session = Depends(get_db)):
    """Provides statistical aggregation of detected road deterioration."""
    total = db.query(Pothole).count()
    low = db.query(Pothole).filter(Pothole.severity_level == "LOW").count()
    med = db.query(Pothole).filter(Pothole.severity_level == "MEDIUM").count()
    crit = db.query(Pothole).filter(Pothole.severity_level == "CRITICAL").count()

    avg_dci = db.query(func.avg(Pothole.dci_score)).scalar() or 0.0
    total_area = db.query(func.sum(Pothole.area_m2)).scalar() or 0.0

    return {
        "total_detected": total,
        "low_severity_count": low,
        "medium_severity_count": med,
        "critical_severity_count": crit,
        "avg_dci_score": round(float(avg_dci), 2),
        "total_damaged_area_m2": round(float(total_area), 2),
    }


@router.get("/potholes/{pothole_id}", response_model=GeoJSONFeature)
def get_pothole_by_id(pothole_id: str, db: Session = Depends(get_db)):
    """Retrieves a single pothole by UUID in GeoJSON format."""
    try:
        p_uuid = uuid.UUID(pothole_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid UUID format")

    pothole = db.query(Pothole).filter(Pothole.pothole_id == p_uuid).first()
    if not pothole:
        raise HTTPException(status_code=404, detail="Pothole not found")

    return pothole.to_geojson_feature()


@router.post("/pipeline/inspect-point", status_code=status.HTTP_201_CREATED)
def inspect_point(
    request: PointInspectionRequest,
    db: Session = Depends(get_db)
):
    """
    Executes synchronous inspection pipeline for a single coordinate:
    1. Validates GSV panorama availability.
    2. Downloads static frame (640x640, pitch -35, fov 90).
    3. Executes U-Net ROI asphalt filtering.
    4. Detects potholes via YOLOv11-seg.
    5. Estimates metric depth and DCI score.
    6. Georeferences to WGS-84 and persists in PostGIS.
    """
    logger.info(f"Triggering point inspection at ({request.lat}, {request.lon})")
    record = gsv_downloader.fetch_single_frame(
        lat=request.lat,
        lon=request.lon,
        heading=request.heading
    )

    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No Google Street View panorama available at ({request.lat}, {request.lon})"
        )

    candidates = inference_pipeline.process_frame(record)
    saved_features = []

    for item in candidates:
        point_geom = WKTElement(f"POINT({item['longitude']} {item['latitude']})", srid=4326)
        poly_geom = None
        if item.get("bounding_polygon"):
            poly_geom = from_shape(item["bounding_polygon"], srid=4326)

        pothole = Pothole(
            pano_id=item["pano_id"],
            confidence=item["confidence"],
            area_m2=item["area_m2"],
            dci_score=item["dci_score"],
            severity_level=item["severity_level"],
            capture_date=item["capture_date"],
            location=point_geom,
            bounding_polygon=poly_geom
        )
        db.add(pothole)
        db.flush()
        db.refresh(pothole)
        saved_features.append(pothole.to_geojson_feature())

    db.commit()

    return {
        "status": "SUCCESS",
        "pano_id": record.pano_id,
        "potholes_found": len(saved_features),
        "features": saved_features,
    }


def _run_trajectory_pipeline_sync(
    waypoints: List[tuple],
    step_meters: float,
    db: Session
) -> Dict[str, Any]:
    """Internal runner for trajectory sampling, inference, DBSCAN deduplication, and persistence."""
    sampled_points = sample_trajectory_points(waypoints, step_meters=step_meters)
    logger.info(f"Sampled {len(sampled_points)} inspection frames along trajectory.")

    # 1. Ingestion
    records = gsv_downloader.download_trajectory(sampled_points)
    
    # 2. Ingestion & Inference
    all_raw_detections: List[Dict[str, Any]] = []
    for rec in records:
        dets = inference_pipeline.process_frame(rec)
        all_raw_detections.extend(dets)

    # 3. Geospatial DBSCAN Deduplication (eps = 1.5m)
    deduplicated = deduplicator.cluster_and_deduplicate(all_raw_detections)
    logger.info(f"DBSCAN: Consolidated {len(all_raw_detections)} raw sightings into {len(deduplicated)} unique potholes.")

    # 4. PostGIS Persistence
    persisted_features = []
    for item in deduplicated:
        point_geom = WKTElement(f"POINT({item['longitude']} {item['latitude']})", srid=4326)
        poly_geom = None
        if item.get("bounding_polygon"):
            try:
                poly_geom = from_shape(item["bounding_polygon"], srid=4326)
            except Exception:
                poly_geom = None

        pothole = Pothole(
            pano_id=item["pano_id"],
            confidence=item["confidence"],
            area_m2=item.get("area_m2"),
            dci_score=item["dci_score"],
            severity_level=item["severity_level"],
            capture_date=item.get("capture_date"),
            location=point_geom,
            bounding_polygon=poly_geom
        )
        db.add(pothole)
        db.flush()
        db.refresh(pothole)
        persisted_features.append(pothole.to_geojson_feature())

    db.commit()

    return {
        "total_frames_sampled": len(sampled_points),
        "valid_panoramas": len(records),
        "raw_detections": len(all_raw_detections),
        "deduplicated_potholes": len(persisted_features),
        "features": persisted_features,
    }


@router.post("/pipeline/inspect-trajectory", status_code=status.HTTP_202_ACCEPTED)
def inspect_trajectory(
    request: TrajectoryInspectionRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """
    Submits a trajectory inspection task.
    Interpolates road network every 10 meters, downloads GSV frames,
    executes detection, applies DBSCAN deduplication (radius 1.5m), and stores in PostGIS.
    """
    task_id = str(uuid.uuid4())
    logger.info(f"Scheduled trajectory task {task_id} with {len(request.waypoints)} waypoints.")

    # Run as FastAPI background task
    background_tasks.add_task(
        _run_trajectory_pipeline_sync,
        request.waypoints,
        request.step_meters,
        db
    )

    return {
        "task_id": task_id,
        "status": "PROCESSING",
        "message": f"Trajectory inspection launched for {len(request.waypoints)} waypoints.",
        "step_meters": request.step_meters,
    }
