import os
import logging
from typing import List, Dict, Any, Tuple
from celery import Celery

from config.settings import settings
from database.session import SessionLocal
from database.models import Pothole
from ingestion.gsv_client import GSVDownloader
from ingestion.osm_sampler import sample_trajectory_points
from inference.pipeline import InferencePipeline
from geospatial.clustering import SpatialDeduplicator
from geoalchemy2.elements import WKTElement
from geoalchemy2.shape import from_shape

logger = logging.getLogger(__name__)

# Initialize Celery app
celery_app = Celery(
    "pothole_tasks",
    broker=settings.get_celery_broker_url(),
    backend=settings.get_celery_result_backend(),
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
)


@celery_app.task(name="tasks.inspect_trajectory_task")
def inspect_trajectory_task(
    waypoints: List[Tuple[float, float]],
    step_meters: float = 10.0
) -> Dict[str, Any]:
    """
    Celery background worker task for high-throughput batch pipeline execution:
    1. OpenStreetMap 10-meter trajectory sampling
    2. Concurrent Google Street View static frame download
    3. Deep learning inference (U-Net ROI -> YOLOv11 -> Monodepth2 -> DCI)
    4. DBSCAN geospatial deduplication (eps = 1.5m, Haversine)
    5. PostGIS database persistence
    """
    logger.info(f"Starting Celery trajectory task with {len(waypoints)} waypoints.")
    
    gsv = GSVDownloader()
    pipeline = InferencePipeline()
    deduplicator = SpatialDeduplicator(eps_meters=settings.DBSCAN_EPS_METERS)
    
    # 1. Trajectory sampling
    sampled_points = sample_trajectory_points(waypoints, step_meters=step_meters)
    
    # 2. Ingestion
    records = gsv.download_trajectory(sampled_points)
    
    # 3. Inference
    all_raw_detections = []
    for rec in records:
        dets = pipeline.process_frame(rec)
        all_raw_detections.extend(dets)
        
    # 4. Clustering & Deduplication
    deduplicated = deduplicator.cluster_and_deduplicate(all_raw_detections)
    
    # 5. Database persistence
    db = SessionLocal()
    persisted_ids = []
    try:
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
            persisted_ids.append(str(pothole.pothole_id))

        db.commit()
    except Exception as e:
        db.rollback()
        logger.error(f"Error persisting clustered potholes: {e}")
        raise
    finally:
        db.close()

    return {
        "status": "COMPLETED",
        "sampled_frames": len(sampled_points),
        "valid_panoramas": len(records),
        "raw_detections": len(all_raw_detections),
        "deduplicated_potholes": len(deduplicated),
        "pothole_ids": persisted_ids,
    }
