import os
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application Settings and Environment Configuration
    Automated Pothole Detection & Mapping Pipeline via Google Street View API
    """
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # General App Config
    APP_NAME: str = "Automated Pothole Detection & Mapping Pipeline"
    APP_ENV: str = "development"
    DEBUG: bool = True
    API_PREFIX: str = "/api/v1"
    PORT: int = 8000
    HOST: str = "0.0.0.0"

    # Google Street View API
    GOOGLE_STREET_VIEW_API_KEY: str = ""
    GSV_METADATA_URL: str = "https://maps.googleapis.com/maps/api/streetview/metadata"
    GSV_STATIC_URL: str = "https://maps.googleapis.com/maps/api/streetview"
    
    # GSV Acquisition Optics Parameters (UNMSM Spec)
    GSV_IMAGE_WIDTH: int = 640
    GSV_IMAGE_HEIGHT: int = 640
    GSV_PITCH: float = -35.0  # -35 degrees pointing down toward road surface
    GSV_FOV: float = 90.0     # 90 degrees horizontal Field of View
    GSV_CAMERA_HEIGHT_M: float = 2.0  # Standard GSV camera mount height above ground

    # Geodesy & Earth Constants
    EARTH_RADIUS_M: float = 6371000.0  # WGS-84 mean radius in meters

    # PostgreSQL / PostGIS Database Config
    POSTGRES_USER: str = "gisuser"
    POSTGRES_PASSWORD: str = "gispassword"
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "pothole_gis"
    DATABASE_URL: Optional[str] = None

    # Redis & Celery Config
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    CELERY_BROKER_URL: Optional[str] = None
    CELERY_RESULT_BACKEND: Optional[str] = None

    # Inference Models & Thresholds
    YOLO_MODEL_PATH: str = "yolo11n-seg.pt"
    YOLO_CONF_THRESHOLD: float = 0.25
    YOLO_IOU_THRESHOLD: float = 0.45
    ROI_ASPHALT_CONF_THRESHOLD: float = 0.50

    # Interactive Street View prototype
    GOOGLE_MAPS_JS_API_KEY: str = ""  # browser key (Maps JavaScript API); falls back to the Street View key
    POTHOLE_SEG_WEIGHTS: str = os.path.join("models", "pothole_yolo11n_seg.pt")
    POTHOLE_SEG_CONF: float = 0.35
    POTHOLE_MODELS_DIR: str = "models"
    POTHOLE_SEG_MODEL: str = "yolosam"     # default model id (see inference/model_registry.py); falls back to the first available
    INFERENCE_DEVICE: str = "auto"         # "auto" (CUDA if available), "cuda:0" or "cpu"
    INFERENCE_HALF: bool = True            # FP16 for YOLO on CUDA (ignored on CPU)
    ROAD_FILTER_MODEL: str = "nvidia/segformer-b1-finetuned-cityscapes-1024-1024"
    ROAD_FILTER_MIN_FRACTION: float = 0.30  # min. road fraction of the ring around a detection; off by default: on the
                                            # close-up validation photos it only lowered recall (training/mejoras_precision.json)
    FEEDBACK_DIR: str = os.path.join(os.getcwd(), "data", "feedback")
    STREETVIEW_CAMERA_HEIGHT_M: float = 2.5  # typical Street View car rig height
    DETECTIONS_STORE: str = os.path.join(os.getcwd(), "data", "streetview_detections.geojson")

    # Damage Condition Index (DCI) Formulation Weights
    # DCI = w1 * (A_pothole_pixels / A_asphalt_pixels) + w2 * Confidence
    DCI_WEIGHT_AREA: float = 0.60
    DCI_WEIGHT_CONFIDENCE: float = 0.40

    # Severity Categorization Thresholds
    DCI_LOW_THRESHOLD: float = 0.35
    DCI_CRITICAL_THRESHOLD: float = 0.70

    # Geospatial Clustering (DBSCAN)
    DBSCAN_EPS_METERS: float = 1.50
    DBSCAN_MIN_SAMPLES: int = 1

    # Storage & Cache Directories
    DATA_DIR: str = os.path.join(os.getcwd(), "data")
    DOWNLOAD_CACHE_DIR: str = os.path.join(os.getcwd(), "data", "downloads")

    def get_database_url(self) -> str:
        if self.DATABASE_URL:
            if self.DATABASE_URL.startswith("postgresql://"):
                return self.DATABASE_URL.replace("postgresql://", "postgresql+psycopg2://", 1)
            return self.DATABASE_URL
        return (
            f"postgresql+psycopg2://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@"
            f"{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    def get_celery_broker_url(self) -> str:
        if self.CELERY_BROKER_URL:
            return self.CELERY_BROKER_URL
        return f"redis://{self.REDIS_HOST}:{self.REDIS_PORT}/{self.REDIS_DB}"

    def get_celery_result_backend(self) -> str:
        if self.CELERY_RESULT_BACKEND:
            return self.CELERY_RESULT_BACKEND
        return f"redis://{self.REDIS_HOST}:{self.REDIS_PORT}/{self.REDIS_DB}"


settings = Settings()

# Ensure local runtime directories exist
os.makedirs(settings.DATA_DIR, exist_ok=True)
os.makedirs(settings.DOWNLOAD_CACHE_DIR, exist_ok=True)
