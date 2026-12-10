import os
import logging
from contextlib import asynccontextmanager
from typing import Dict, Any

from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, RedirectResponse
from fastapi.staticfiles import StaticFiles

from sqlalchemy import text
from config.settings import settings
from database.session import engine
from database.init_db import init_database
from api.routes import router as api_router
from api.streetview import router as streetview_router, browser_maps_key
from api.feedback import router as feedback_router
from api.webgpu import router as webgpu_router

# Configure root logger
logging.basicConfig(
    level=logging.INFO if not settings.DEBUG else logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("pothole-pipeline")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application startup and shutdown lifespan events.
    Synchronizes PostGIS spatial tables and warms up pipelines.
    """
    logger.info(f"Starting {settings.APP_NAME} in [{settings.APP_ENV}] mode...")
    
    # Run database migrations and extension verification
    db_ok = init_database()
    if db_ok:
        logger.info("Database connectivity and PostGIS extensions verified.")
    else:
        logger.warning("Database initialization was incomplete. Operating with available backends.")

    # Load the default pothole model on the GPU and run one dummy inference so the first request is fast
    try:
        from inference.model_registry import registry, device_info
        registry.get().warmup()
        hw = device_info()
        logger.info(f"Default model '{registry.default_id()}' ready on {hw.get('gpu', hw['device'])}.")
    except Exception as e:
        logger.warning(f"Model warm-up failed: {e}")

    yield

    logger.info("Shutting down Pothole Detection & Mapping Pipeline...")


app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "Automated Pothole Detection & Mapping Pipeline via Google Street View API. "
        "Integrates U-Net (Asphalt ROI), YOLOv11-seg (Damage Detection), "
        "Monodepth2 (Metric Depth Estimation), Local Planar Georeferencing, "
        "Haversine DBSCAN Spatial Clustering (eps=1.5m), and PostGIS GeoJSON endpoints "
        "standardized for Google Maps JS API consumption."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Enable CORS for Google Maps JS API, Mapbox, and web frontend clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount REST API router with configured prefix
app.include_router(api_router, prefix=settings.API_PREFIX)
app.include_router(streetview_router, prefix=settings.API_PREFIX)
app.include_router(feedback_router, prefix=settings.API_PREFIX)
app.include_router(webgpu_router, prefix=settings.API_PREFIX)

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")


@app.get("/app/config.js", include_in_schema=False)
def web_config() -> Response:
    """Runtime configuration for the browser client (Maps JavaScript API key and API prefix)."""
    import json
    cfg = {"mapsKey": browser_maps_key(), "apiPrefix": settings.API_PREFIX}
    return Response(f"window.APP_CONFIG = {json.dumps(cfg)};", media_type="application/javascript")


@app.get("/app", include_in_schema=False)
def web_redirect() -> RedirectResponse:
    return RedirectResponse("/app/")


@app.middleware("http")
async def no_stale_web_files(request, call_next):
    """The browser must revalidate the web client on every load, or an old app.js/styles.css can run against a new server."""
    response = await call_next(request)
    if request.url.path.startswith("/app"):
        response.headers["Cache-Control"] = "no-cache"
    return response


if os.path.isdir(WEB_DIR):
    app.mount("/app", StaticFiles(directory=WEB_DIR, html=True), name="web")

# Detectores en ONNX para la inferencia en el navegador (WebGPU); el navegador los guarda en su caché
WEB_MODELS_DIR = os.path.join(settings.POTHOLE_MODELS_DIR, "web")
if os.path.isdir(WEB_MODELS_DIR):
    app.mount("/webmodels", StaticFiles(directory=WEB_MODELS_DIR), name="webmodels")


@app.get("/", tags=["System Information"])
def root_info() -> Dict[str, Any]:
    """Provides system metadata, documentation links, and operational status."""
    return {
        "project": settings.APP_NAME,
        "author": "Víctor Leandro Zavala Culis (UNMSM)",
        "version": "1.0.0",
        "documentation": "/docs",
        "interactive_map": "/app/",
        "api_endpoints": {
            "potholes_geojson": f"{settings.API_PREFIX}/potholes",
            "potholes_stats": f"{settings.API_PREFIX}/potholes/stats",
            "inspect_point": f"{settings.API_PREFIX}/pipeline/inspect-point",
            "inspect_trajectory": f"{settings.API_PREFIX}/pipeline/inspect-trajectory",
        },
        "optics_parameters": {
            "fov": settings.GSV_FOV,
            "pitch": settings.GSV_PITCH,
            "resolution": f"{settings.GSV_IMAGE_WIDTH}x{settings.GSV_IMAGE_HEIGHT}",
            "dbscan_eps_meters": settings.DBSCAN_EPS_METERS,
        }
    }


@app.get("/health", tags=["System Information"])
def healthcheck() -> Dict[str, Any]:
    """Performs deep health check across database and runtime components."""
    health_status: Dict[str, Any] = {
        "status": "healthy",
        "database": "unknown",
        "redis": "unknown",
    }

    if os.getenv("TESTING") == "1":
        health_status["database"] = "testing-active"
        health_status["redis"] = "testing-active"
        return health_status

    # Verify Database connectivity
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        health_status["database"] = "connected"
    except Exception as e:
        health_status["database"] = f"unreachable ({e})"
        health_status["status"] = "degraded"

    # Verify Redis connectivity
    try:
        import redis
        r = redis.Redis(host=settings.REDIS_HOST, port=settings.REDIS_PORT, db=settings.REDIS_DB, socket_timeout=1.0)
        r.ping()
        health_status["redis"] = "connected"
    except Exception as e:
        health_status["redis"] = f"unreachable ({e})"
        # If redis is optional in dev, keep status degraded instead of failing completely

    return health_status


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )
