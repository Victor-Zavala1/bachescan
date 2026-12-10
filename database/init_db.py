import logging
import os
from sqlalchemy import text
from .session import engine
from .models import Base

logger = logging.getLogger(__name__)


def init_database() -> bool:
    """
    Initializes PostgreSQL database with PostGIS extensions and creates all tables.
    Safe to call repeatedly (idempotent).
    """
    if os.getenv("TESTING") == "1":
        logger.info("TESTING mode active: skipping PostGIS extension initialization.")
        return True

    logger.info("Initializing PostGIS database schema...")
    try:
        with engine.connect() as conn:
            # Enable PostGIS and UUID extension if supported by backend
            try:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis;"))
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS \"uuid-ossp\";"))
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS pgcrypto;"))
                conn.commit()
                logger.info("PostGIS and crypto extensions verified.")
            except Exception as ext_err:
                logger.warning(f"Could not enable PostGIS extensions (normal if using non-Postgres DB): {ext_err}")
                conn.rollback()

        # Create all declared tables
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables successfully synchronized.")
        return True
    except Exception as e:
        logger.error(f"Database initialization encountered an error: {e}")
        return False


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    init_database()
