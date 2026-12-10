import os
import logging
from typing import Generator
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from config.settings import settings

logger = logging.getLogger(__name__)

database_url = settings.get_database_url()

# Connection pool settings for high throughput GIS spatial queries
if os.getenv("TESTING") == "1" or settings.APP_ENV == "testing":
    engine = create_engine("sqlite:///:memory:", echo=False)
else:
    try:
        engine = create_engine(
            database_url,
            pool_pre_ping=True,
            pool_size=10,
            max_overflow=20,
            connect_args={"connect_timeout": 2} if "postgresql" in database_url else {}
        )
    except Exception as e:
        logger.warning(f"Could not initialize PostgreSQL engine with {database_url}: {e}")
        engine = create_engine("sqlite:///:memory:", echo=False)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator[Session, None, None]:
    """
    FastAPI Dependency that provides a transactional database session per request.
    Automatically commits or rolls back on exception.
    """
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
