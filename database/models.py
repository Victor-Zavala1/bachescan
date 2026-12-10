import uuid
from typing import Any, Dict, Optional
from datetime import datetime, date

from sqlalchemy import (
    Column,
    String,
    Float,
    Numeric,
    Date,
    DateTime,
    CheckConstraint,
    Index,
    func,
)
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import declarative_base
from geoalchemy2 import Geometry
from geoalchemy2.shape import to_shape
from shapely.geometry import mapping

Base = declarative_base()


class Pothole(Base):
    """
    SQLAlchemy ORM Model for table 'p_potholes'.
    Stores georeferenced road pavement damage detected via Google Street View.
    Compliant with UNMSM research specification (Víctor Leandro Zavala Culis).
    """
    __tablename__ = "p_potholes"
    __table_args__ = (
        CheckConstraint("confidence >= 0.0 AND confidence <= 1.0", name="chk_pothole_confidence"),
        CheckConstraint("severity_level IN ('LOW', 'MEDIUM', 'CRITICAL')", name="chk_pothole_severity"),
        Index("idx_potholes_location", "location", postgresql_using="gist"),
        Index("idx_potholes_dci", "dci_score"),
    )

    # Primary key UUID
    pothole_id = Column(
        PG_UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        nullable=False,
    )

    # Google Street View panorama identifier
    pano_id = Column(String(64), nullable=False, index=True)

    # YOLOv11 detection confidence score [0.0, 1.0]
    confidence = Column(Float, nullable=False)

    # Physical damage area in square meters (derived from depth map)
    area_m2 = Column(Numeric(6, 2), nullable=True)

    # Damage Criticality Index (0.00 to 1.00 / 10.00)
    dci_score = Column(Numeric(4, 2), nullable=False)

    # Categorical severity ('LOW', 'MEDIUM', 'CRITICAL')
    severity_level = Column(String(15), nullable=False, index=True)

    # Date when the GSV panorama was captured
    capture_date = Column(Date, nullable=True)

    # Timestamp of pipeline detection
    detected_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Georeferenced Point in WGS-84 (SRID 4326)
    location = Column(
        Geometry(geometry_type="POINT", srid=4326),
        nullable=False,
    )

    # Metric polygon boundary projected in WGS-84 (SRID 4326)
    bounding_polygon = Column(
        Geometry(geometry_type="POLYGON", srid=4326),
        nullable=True,
    )

    def get_coordinates(self) -> Dict[str, float]:
        """
        Extracts latitude and longitude from the PostGIS point geometry.
        Returns dict with keys: 'longitude', 'latitude'.
        """
        if self.location is None:
            return {"longitude": 0.0, "latitude": 0.0}
        shape = to_shape(self.location)
        return {"longitude": float(shape.x), "latitude": float(shape.y)}

    def to_geojson_feature(self) -> Dict[str, Any]:
        """
        Converts the Pothole instance to a standard GeoJSON Feature object,
        optimized for direct consumption by Google Maps JS API (map.data.loadGeoJson)
        and Mapbox GL JS.
        """
        coords = self.get_coordinates()
        
        feature: Dict[str, Any] = {
            "type": "Feature",
            "id": str(self.pothole_id),
            "geometry": {
                "type": "Point",
                "coordinates": [coords["longitude"], coords["latitude"]],
            },
            "properties": {
                "pothole_id": str(self.pothole_id),
                "pano_id": self.pano_id,
                "confidence": round(float(self.confidence), 4) if self.confidence is not None else None,
                "area_m2": float(self.area_m2) if self.area_m2 is not None else None,
                "dci_score": float(self.dci_score) if self.dci_score is not None else None,
                "severity_level": self.severity_level,
                "capture_date": self.capture_date.isoformat() if self.capture_date else None,
                "detected_at": self.detected_at.isoformat() if self.detected_at else None,
            },
        }

        # Include polygon boundary if present
        if self.bounding_polygon is not None:
            try:
                poly_shape = to_shape(self.bounding_polygon)
                feature["properties"]["bounding_polygon"] = mapping(poly_shape)
            except Exception:
                feature["properties"]["bounding_polygon"] = None

        return feature

    def to_dict(self) -> Dict[str, Any]:
        """Dictionary serialization for API responses."""
        coords = self.get_coordinates()
        return {
            "pothole_id": str(self.pothole_id),
            "pano_id": self.pano_id,
            "confidence": float(self.confidence) if self.confidence is not None else None,
            "area_m2": float(self.area_m2) if self.area_m2 is not None else None,
            "dci_score": float(self.dci_score) if self.dci_score is not None else None,
            "severity_level": self.severity_level,
            "latitude": coords["latitude"],
            "longitude": coords["longitude"],
            "capture_date": self.capture_date.isoformat() if self.capture_date else None,
            "detected_at": self.detected_at.isoformat() if self.detected_at else None,
        }

    def __repr__(self) -> str:
        return (
            f"<Pothole(id={self.pothole_id}, pano={self.pano_id}, "
            f"severity={self.severity_level}, dci={self.dci_score})>"
        )
