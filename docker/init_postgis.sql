-- PostGIS Schema Initialization for Automated Pothole Detection & Mapping Pipeline
-- Based on UNMSM Specification (Víctor Leandro Zavala Culis)

CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- Main Potholes persistence table
CREATE TABLE IF NOT EXISTS p_potholes (
    pothole_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    pano_id VARCHAR(64) NOT NULL,
    confidence FLOAT CHECK (confidence BETWEEN 0 AND 1),
    area_m2 NUMERIC(6, 2),
    dci_score NUMERIC(4, 2),
    severity_level VARCHAR(15) CHECK (severity_level IN ('LOW', 'MEDIUM', 'CRITICAL')),
    capture_date DATE,
    detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    location GEOMETRY(Point, 4326) NOT NULL,
    bounding_polygon GEOMETRY(Polygon, 4326)
);

-- Geospatial and performance indexes
CREATE INDEX IF NOT EXISTS idx_potholes_location ON p_potholes USING GIST (location);
CREATE INDEX IF NOT EXISTS idx_potholes_dci ON p_potholes (dci_score DESC);
CREATE INDEX IF NOT EXISTS idx_potholes_pano_id ON p_potholes (pano_id);
CREATE INDEX IF NOT EXISTS idx_potholes_severity ON p_potholes (severity_level);
