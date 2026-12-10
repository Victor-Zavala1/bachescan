import pytest
from geospatial.dci import DCICalculator


def test_dci_calculation_and_weights():
    """
    Test UNMSM DCI equation:
    DCI = w1 * (A_pothole / A_asphalt) + w2 * Confidence
    With w1=0.6, w2=0.4.
    If area_ratio = 0.5, confidence = 0.8:
    DCI = 0.6 * 0.5 + 0.4 * 0.8 = 0.3 + 0.32 = 0.62
    """
    calc = DCICalculator(weight_area=0.6, weight_confidence=0.4)
    dci = calc.calculate_dci(
        pothole_pixel_area=5000.0,
        asphalt_roi_pixel_area=10000.0,
        confidence=0.8
    )
    assert pytest.approx(dci, rel=1e-3) == 0.62


def test_dci_severity_classification():
    """Verify categorical classification: LOW (<0.35), MEDIUM [0.35, 0.70), CRITICAL (>=0.70)."""
    calc = DCICalculator(low_threshold=0.35, critical_threshold=0.70)
    assert calc.classify_severity(0.20) == "LOW"
    assert calc.classify_severity(0.35) == "MEDIUM"
    assert calc.classify_severity(0.69) == "MEDIUM"
    assert calc.classify_severity(0.70) == "CRITICAL"
    assert calc.classify_severity(0.95) == "CRITICAL"


def test_estimate_physical_area_m2():
    """
    Verify physical area calculation in square meters.
    At depth = 6.4 meters, fx = 320:
    pixel_pitch_m = 6.4 / 320 = 0.02 m/pixel (2 cm per pixel)
    pixel area = 0.02 * 0.02 = 0.0004 m2/pixel
    For 1,000 pixels: 1000 * 0.0004 = 0.40 m2
    """
    calc = DCICalculator()
    area_m2 = calc.estimate_physical_area_m2(
        pothole_pixel_area=1000.0,
        depth_m=6.4,
        image_width=640,
        fov_degrees=90.0
    )
    assert pytest.approx(area_m2, rel=1e-2) == 0.40
