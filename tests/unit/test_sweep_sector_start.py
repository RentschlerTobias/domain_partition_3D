"""Sector start angle of the sweep: detector frame -> global x-y angle, and the strategy's start from the mid angle."""
import numpy as np

from hexdp.contracts import Feature
from hexdp.detect.rotation import _global_start_deg, frame, to_cyl
from hexdp.strategies.sweep.plugin import sector_start


def _local_angle(p, a, deg):
    """angle in the detector's local frame of a global x-y direction at deg"""
    P = np.array([[np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0.0]])
    return float(to_cyl(P, p, a)[1][0])


def test_global_start_of_a_sector_about_plus_and_minus_z():
    p = np.zeros(3)
    for a in (np.array([0, 0, 1.0]), np.array([0, 0, -1.0])):
        e3 = frame(p, a)[2]
        span = np.radians(90)
        # the sector covers global -45..45 deg; its local start is the end with the smaller local angle
        t_lo = _local_angle(p, a, -45.0) if e3[2] > 0 else _local_angle(p, a, 45.0)
        assert abs(_global_start_deg(p, a, t_lo, span) - (-45.0)) < 1e-9


def test_full_revolution_starts_at_zero():
    assert _global_start_deg(np.zeros(3), np.array([0, 0, 1.0]), 1.0, 2 * np.pi) == 0.0


def test_sector_start_from_mid_angle():
    f = Feature("sweep", {"mid_deg": 0.02, "start_deg": -44.96}, confidence=1.0, reasons=[])
    assert abs(sector_start([f], 90.0) - (-44.98)) < 1e-9
    assert sector_start([Feature("sweep", {"mid_deg": 45.0}, confidence=1.0, reasons=[])], 90.0) == 0.0
    assert sector_start([], 90.0) == 0.0
