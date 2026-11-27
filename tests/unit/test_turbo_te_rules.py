"""TE point rules of the c5 layout (layout2d.camber_te_index) and the outer side option."""
import numpy as np

from hexdp.strategies.turbo.layout2d import camber_te_index


def _staggered_ellipse(angle_deg, n=1200, a=1.0, b=0.05):
    """Closed loop of a thin ellipse (a 'blade' with round LE and TE) turned by angle, starting at the LE (min mu),
    counter-clockwise."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    P = np.c_[a * np.cos(t), b * np.sin(t)]
    c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    P = P @ np.array([[c, s], [-s, c]])
    i = int(np.argmin(P[:, 0]))
    return np.roll(P, -i, axis=0)


def test_camber_tip_is_the_end_of_the_chord_on_a_staggered_round_te():
    B = _staggered_ellipse(-45.0)
    tip = np.array([np.cos(np.radians(-45.0)), np.sin(np.radians(-45.0))])
    i_cam = camber_te_index(B)
    i_mu = int(np.argmax(B[:, 0]))
    # the camber rule finds the tip of the TE (the end of the major axis) ...
    assert np.linalg.norm(B[i_cam] - tip) < 2e-3
    # ... the largest-mu point does not (it lies on the side of the TE circle)
    assert np.linalg.norm(B[i_mu] - tip) > np.linalg.norm(B[i_cam] - tip)


def test_camber_tip_unstaggered_equals_max_mu():
    B = _staggered_ellipse(0.0)
    assert abs(camber_te_index(B) - int(np.argmax(B[:, 0]))) <= 1
