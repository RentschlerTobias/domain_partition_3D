"""turbo_passage: the blade loop on a periodic blade face (along parameter with a seam).

The loop starts at the leading edge, so the seam of the face's along parameter lies inside the loop. Node
parameters interpolated between the two loop points next to the seam must stay next to them on the face
(regression: they were interpolated across the whole period and landed on the other side of the blade)."""
import numpy as np

from hexdp.strategies.turbo.layer import Layer
from hexdp.strategies.turbo.layout2d import make_loop


def ellipse_layer(n=200, seam_at=0.5, period=1.0):
    """An ellipse loop (mu, theta) counter-clockwise; along parameter U = arc fraction, seam at ``seam_at``."""
    phi = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    B = np.c_[1.0 + 0.5 * np.cos(phi + np.pi), 0.1 * np.sin(phi + np.pi)]      # LE (min mu) at index 0
    U = np.mod(phi / (2 * np.pi) + seam_at, 1.0) * period                       # jumps once inside the loop
    U = np.unwrap(np.roll(U, 7), period=period)                                 # as make_layer stores it
    uv = np.c_[U, np.zeros(n), np.zeros((n, 3))]
    return Layer(0.5, np.linspace(0, 1, 5), np.linspace(0, 2, 5), np.roll(B, 7, axis=0), uv,
                 np.c_[[0.0, 2.0], [0.0, 0.0]], np.zeros((2, 2)), -1.0, period)


def test_along_parameter_is_continuous_over_the_whole_loop():
    loop = make_loop(ellipse_layer())
    a = np.linspace(0.0, loop.L, 5001, endpoint=False)
    _, uv = loop.at(a)
    step = np.abs(np.diff(uv[:, 0]))
    assert step.max() < 0.01                       # no jump of one period anywhere, closing segment included


def test_interpolated_node_stays_between_its_neighbours():
    loop = make_loop(ellipse_layer(seam_at=0.13))
    a = 0.5 * (loop.a[:-1] + loop.a[1:])            # midpoints of every loop segment
    _, uv = loop.at(a)
    U = np.r_[loop.uv[:, 0], loop.uv[0, 0] + loop.u_period]
    lo, hi = np.minimum(U[:-1], U[1:]), np.maximum(U[:-1], U[1:])
    assert np.all((uv[:, 0] >= lo - 1e-12) & (uv[:, 0] <= hi + 1e-12))
