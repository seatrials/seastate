"""Water current and tide models (#23), verified with the powered diagnostic boat and sailing classes."""
import math

import numpy as np
import pytest

from seastate.current import (
    CallableCurrent,
    TidalCurrent,
    UniformCurrent,
    make_current,
)


def test_tidal_current_reverses_and_applies_cross_stream_shear():
    """TidalCurrent reverses smoothly over half a period and varies across the stream with shear."""
    tc = TidalCurrent(max_speed=1.0, direction=0.0, period=100.0, phase=math.pi / 2, shear=0.005)
    tc.reset(np.random.default_rng(0))

    # At t=0 (phase=pi/2): max flood east, stronger at y=+100 m than y=-100 m
    u_mid, v_mid = tc.velocity(0.0, 0.0)
    u_port, _ = tc.velocity(0.0, 100.0)
    u_stbd, _ = tc.velocity(0.0, -100.0)
    assert float(u_mid) == pytest.approx(1.0) and float(v_mid) == pytest.approx(0.0)
    assert float(u_port) == pytest.approx(1.5)
    assert float(u_stbd) == pytest.approx(0.5)

    # Quarter period -> slack water; half period -> max ebb west
    tc.advance(25.0)
    assert float(tc.velocity(0.0, 0.0)[0]) == pytest.approx(0.0, abs=1e-9)
    tc.advance(25.0)
    assert float(tc.velocity(0.0, 0.0)[0]) == pytest.approx(-1.0, abs=1e-9)


def test_callable_current_and_factory_validation():
    def eddy(x, y, t, ctx):
        return -0.01 * y + ctx["bias"], 0.01 * x

    c = make_current(eddy, context_sampler=lambda rng: {"bias": 0.2})
    assert isinstance(c, CallableCurrent)
    c.reset(np.random.default_rng(0))
    u, v = c.velocity(np.array([10.0, -10.0]), np.array([20.0, 0.0]))
    assert np.allclose(u, [0.0, 0.2]) and np.allclose(v, [0.1, -0.1])

    u2 = make_current("uniform", speed=0.5, direction=math.pi / 2)
    assert isinstance(u2, UniformCurrent)
    with pytest.raises(ValueError):
        make_current("gulf_stream")
