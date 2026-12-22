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


def test_no_current_and_uniform_current():
    still = make_current(None)
    u, v = still.velocity(np.zeros((2, 3)), 0.0)
    assert u.shape == v.shape == (2, 3) and not u.any() and not v.any()

    c = make_current("uniform", speed=0.5, direction=math.pi / 2)       # it goes north
    c.reset(np.random.default_rng(0))
    u, v = c.velocity(np.zeros(4), np.arange(4.0))
    assert np.allclose(u, 0.0) and np.allclose(v, 0.5) and np.allclose(c.speed(0.0, 0.0), 0.5)

    drawn = make_current("uniform", speed_range=(0.2, 0.4))
    speeds = []
    for seed in range(20):
        drawn.reset(np.random.default_rng(seed))
        speeds.append(float(drawn.speed(0.0, 0.0)))
    assert 0.2 <= min(speeds) < max(speeds) <= 0.4


def test_a_tide_carries_nothing_away_over_a_whole_period():
    tide = TidalCurrent(max_speed=1.2, direction=0.8, phase=0.3)
    tide.reset(np.random.default_rng(0))
    n = 500
    drift = np.zeros(2)
    for _ in range(n):
        drift += tide.velocity(0.0, 0.0)
        tide.advance(tide.period / n)
    assert np.allclose(drift / n, 0.0, atol=1e-9)
    assert tide.period == pytest.approx(12.42 * 3600)                   # the principal lunar tide
    # shear never turns the stream round, however far across it you go
    sheared = TidalCurrent(max_speed=1.0, direction=0.0, phase=math.pi / 2, shear=0.01)
    assert np.all(sheared.velocity(np.zeros(50), np.linspace(-1000, 1000, 50))[0] >= 0.0)
