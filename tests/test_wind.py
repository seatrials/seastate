import math

import numpy as np
import pytest

from seastate.wind import AnalyticalWind, NeuralWind, export_grid, make_wind

KN = 0.5144


def wrap(a):
    return math.remainder(a, 2 * math.pi)


def test_analytical_wind_shapes_and_reset():
    w = AnalyticalWind()
    w.reset(np.random.default_rng(3))
    u, v = w.velocity(np.zeros((4, 5)), np.zeros((4, 5)))
    assert u.shape == (4, 5)
    s = w.speed(np.linspace(-200, 200, 50), np.linspace(-200, 200, 50))
    assert np.all(s > 0)
    w.advance(10.0)
    assert w.t == pytest.approx(10.0)


def test_grid_wind_roundtrip(tmp_path):
    src = AnalyticalWind()
    x = np.linspace(-300, 300, 31)
    y = np.linspace(-200, 500, 36)
    path = tmp_path / "field.npz"
    export_grid(src, str(path), x, y, t=[0.0, 10.0, 20.0], rng=np.random.default_rng(0))
    g = make_wind("cfd", path=str(path), random_start=False)
    g.reset(np.random.default_rng(0))
    # at a grid node the interpolated value equals the stored value
    data = np.load(path)
    u, v = g.velocity(x[5], y[7])
    assert float(u) == pytest.approx(data["u"][0, 7, 5])
    assert float(v) == pytest.approx(data["v"][0, 7, 5])
    assert g.base_speed > 0


def test_neural_wind_callable():
    def fn(x, y, t, ctx):
        return np.full_like(x, ctx["u"]), np.full_like(y, -5.0)

    w = NeuralWind(fn, context_sampler=lambda rng: {"u": 1.0})
    w.reset(np.random.default_rng(0))
    u, v = w.velocity(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    assert np.allclose(u, 1.0) and np.allclose(v, -5.0)


def test_grid_wind_interpolation_time_loop_clamping_and_scale():
    """GridWind bilinearly interpolates space, linearly interpolates and loops time, clamps outside
    the grid, shifts by offset, and scales velocity when set_base_speed() is called."""
    from seastate.wind import GridWind

    x = np.array([0.0, 10.0, 20.0])
    y = np.array([0.0, 10.0, 20.0])
    t = np.array([0.0, 10.0, 20.0])
    X, Y = np.meshgrid(x, y)
    # linear in (x, y) at each time snapshot so bilinear interpolation is exact
    u = np.stack([1.0 + 0.1 * X + 0.2 * Y + 0.5 * ti for ti in t])
    v = np.stack([-4.0 - 0.05 * X + 0.1 * Y for _ in t])

    g = GridWind(data=dict(x=x, y=y, t=t, u=u, v=v), random_start=False, offset=(100.0, -50.0))
    g.reset(np.random.default_rng(0))

    # interior bilinear interpolation (shifted by offset)
    ug, vg = g.velocity(105.0, -47.0)  # local (5, 3) at t = 0
    assert float(ug) == pytest.approx(1.0 + 0.5 + 0.6)
    assert float(vg) == pytest.approx(-4.0 - 0.25 + 0.3)

    # out-of-bounds clamps to the nearest grid edge
    ug_edge, vg_edge = g.velocity(999.0, -999.0)  # clamps to local (20, 0)
    assert float(ug_edge) == pytest.approx(u[0, 0, -1])
    assert float(vg_edge) == pytest.approx(v[0, 0, -1])

    # linear time interpolation and looping past t[-1] = 20.0
    g.advance(5.0)
    ug_t5, _ = g.velocity(105.0, -47.0)
    assert float(ug_t5) == pytest.approx(1.0 + 0.5 + 0.6 + 2.5)
    g.advance(20.0)  # total t = 25.0 -> loops modulo 20.0 back to t = 5.0
    ug_loop, _ = g.velocity(105.0, -47.0)
    assert float(ug_loop) == pytest.approx(float(ug_t5))

    # set_base_speed scales output proportionally
    s0 = g.base_speed
    g.set_base_speed(2.0 * s0)
    ug_scaled, vg_scaled = g.velocity(105.0, -47.0)
    assert float(ug_scaled) == pytest.approx(2.0 * float(ug_t5))
    assert float(vg_scaled) == pytest.approx(2.0 * float(vg))


def test_neural_wind_advances_time_and_updates_base_speed():
    def fn(x, y, t, ctx):
        return np.full_like(x, t), np.full_like(y, -ctx.get("base_speed", 5.0))

    w = make_wind("neural", fn=fn, base_speed=5.0)
    w.reset(np.random.default_rng(0))
    w.advance(3.5)
    w.set_base_speed(8.0)
    u, v = w.velocity(np.array([0.0]), np.array([0.0]))
    assert float(u[0]) == pytest.approx(3.5)
    assert float(v[0]) == pytest.approx(-8.0)
    with pytest.raises(ValueError):
        make_wind("unknown_model")


def test_wind_persistent_and_geographic_shifts():
    """#31: persistent shift drifts monotonically up to cap; geographic shift bends wind across the course."""
    w = AnalyticalWind(speed_range=(6.0, 6.0), direction_jitter_deg=0.0, shift_amplitude_deg=0.0,
                       n_puffs=0, persistent_shift_deg_per_min=10.0, persistent_shift_cap_deg=20.0)
    w.reset(np.random.default_rng(0))
    d0 = w.current_direction()
    w.advance(60.0)
    assert math.degrees(w.current_direction() - d0) == pytest.approx(10.0, abs=1e-6)
    w.advance(240.0)  # hits 20 deg cap
    assert math.degrees(w.current_direction() - d0) == pytest.approx(20.0, abs=1e-6)

    wg = AnalyticalWind(speed_range=(6.0, 6.0), direction_jitter_deg=0.0, shift_amplitude_deg=0.0,
                        n_puffs=0, geo_shift_deg=15.0, geo_shift_span=150.0)
    wg.reset(np.random.default_rng(0))
    u_l, v_l = wg.velocity(-300.0, 200.0)
    u_r, v_r = wg.velocity(300.0, 200.0)
    dir_l = math.atan2(-float(v_l), -float(u_l))
    dir_r = math.atan2(-float(v_r), -float(u_r))
    assert abs(math.degrees(wrap(dir_l - dir_r))) > 20.0


def test_wind_gust_fronts_and_height_gradient():
    """#31: gust fronts march downwind with speed surge + veer; velocity_at_height applies shear and twist."""
    w = AnalyticalWind(speed_range=(6.0, 6.0), direction_jitter_deg=0.0, shift_amplitude_deg=0.0,
                       n_puffs=0, n_fronts=0)
    w.reset(np.random.default_rng(0))
    # Inject a gust front 100 m upwind of center (0, 200) -> at y = 300 (wind from north, downwind = -y)
    w.add_gust_front(along=-100.0, width=30.0, strength=0.5, veer_deg=12.0, speed_factor=1.0)
    u_on, v_on = w.velocity(0.0, 300.0)
    u_far, v_far = w.velocity(0.0, 100.0)
    assert math.hypot(float(u_on), float(v_on)) == pytest.approx(9.0, rel=0.02)
    assert math.hypot(float(u_far), float(v_far)) == pytest.approx(6.0, rel=0.02)
    veer = math.degrees(wrap(math.atan2(float(v_on), float(u_on)) - math.atan2(float(v_far), float(u_far))))
    assert abs(veer) == pytest.approx(12.0, abs=0.5)
    # Advance so the front moves 100 m downwind (speed = 6 m/s -> 16.67 s) to y = 200
    w.advance(100.0 / 6.0)
    assert float(w.speed(0.0, 200.0)) == pytest.approx(9.0, rel=0.02)

    # Height gradient: weaker near water, reference at 10 m, stronger aloft, plus twist
    u2, v2 = w.velocity_at_height(0.0, 0.0, z=2.0, twist_deg_per_10m=10.0)
    u10, v10 = w.velocity_at_height(0.0, 0.0, z=10.0, twist_deg_per_10m=10.0)
    u15, v15 = w.velocity_at_height(0.0, 0.0, z=15.0, twist_deg_per_10m=10.0)
    assert math.hypot(u2, v2) < math.hypot(u10, v10) < math.hypot(u15, v15)
    a2 = math.atan2(v2, u2)
    a10 = math.atan2(v10, u10)
    assert math.degrees(wrap(a10 - a2)) == pytest.approx(8.0, abs=0.5)
