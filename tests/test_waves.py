import math

import numpy as np
import pytest

from seastate.waves import FlatSea, SpectralSea, make_waves, wind_sea
from seastate.wind import AnalyticalWind


def test_significant_height_matches_request():
    sea = SpectralSea(hs=0.8, tp=4.0, direction=0.0)
    sea.reset(np.random.default_rng(1))
    rng = np.random.default_rng(2)
    x = rng.uniform(-500, 500, 4000)
    y = rng.uniform(-500, 500, 4000)
    etas = []
    for _ in range(10):
        etas.append(sea.elevation(x, y))
        sea.advance(3.7)
    hs = 4 * np.std(np.concatenate(etas))
    assert hs == pytest.approx(0.8, rel=0.15)


def test_slope_is_gradient_of_elevation():
    sea = SpectralSea(hs=0.6, tp=3.5)
    sea.reset(np.random.default_rng(0))
    x, y, h = np.array([12.3, -40.0]), np.array([7.1, 88.0]), 1e-4
    s = sea.sample(x, y)
    dx = (sea.elevation(x + h, y) - sea.elevation(x - h, y)) / (2 * h)
    dy = (sea.elevation(x, y + h) - sea.elevation(x, y - h)) / (2 * h)
    assert np.allclose(s.slope_x, dx, atol=1e-6) and np.allclose(s.slope_y, dy, atol=1e-6)


def test_water_moves_with_the_wave_under_crests():
    # waves travelling east: under crests the surface water moves east, under troughs west
    sea = SpectralSea(hs=1.0, tp=5.0, direction=0.0, spread_s=40.0)
    sea.reset(np.random.default_rng(0))
    x = np.linspace(0, 2000, 20001)
    s = sea.sample(x, np.zeros_like(x))
    crest, trough = s.eta > 0.3, s.eta < -0.3
    assert s.u[crest].mean() > 0.3 and s.u[trough].mean() < -0.3
    assert abs(s.v[crest].mean()) < 0.2 * s.u[crest].mean()


def test_waves_run_downwind_and_scale_with_wind():
    w_light = AnalyticalWind(speed_range=(4.0, 4.0), direction_jitter_deg=0.0)
    w_light.reset(np.random.default_rng(0))
    sea_light = SpectralSea()
    sea_light.reset(np.random.default_rng(0), w_light)

    wind = AnalyticalWind(speed_range=(8.0, 8.0), direction_jitter_deg=0.0)
    wind.reset(np.random.default_rng(0))  # from the north
    sea = SpectralSea()
    sea.reset(np.random.default_rng(0), wind)
    assert sea.significant_height > sea_light.significant_height * 1.4
    assert sea.peak_period > sea_light.peak_period * 1.15
    hs, tp = wind_sea(8.0)
    assert sea.significant_height == pytest.approx(hs)
    assert sea.peak_period == pytest.approx(tp)
    c = sea.components
    big = c.amplitude > np.median(c.amplitude)
    assert np.mean(c.ky[big]) < 0  # travelling south, away from a northerly
    # peak waves travel at roughly dinghy downwind speed in this breeze (surfable)
    assert 4.0 < 9.81 * tp / (2 * math.pi) < 7.0

    # rescale_to_wind preserves swell, respects fixed hs_in, and unknown backend raises ValueError
    sea_sw = SpectralSea(swell_hs=0.6, swell_tp=8.0)
    sea_sw.reset(np.random.default_rng(0), w_light)
    hs0 = sea_sw.significant_height
    sea_sw.rescale_to_wind(wind)
    assert sea_sw.significant_height > hs0
    sea_fixed = SpectralSea(hs=0.7, tp=3.5)
    sea_fixed.reset(np.random.default_rng(0), w_light)
    sea_fixed.rescale_to_wind(wind)
    assert sea_fixed.significant_height == pytest.approx(0.7)
    with pytest.raises(ValueError, match="unknown wave model"):
        make_waves("unknown")


def test_seeded_sea_is_deterministic_and_flat_is_flat():
    a, b = SpectralSea(hs=0.5, tp=3.0), SpectralSea(hs=0.5, tp=3.0)
    a.reset(np.random.default_rng(7))
    b.reset(np.random.default_rng(7))
    assert np.array_equal(a.elevation(np.arange(5.0), np.zeros(5)), b.elevation(np.arange(5.0), np.zeros(5)))
    f = make_waves("flat").sample(np.zeros((3, 4)), np.zeros((3, 4)))
    assert f.eta.shape == (3, 4) and not f.eta.any() and isinstance(make_waves(None), FlatSea)


def test_swell_adds_long_waves():
    sea = SpectralSea(hs=0.4, tp=3.0, swell_hs=1.0, swell_tp=10.0, swell_direction=1.0)
    sea.reset(np.random.default_rng(0))
    assert sea.significant_height == pytest.approx(math.hypot(0.4, 1.0))
    assert sea.components.omega.min() < 2 * math.pi / 9.0


def test_rain_damps_short_waves_and_whitecaps_rise_with_wind():
    """#32: rain damps high-frequency chop while leaving peak waves/swell intact; whitecaps appear above ~15 kn."""
    from seastate.waves import SpectralSea, whitecap_coverage, whitecap_intensity

    sea = SpectralSea(hs=0.8, tp=4.0, swell_hs=0.4, swell_tp=10.0)
    sea.reset(np.random.default_rng(1))
    amp0 = sea.components.amplitude.copy()
    wp = 2 * math.pi / sea.peak_period
    high = sea.components.omega > 2.0 * wp
    low = sea.components.omega <= wp

    sea.set_rain(1.0)
    assert sea.components.amplitude[high].mean() < 0.7 * amp0[high].mean()
    assert np.allclose(sea.components.amplitude[low], amp0[low])
    sea.set_rain(0.0)
    assert np.allclose(sea.components.amplitude, amp0)

    # Whitecaps near 0 below 12 kn (6 m/s), positive above 15 kn (7.7 m/s)
    assert whitecap_intensity(5.0) == 0.0
    assert whitecap_intensity(10.0) > whitecap_intensity(8.0) > 0.0
    assert whitecap_coverage(12.0) > whitecap_coverage(8.0) > whitecap_coverage(4.0)
    xs, ys = np.meshgrid(np.linspace(-50, 50, 41), np.linspace(-50, 50, 41))
    assert float(sea.breaking_mask(xs, ys, wind_speed=4.0).max()) == 0.0
    assert float(sea.breaking_mask(xs, ys, wind_speed=12.0).max()) > 0.0


def test_deep_water_waves():
    """omega^2 = g k, and the surface rises and falls as fast as its vertical velocity says."""
    sea = SpectralSea(hs=0.6, tp=3.5, swell_hs=0.5)
    sea.reset(np.random.default_rng(0))
    c = sea.components
    assert np.allclose(c.omega**2, 9.81 * c.k) and np.allclose(c.phase_speed, 9.81 / c.omega)
    x, y, h = np.array([3.0, -20.0]), np.array([5.0, 60.0]), 1e-4
    w, before = sea.sample(x, y).w, sea.elevation(x, y)
    sea.advance(h)
    assert np.allclose((sea.elevation(x, y) - before) / h, w, atol=1e-3)


def test_swell_without_a_wind_sea():
    sea = SpectralSea(hs=0.0, tp=3.0, swell_hs=1.0)
    assert sea.significant_height == pytest.approx(1.0)
    assert 4 * math.sqrt(np.sum(sea.components.amplitude**2) / 2) == pytest.approx(1.0)
