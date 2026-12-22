"""Boats' wakes on the water and wind shadows in the air. seastate has no boats, so these are stand-ins with
only what the two need: a position, a speed, a size and, for the shadow, a sail."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from seastate.waves import KELVIN_TAN, BoatWakeField, FlatSea, SpectralSea, WakeSea, wake_source_from_boat
from seastate.wind import apply_wind_shadow, boat_sail_height


def boat(x=0.0, y=0.0, psi=0.0, speed=4.0, length=8.0, mass=1500.0, capsized=False, sail=10.0):
    geometry = SimpleNamespace(deck_x=(4.0, -4.0), deck_y=(0.0, 1.2), sails=(SimpleNamespace(head=(0.0, sail)),) if sail else ())
    return SimpleNamespace(state=SimpleNamespace(x=x, y=y, psi=psi), speed=lambda: speed, length=length, mass=mass,
                           capsized=capsized, geometry=geometry)


def wake(*boats, scale=1.0):
    w = BoatWakeField(scale)
    w.update(boats)
    return w


# ----------------------------------------------------------------------------- wakes
def test_only_moving_upright_boats_make_wakes():
    assert wake_source_from_boat(boat(speed=0.1), 0) is None
    assert wake_source_from_boat(boat(capsized=True), 0) is None
    assert wake(boat(), scale=0.0).sources == []
    small, big = wake_source_from_boat(boat(mass=200.0), 0), wake_source_from_boat(boat(mass=5000.0), 1)
    assert 0 < small.amp < big.amp <= 0.45
    assert wake(boat(), scale=0.5).sources[0].amp == pytest.approx(0.5 * wake(boat()).sources[0].amp)


@pytest.mark.parametrize("psi", [0.0, 2.1])
def test_a_wake_is_astern_inside_the_kelvin_wedge(psi):
    w = wake(boat(psi=psi))
    c, s = math.cos(psi), math.sin(psi)

    def height(aft, port):          # metres astern of the transom and to port
        return np.abs(w.elevation((-4.0 - aft) * c - port * s, (-4.0 - aft) * s + port * c))

    aft = np.linspace(20.0, 40.0, 200)
    assert height(-np.linspace(0.1, 50.0, 50), 0.0).max() == 0.0
    arm = height(aft, aft * KELVIN_TAN).max()
    assert arm > 0.02 and height(aft, aft * KELVIN_TAN * 4).max() < 0.01 * arm
    assert np.allclose(height(aft, aft * KELVIN_TAN), height(aft, -aft * KELVIN_TAN))       # the same to port and starboard
    assert height(aft + 150.0, (aft + 150.0) * KELVIN_TAN).max() < 0.3 * arm                # and it dies away


def test_wake_slopes_are_the_gradient_of_its_height():
    w, h = wake(boat(psi=0.7), boat(x=15.0, y=-10.0, psi=2.0)), 1e-5
    x, y = np.random.default_rng(0).uniform(-40, 40, (2, 300))
    s = w.sample(x, y)
    assert np.abs(s.eta).max() > 0.02
    assert np.allclose(s.slope_x, (w.elevation(x + h, y) - w.elevation(x - h, y)) / (2 * h), atol=1e-5)
    assert np.allclose(s.slope_y, (w.elevation(x, y + h) - w.elevation(x, y - h)) / (2 * h), atol=1e-5)


def test_the_fast_path_agrees_with_the_arrays():
    w = wake(boat(psi=0.7), boat(x=15.0, y=-10.0, psi=2.0))
    x, y = np.random.default_rng(1).uniform(-40, 40, (2, 300))
    s = w.sample(x, y)
    # it leaves out the tails beyond 4.5 widths, which are below a thousandth of the wake
    for fast, full in zip(w.sample_boats(x, y), (s.eta, s.slope_x, s.slope_y, s.u, s.v, s.w)):
        assert np.allclose(fast, full, atol=1e-3)
    own = w.sample_boats(x, y, exclude_ids=[0] * len(x))
    assert np.allclose(own[0], w.sample(x, y, exclude_boat=0).eta, atol=1e-3)


def test_a_boat_is_not_pushed_by_its_own_wake():
    w = wake(boat())
    assert w.elevation(-20.0, 5.0) != 0.0 and w.elevation(-20.0, 5.0, exclude_boat=0) == 0.0


def test_wakes_add_to_the_sea():
    base, w = SpectralSea(hs=0.4, tp=3.0), wake(boat())
    sea = WakeSea(base, w)
    x, y = np.full(5, -25.0), np.linspace(-10, 10, 5)
    assert np.allclose(sea.elevation(x, y), base.elevation(x, y) + w.elevation(x, y))
    assert np.allclose(sea.sample(x, y).slope_x, base.sample(x, y).slope_x + w.sample(x, y).slope_x)
    sea.advance(2.0)
    assert sea.t == base.t == 2.0 and sea.significant_height == 0.4 and sea.components is base.components
    sea.set_rain(1.0)
    assert base.components.amplitude.sum() < base._base_amp.sum()
    sea.reset(np.random.default_rng(0))
    assert w.sources == [] and sea.t == 0.0
    assert WakeSea(FlatSea(), w).elevation(0.0, 0.0) == 0.0


# ----------------------------------------------------------------------------- wind shadow
def shadow(*boats, wind=(0.0, -6.0), **kw):
    return apply_wind_shadow(boats, [wind] * len(boats), **kw)


def test_the_shadow_is_to_leeward_and_fades():
    """Wind from the north: the boat to the south is in the shadow."""
    factors = [shadow(boat(), boat(y=-d))[1][1] for d in (5.0, 15.0, 30.0, 60.0, 80.0)]
    assert factors[0] < 0.75 and factors == sorted(factors) and factors[-1] == 1.0
    winds, f = shadow(boat(), boat(y=-10.0))
    assert f[0] == 1.0 and winds[0] == (0.0, -6.0)
    assert math.hypot(*winds[1]) == pytest.approx(6.0 * f[1])
    assert shadow(boat(), boat(x=40.0, y=-10.0))[1][1] == pytest.approx(1.0, abs=1e-3)      # well to the side


def test_what_casts_no_shadow():
    for other in (boat(capsized=True), boat(sail=None)):
        assert boat_sail_height(other) == 0.0
        assert shadow(other, boat(y=-10.0))[1][1] == 1.0
    assert shadow(boat(), boat(y=-10.0), strength=0.0)[1][1] == 1.0
    assert shadow(boat(), boat(y=-10.0), wind=(0.0, -0.1))[1][1] == 1.0
    assert shadow(boat())[1].tolist() == [1.0]


def test_a_fleet_cannot_take_all_the_wind():
    fleet = [boat(x=x, y=3.0 * k) for k in range(1, 6) for x in (-3.0, 0.0, 3.0)]
    assert shadow(*fleet, boat())[1][-1] == pytest.approx(0.45)
