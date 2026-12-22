"""The parts of a day must act on one another, the same way for the same seed."""

import copy
import math

import numpy as np
import pytest

from seastate import PRESETS, Day, make_current, make_waves, make_wind
from seastate.waves import SpectralSea
from seastate.weather import sample_conditions
from seastate.wind import AnalyticalWind


def day(weather=None, seed=0, wind=8.0, **kw):
    d = Day(AnalyticalWind(speed_range=(wind, wind)), weather=weather, **kw)
    d.reset(np.random.default_rng(seed))
    return d


def height(d):
    a = d.waves.components.amplitude
    return 4 * np.sqrt(np.sum(a * a) / 2)


def run(d, seconds):
    trace = []
    for k in range(seconds):
        d.advance(1.0)
        d.step(1.0)
        c = d.conditions
        trace.append([*d.wind_at(10.0, 200.0), *d.current.velocity(0.0, 0.0), c.sun_elevation, c.cloud_cover, c.visibility,
                      c.rain, d.waves.sample(5.0, 5.0).eta])
    return np.array(trace, float)


@pytest.mark.parametrize("weather", [None, "random", *PRESETS])
def test_same_seed_same_day(weather):
    a, b, c = (run(day(weather, seed, current="tidal"), 60) for seed in (1, 1, 2))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


@pytest.mark.parametrize("weather", ["random", "overcast", "night", None])
def test_a_reset_starts_afresh(weather):
    """sailrl#91: a named day used to start where the last one had drifted to."""
    d = day(weather, 3)
    first = run(d, 60)
    run(d, 600)
    d.reset(np.random.default_rng(3))
    assert np.array_equal(first, run(d, 60))


def test_a_squall_couples_only_its_own_day():
    d = day("clear", coupled=False)
    d.trigger_squall()
    assert d.coupled
    d.reset(np.random.default_rng(0))
    assert not d.coupled and d.process is None


def test_a_sky_that_was_set_is_kept_at_resets():
    d = day("clear")
    d.set_weather("fog")
    run(d, 10)
    d.reset(np.random.default_rng(1))
    assert d.conditions == PRESETS["fog"]


def test_the_weather_does_not_disturb_the_episode():
    """Whatever the weather, the wind, the current and what the environment draws next are the same."""
    left = []
    for weather in (None, "random", "night"):
        rng = np.random.default_rng(4)
        d = Day(weather=weather, current="tidal", coupled=False)
        d.reset(rng)
        left.append((d.wind.base_speed, d.current.velocity(0.0, 0.0), rng.random()))
    assert left[0] == left[1] == left[2]


def test_a_random_day_suits_its_wind():
    rng = np.random.default_rng(5)
    wind = AnalyticalWind(speed_range=(11.0, 11.0))
    d = Day(wind, weather="random")
    d.reset(rng)
    again = np.random.default_rng(5)
    AnalyticalWind(speed_range=(11.0, 11.0)).reset(again)
    wrng = np.random.default_rng([int(copy.deepcopy(again).integers(2**62)), 0xC10D])
    assert d.conditions == sample_conditions(wrng, wind_speed=11.0)


def test_rain_flattens_the_short_waves():
    dry, wet = day("overcast"), day(PRESETS["overcast"].replace(rain=1.0))
    assert height(wet) < height(dry)
    assert height(day(PRESETS["overcast"].replace(rain=1.0), coupled=False)) == pytest.approx(height(dry))


def test_a_squall_brings_wind_rain_a_shift_and_a_front():
    d = day("clear", wind=6.0)
    before, fronts = np.hypot(*d.wind_at(10.0, 200.0)), len(d.wind.fronts)
    d.trigger_squall(duration=60.0, peak=0.9, shift_deg=20.0)
    assert len(d.wind.fronts) == fronts + 1
    calm = d.wind.velocity(10.0, 200.0)
    for _ in range(30):                                     # the sky only: hold the air still
        d.step(1.0)
    u, v = d.wind_at(10.0, 200.0)
    assert np.hypot(u, v) > 1.25 * before
    turned = math.atan2(v, u) - math.atan2(calm[1], calm[0])
    assert math.degrees(math.remainder(turned, 2 * math.pi)) == pytest.approx(18.0, abs=1.0)
    assert d.conditions.rain > 0.5
    for _ in range(40):
        d.step(1.0)
    assert d.process.wind_gust_factor == 1.0


def test_uncoupled_weather_is_only_seen():
    d = day("squall", coupled=False)
    assert d.process is None
    run(d, 20)
    assert d.conditions == PRESETS["squall"]
    assert d.wind_at(3.0, 4.0) == d.wind.velocity(3.0, 4.0)


def test_showers_come_with_a_front_when_coupled():
    for coupled in (True, False):
        d = Day(AnalyticalWind(speed_range=(12.0, 12.0)), weather=PRESETS["squall"].replace(rain=0.0), coupled=True)
        d.reset(np.random.default_rng(0))
        d.coupled, started = coupled, 0
        for _ in range(3600):
            d.step(1.0)
            started += d.process.squall_just_started
        assert started > 0
        assert len(d.wind.fronts) == (started if coupled else 0)


def test_night_stays_night_and_day_does_not_become_night():
    for seed in range(4):
        d = day("night", seed)
        run(d, 120)
        assert d.conditions.palette()["night"] == 1.0
        d = day("dusk", seed)
        assert run(d, 1800)[:, 4].min() >= -6.0


def test_changing_the_wind_and_the_sky_midway():
    d = day("clear", wind=5.0)
    small = height(d)
    d.set_wind_speed(12.0)
    assert height(d) > 2 * small and d.wind.base_speed == 12.0
    d.set_weather("fog")
    assert d.conditions == PRESETS["fog"] and d.process is None
    d.set_weather("random", t=10.0)
    first = d.conditions
    d.set_weather("random", t=20.0)
    assert d.process is not None and d.conditions != first


def test_the_sea_goes_back_to_its_settings():
    """A stormy day enlarges the sea for that day only."""
    d = Day(waves=SpectralSea(fetch=5000.0), weather="random")
    for seed in range(5):
        d.reset(np.random.default_rng(seed))
    d.weather = "clear"
    d.reset(np.random.default_rng(0))
    assert d.waves.fetch == 5000.0 and d.waves.swell_hs == 0.0


def test_parts_can_be_named_or_given():
    d = Day("analytical", "flat", "uniform")
    d.reset(np.random.default_rng(0))
    assert float(d.waves.sample(0.0, 0.0).eta) == 0.0
    wind, waves, current = make_wind("analytical"), make_waves("flat"), make_current(None)
    d = Day(wind, waves, current)
    assert (d.wind, d.waves, d.current) == (wind, waves, current)
    with pytest.raises(ValueError):
        Day(weather="hail")


def test_wind_at_takes_arrays():
    d = day("clear")
    d.trigger_squall(peak=1.0)
    d.step(20.0)
    x, y = np.random.default_rng(0).uniform(-200, 200, (2, 50))
    u, v = d.wind_at(x, y)
    assert u.shape == v.shape == (50,)
    assert d.wind_at(float(x[7]), float(y[7])) == pytest.approx((u[7], v[7]))


# from version 0.1.1 (the visibility from 0.2.0, which sees further on dry stormy days): wind speed and direction, wave height and period, swell, current direction, storminess,
# cloud cover, visibility and sun; then the wind and the sea two minutes later, and the episode's next draw
GOLDEN = {
    0: ([6.184808, 1.490437, 0.718397, 3.513749, 0.476646, -1.177496, 0.653743, 0.700708, 10011.992993, 28.25031],
        [-0.717348, -6.143036, 0.025672, 0.88849]),
    7: ([6.125477, 1.70945, 0.453386, 3.146983, 0.0, -2.934097, 0.59056, 0.8303, 6630.410408, 62.160379],
        [0.068234, -6.255447, 0.044066, 0.707721]),
}


@pytest.mark.parametrize("seed", GOLDEN)
def test_a_seed_still_gives_the_day_it_always_gave(seed):
    """Seeded races and benchmark numbers depend on this. If it fails, the order or number of random draws changed:
    see AGENTS.md before you update the numbers."""
    rng = np.random.default_rng(seed)
    d = Day(weather="random", current="tidal")
    d.reset(rng)
    c = d.conditions
    start = [d.wind.base_speed, d.wind.base_direction, d.waves.significant_height, d.waves.peak_period, d.waves.swell_hs,
             d.current.cur_direction, c.storminess, c.cloud_cover, c.visibility, c.sun_elevation]
    for _ in range(120):
        d.advance(1.0)
        d.step(1.0)
    later = [*d.wind.velocity(10.0, 200.0), d.waves.elevation(5.0, 5.0), rng.random()]
    assert start == pytest.approx(GOLDEN[seed][0], rel=1e-5)
    assert np.array(later, float) == pytest.approx(np.array(GOLDEN[seed][1]), abs=2e-5)
