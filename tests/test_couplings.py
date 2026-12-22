"""Wind, waves, cloud, rain and visibility must go together as they do at sea.

Each test states a relationship and where it comes from, so that a failure says what became unrealistic.
"""

import math

import numpy as np
import pytest

from seastate import PRESETS, Day, SpectralSea, WeatherProcess
from seastate import weather as W
from seastate.waves import G, MAX_STEEPNESS, whitecap_coverage, wind_sea
from seastate.wind import AnalyticalWind


def steady(speed, **kw):
    """A wind of exactly this speed from the north, without shifts, puffs or fronts."""
    return AnalyticalWind(speed_range=(speed, speed), direction_jitter_deg=0.0, shift_amplitude_deg=0.0, n_puffs=0, **kw)


def steepness(hs, tp):
    return hs / (G * tp**2 / (2 * math.pi))


@pytest.fixture(scope="module")
def drifting():
    """(rain, cover, darkness, visibility, the day's own visibility) through an hour of each of 40 days."""
    rows = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        base = W.sample_conditions(rng, wind_speed=float(rng.uniform(5.0, 12.0)))
        p = WeatherProcess(base, rng)
        for _ in range(720):
            c = p.step(5.0, (5.0, 0.0))
            rows.append((c.rain, c.cloud_cover, c.cloud_darkness, c.visibility, base.visibility))
    return np.array(rows).T


# ----------------------------------------------------------------------------- wind and waves
@pytest.mark.parametrize("fetch", [5e3, 20e3, 100e3, 150e3])
def test_the_sea_grows_with_the_wind_and_never_too_steep(fetch):
    hs, tp = np.array([wind_sea(u, fetch) for u in range(2, 21)]).T
    assert np.all(np.diff(hs) > 0) and np.all(np.diff(tp) > 0)
    s = steepness(hs, tp)
    assert np.all((s > 0.015) & (s < MAX_STEEPNESS))


def test_the_sea_grows_with_fetch_up_to_a_fully_developed_one():
    hs = [wind_sea(8.0, f)[0] for f in (2e3, 10e3, 50e3, 200e3, 1e6, 1e7)]
    assert hs == sorted(hs) and hs[-1] == hs[-2]
    assert hs[-1] == pytest.approx(0.21 * 8.0**2 / G)               # Pierson-Moskowitz


@pytest.mark.parametrize("before, after", [(3, 8), (3, 12), (5, 12), (8, 15), (12, 20)])
def test_a_rising_wind_does_not_build_impossible_waves(before, after):
    wind, sea = steady(before), SpectralSea()
    sea.reset(np.random.default_rng(0), wind)
    old = sea.significant_height
    wind.set_base_speed(after)
    sea.rescale_to_wind(wind)
    assert sea.significant_height > old
    assert steepness(sea.significant_height, sea.peak_period) <= MAX_STEEPNESS * 1.0001
    a = sea.components.amplitude                                    # the waves themselves match the stated height
    assert 4 * math.sqrt(np.sum(a * a) / 2) == pytest.approx(sea.significant_height, rel=0.2)


def test_swell_is_longer_than_the_wind_sea():
    """Swell has outrun the wind that made it: only the longest waves do."""
    swells = 0
    for seed in range(150):
        d = Day(weather="random")
        d.reset(np.random.default_rng(seed))
        if d.waves.swell_hs > 0:
            swells += 1
            assert d.waves.swell_tp > d.waves.peak_period
    assert swells > 20


def test_whitecaps_follow_monahan():
    """W = 2.95e-6 U^3.52 (Monahan & O'Muircheartaigh 1980)."""
    assert whitecap_coverage(10.0) == pytest.approx(0.0098, rel=0.01)
    assert whitecap_coverage(15.0) == pytest.approx(0.041, rel=0.02)
    assert whitecap_coverage(0.0) == 0.0 and whitecap_coverage(6.0) < 0.002 and whitecap_coverage(60.0) == 0.25


# ----------------------------------------------------------------------------- wind and cloud
@pytest.mark.parametrize("wind", [(10.0, 0.0), (0.0, -10.0)])
def test_clouds_move_with_the_wind(wind):
    p = WeatherProcess(PRESETS["clear"].replace(cloud_cover=0.5), np.random.default_rng(0))
    along = np.arange(-15000.0, 15000.0, 50.0)
    axis, sign = (0, 1) if wind[0] else (1, -1)
    x, y = (along, np.zeros_like(along)) if axis == 0 else (np.zeros_like(along), along)

    def shadows(c):
        return W.cloud_shadow(x, y, PRESETS["clear"].replace(cloud_cover=0.5, cloud_offset=c.cloud_offset).palette())

    before = shadows(p.c)
    for _ in range(60):
        c = p.step(1.0, wind)
    after = shadows(c)
    moved = min(range(-60, 61), key=lambda k: np.mean((np.roll(before, k) - after)[80:-80] ** 2)) * 50.0
    assert sign * moved == pytest.approx(900.0, abs=50.0)           # 1.5 times the surface wind, for a minute


# ----------------------------------------------------------------------------- cloud, rain and visibility
def test_rain_falls_from_dark_cloud(drifting):
    rain, cover, dark, _, _ = drifting
    wet = rain > 0.1
    assert wet.sum() > 1000
    assert cover[wet].min() >= 0.85 and dark[wet].min() >= 0.4
    heavy = rain > 0.6
    assert heavy.any() and dark[heavy].min() >= 0.65


def test_rain_shortens_the_view(drifting):
    rain, _, _, vis, own = drifting
    # never much further than rain that heavy allows (some slack: the draw's own limit is a little looser)
    wet = rain > 0.1
    assert np.all(vis[wet] < 1.6 * 1750.0 * rain[wet] ** -0.63)
    # a shower on a clear day: the harder it rains, the less you see
    p = WeatherProcess(PRESETS["clear"].replace(cloud_cover=0.3), np.random.default_rng(0))
    p.trigger_squall(duration=200.0, peak=1.0)
    trace = [p.step(1.0) for _ in range(200)]
    r, v = np.array([(c.rain, c.visibility) for c in trace]).T
    assert np.corrcoef(r, np.log(v))[0, 1] < -0.9
    assert v.min() < 1750.0 < 3500.0 < v[0]


def test_a_dry_sky_is_left_alone(drifting):
    """Clear and settled days still happen: the cloud that rain needs must not leak into dry ones."""
    rain, cover, _, _, _ = drifting
    dry = rain == 0.0
    assert dry.mean() > 0.5 and np.mean(cover[dry] < 0.3) > 0.1


def test_rain_flattens_short_waves_and_leaves_the_swell():
    sea = SpectralSea(hs=0.8, tp=4.0, swell_hs=0.5, swell_tp=10.0)
    sea.reset(np.random.default_rng(0))
    dry, hs = sea.components.amplitude.copy(), []
    for rain in (0.0, 0.3, 0.6, 1.0):
        sea.set_rain(rain)
        hs.append(4 * math.sqrt(np.sum(sea.components.amplitude**2) / 2))
    assert np.all(np.diff(hs) < 0) and hs[-1] > 0.85 * hs[0]        # smoother, but the sea does not go away
    assert np.array_equal(sea.components.amplitude[-3:], dry[-3:])  # the swell
    kept = sea.components.amplitude[:-3] / dry[:-3]
    order = np.argsort(sea.components.omega[:-3])
    assert np.all(np.diff(kept[order]) <= 1e-12)                    # the shorter the wave, the more it loses


def test_fog_is_for_light_winds():
    rng = np.random.default_rng(0)

    def foggy(speed):
        days = [W.sample_conditions(rng, wind_speed=speed) for _ in range(2000)]
        return np.mean([d.visibility < 900.0 and d.rain == 0.0 for d in days])

    assert foggy(3.0) > 0.02 and foggy(11.0) < 0.01


# ----------------------------------------------------------------------------- squalls
@pytest.mark.parametrize("speed", [3.0, 6.0, 10.0])
@pytest.mark.parametrize("duration", [60.0, 120.0, 300.0])
def test_a_squall_comes_wind_first_then_rain(speed, duration):
    d = Day(steady(speed), "flat", weather="clear")
    d.reset(np.random.default_rng(0))
    d.trigger_squall(duration=duration, peak=0.85)
    wind, front, rain, cover = [], [], [], []
    for _ in range(int(duration) + 60):
        d.advance(1.0)
        d.step(1.0)
        wind.append(float(np.hypot(*d.wind_at(0.0, 200.0))))
        front.append(float(d.wind.speed(0.0, 200.0)))
        rain.append(d.conditions.rain)
        cover.append(d.conditions.cloud_cover)
    assert np.argmax(front) < np.argmax(rain) and np.argmax(wind) < np.argmax(rain)
    assert np.argmax(front) <= 0.35 * duration
    assert 1.4 < max(wind) / speed < 2.2                            # gusts of 1.5 to 2 times the wind before
    assert max(rain) == pytest.approx(0.85, abs=0.02) and max(cover) >= 0.85
    assert rain[-1] == 0.0 and wind[-1] == pytest.approx(speed, rel=0.02)     # and then it is over


def test_the_gust_front_turns_the_wind_the_same_way_as_the_squall():
    d = Day(steady(6.0), "flat", weather="clear")
    d.reset(np.random.default_rng(0))
    u0, v0 = d.wind_at(0.0, 200.0)
    d.trigger_squall(duration=120.0, peak=1.0, shift_deg=20.0)
    turned = []
    for _ in range(120):
        d.advance(1.0)
        d.step(1.0)
        u, v = d.wind_at(0.0, 200.0)
        turned.append(math.degrees(math.remainder(math.atan2(v, u) - math.atan2(v0, u0), 2 * math.pi)))
    assert min(turned) > -0.1 and 20.0 < max(turned) <= 40.0


def test_stormy_days_have_it_all():
    """Wind, sea, cloud, darkness, rain and poor visibility rise together from day to day, loosely."""
    rows = []
    for seed in range(400):
        d = Day(weather="random")
        d.reset(np.random.default_rng(seed))
        c = d.conditions
        rows.append((c.storminess, d.wind.base_speed, d.waves.significant_height, c.cloud_cover, c.cloud_darkness,
                     c.rain, -math.log(c.visibility)))
    corr = np.corrcoef(np.array(rows).T)
    assert np.all(corr[0, 1:] > 0.25), corr[0].round(2)
    assert corr[1, 2] > 0.6                                         # above all, the sea follows the wind
    assert np.all(corr[0, 1:] < 0.97)                               # but a day is not a single number
