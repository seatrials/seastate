"""Weather and light: what the day looks like, in the agent's view and the cinema."""

import numpy as np
import pytest

from seastate import weather as W

H, Wd = 90, 120


def test_clear_day_is_the_original_palette():
    p = W.PRESETS["clear"].palette()
    assert np.allclose(p["zenith"], W.CLEAR_ZENITH) and np.allclose(p["haze"], W.CLEAR_HAZE)
    assert np.allclose(p["water_calm"], W.CLEAR_WATER_CALM) and np.allclose(p["water_rough"], W.CLEAR_WATER_ROUGH)
    assert np.allclose(p["light"], 1.0) and p["directional"] == pytest.approx(1.0) and p["glow"] == pytest.approx(1.0)
    assert p["fog_dist"] == pytest.approx(1400.0, abs=1.0) and p["rain"] == 0.0
    assert np.allclose(p["sun"], [np.cos(np.radians(42)) * np.cos(np.radians(215)),
                                  np.cos(np.radians(42)) * np.sin(np.radians(215)), np.sin(np.radians(42))])


def test_every_preset_gives_a_sane_palette():
    for name, c in W.PRESETS.items():
        assert c.name == name
        p = c.palette()
        for k in ("zenith", "haze", "water_calm", "water_rough", "sun_tint"):
            assert p[k].shape == (3,) and np.all(p[k] >= 0) and np.all(p[k] <= 1), (name, k)
        assert 0 <= p["directional"] <= 1 and p["glow"] >= 0 and p["fog_dist"] > 0
        assert np.linalg.norm(p["sun"]) == pytest.approx(1.0)


def test_presets_order_sensibly():
    pal = {n: c.palette() for n, c in W.PRESETS.items()}
    lum = {n: float(np.mean(p["light"])) for n, p in pal.items()}
    assert lum["dusk"] < lum["golden"] < lum["clear"]
    assert lum["squall"] < lum["clear"] and lum["overcast"] < lum["clear"]
    # overcast: flat light, no sun glow, a grey horizon and a sky covered in cloud
    assert pal["overcast"]["directional"] < 0.3 and pal["overcast"]["glow"] == 0.0
    h = pal["overcast"]["haze"]
    assert h[2] - h[0] < 0.1 and pal["overcast"]["cloud_cover"] == 1.0
    # low sun is warm
    assert pal["golden"]["light"][0] > pal["golden"]["light"][2]
    # you see least far in fog, then the squall, rain, haze, clear
    vis = [W.PRESETS[n].visibility for n in ("fog", "squall", "rain", "hazy", "clear")]
    assert vis == sorted(vis)


def test_make_conditions():
    assert W.make_conditions(None) is W.PRESETS["clear"]
    assert W.make_conditions("fog") is W.PRESETS["fog"]
    c = W.Conditions("custom", sun_elevation=10.0)
    assert W.make_conditions(c) is c
    a = W.make_conditions("random", np.random.default_rng(5))
    b = W.make_conditions("random", np.random.default_rng(5))
    assert a == b and a.name == "random"
    with pytest.raises(ValueError):
        W.make_conditions("random")
    with pytest.raises(ValueError):
        W.make_conditions("hurricane")


# ----------------------------------------------------------------------------- the continuum
def _draws(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    winds = rng.uniform(2.0, 12.0, n)
    days = [W.sample_conditions(rng, wind_speed=float(u)) for u in winds]
    get = lambda k: np.array([getattr(d, k) for d in days])  # noqa: E731
    return winds, days, get


def test_weather_is_a_continuum_not_a_handful_of_classes():
    _, days, get = _draws()
    for key in ("cloud_cover", "sun_elevation", "storminess", "water_tint"):
        v = get(key)
        assert len(np.unique(np.round(v, 3))) > 500, key
    # no clusters: every tenth of the cloud-cover range is used, and overall brightness has no gaps
    hist, _ = np.histogram(get("cloud_cover"), bins=10, range=(0, 1))
    assert hist.min() > 30, hist
    light = np.sort([float(np.mean(d.palette()["light"])) for d in days[:600]])
    assert np.diff(light).max() < 0.05
    vis = np.log10(get("visibility"))
    assert vis.max() - vis.min() > 1.5 and len(np.unique(np.round(vis, 2))) > 150


def test_weather_is_correlated_but_noisy():
    wind, days, get = _draws()
    s, cover, dark, rain, vis = (get(k) for k in ("storminess", "cloud_cover", "cloud_darkness", "rain", "visibility"))
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])  # noqa: E731
    assert 0.3 < corr(wind, s) < 0.9             # windier days are more unsettled, but not always
    assert corr(s, cover) > 0.4 and corr(s, dark) > 0.5 and corr(s, np.log(vis)) < -0.3
    assert rain[s > 0.8].mean() > 3 * rain[s < 0.4].mean() + 0.02
    # not a deterministic function of the wind: breezy sunny days and dark light-air days both happen
    assert np.mean((wind > 9) & (cover < 0.3)) > 0.02
    assert np.mean((wind < 5) & (dark > 0.5)) > 0.01
    # rain only from (mostly) covered skies
    assert np.all(cover[rain > 0] >= 0.85)


def test_daylight_racing_hours():
    _, days, get = _draws(800)
    el = get("sun_elevation")
    assert el.min() >= -2.0 and el.max() < 90 and np.mean(el < 10) > 0.05 and np.mean(el > 40) > 0.1


def test_a_day_does_not_drift_into_the_night():
    for seed in range(4):
        p = W.WeatherProcess(W.PRESETS["dusk"], np.random.default_rng(seed))
        assert min(p.step(1.0).sun_elevation for _ in range(3600)) >= -6.0


def test_showers_come_and_go_on_unsettled_days_only():
    def rain_trace(s, seed):
        base = W.Conditions("random", cloud_cover=0.95 if s > 0.5 else 0.2, cloud_darkness=s, storminess=s)
        p = W.WeatherProcess(base, np.random.default_rng(seed))
        return np.array([p.step(1.0, (5.0, 0.0)).rain for _ in range(7200)])
    stormy = rain_trace(0.95, 1)
    settled = rain_trace(0.1, 1)
    assert stormy.max() > 0.2 and np.mean(stormy > 0.05) < 0.9   # showers, not constant rain
    assert settled.max() == 0.0


def test_cloud_texture_is_uniform_and_tileable():
    t = W.cloud_texture()
    assert t.min() >= 0 and t.max() < 1 and abs(t.mean() - 0.5) < 0.01
    assert abs(np.mean(t > 0.7) - 0.3) < 0.01   # a cover of 0.3 covers ~30 % of the texture
    # wraps: sampling one texture period apart gives the same value
    u, v = np.random.default_rng(0).random((2, 50))
    assert np.allclose(W.sample_clouds(u, v), W.sample_clouds(u + 1.0, v - 2.0), atol=1e-5)


# ----------------------------------------------------------------------------- the sun, and what a view is drawn with
def test_the_sun_is_where_it_should_be():
    el, az = W.solar_position(12.0, 45.0, 0.0)                  # an equinox noon: 45 deg up, in the south
    assert el == pytest.approx(45.0) and az == pytest.approx(270.0)
    assert W.solar_position(6.0, 45.0, 0.0) == pytest.approx((0.0, 0.0), abs=1e-6)          # rises in the east
    assert W.solar_position(18.0, 45.0, 0.0) == pytest.approx((0.0, 180.0), abs=1e-6)       # sets in the west
    assert W.solar_position(12.0, 45.0, 23.0)[0] > el > W.solar_position(12.0, 45.0, -23.0)[0]


def test_describe():
    assert W.PRESETS["fog"].describe() == "fog"
    c = W.Conditions("random", sun_elevation=30.0, cloud_cover=0.9, cloud_darkness=0.7, visibility=2500.0, rain=0.5)
    assert c.describe() == "sun +30° cloud 90% dark vis 2.5km rain 0.5"


def test_cloud_shadows_need_sun_and_broken_cloud():
    x, y = np.meshgrid(np.linspace(-3000, 3000, 60), np.linspace(-3000, 3000, 60))
    broken = W.cloud_shadow(x, y, W.PRESETS["clear"].replace(cloud_cover=0.5).palette())
    assert 0.55 <= broken.min() < 0.85 and broken.max() == 1.0
    for name in ("clear", "overcast", "night"):
        assert np.all(W.cloud_shadow(x, y, W.PRESETS[name].palette()) == 1.0)


def test_more_cover_means_more_cloud_overhead():
    u, v = np.random.default_rng(0).random((2, 4000))
    opacity = [W.cloud_alpha_shade(W.sample_clouds(u, v), np.ones(4000), cover)[0].mean() for cover in (0.0, 0.3, 0.6, 1.0)]
    assert opacity[0] < 0.01 and opacity == sorted(opacity) and opacity[-1] > 0.7
    assert W.cloud_alpha_shade(np.ones(1), np.zeros(1), 1.0)[0][0] == 0.0        # they fade out at the horizon


def test_the_sky_and_the_shadows_show_the_same_clouds():
    """Looking along a ray at the deck and standing under that spot must find the same cloud."""
    x, y = np.random.default_rng(0).uniform(-2000, 2000, (2, 30))
    u, v = W.cloud_coords(np.zeros(30), np.zeros(30), np.ones(30), (x, y), (0.3, 0.6))
    k = W.CLOUD_SCALE / W.CLOUD_HEIGHT
    assert np.allclose(u, x * k + 0.3) and np.allclose(v, y * k + 0.6)


def test_puffs_have_clouds_above_them():
    class Wind:
        puff_xy, puff_r, puff_a = np.array([[0.0, 500.0], [0.0, -500.0]]), np.array([120.0, 120.0]), np.array([0.4, -0.3])

    dx, dy, dz = np.zeros(2), np.array([0.74, -0.74]), np.array([0.67, 0.67])
    puff, lull = W.puff_cloud_bonus(dx, dy, dz, (0.0, 0.0), Wind())
    assert puff > 0.3 and lull < 0.01
    assert not W.puff_cloud_bonus(dx, dy, dz, (0.0, 0.0), object()).any()


def test_rain_slants_with_the_wind_across_the_view():
    right, up = (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)                # looking north
    slant = lambda *wind, **kw: W.rain_slant(wind, right, up, **kw)  # noqa: E731
    assert slant(0.0, 0.0) == slant(0.0, -10.0) == 0.0
    assert 0.0 < slant(4.0, 0.0) < slant(9.0, 0.0) and slant(-4.0, 0.0) == -slant(4.0, 0.0)
    assert slant(4.0, 0.0, cam_vel=(4.0, 0.0)) == 0.0           # it falls straight for someone moving with the air
    assert slant(100.0, 0.0) == 1.8


def test_rain_on_the_view():
    img = np.full((H, Wd, 3), 60, dtype=np.uint8)
    assert W.add_rain(img, 0.0, 0.0) is img
    light, heavy = W.add_rain(img, 1.0, 0.3), W.add_rain(img, 1.0, 1.0)
    assert light.shape == img.shape and light.dtype == np.uint8 and np.all(img == 60)
    changed = [np.mean(np.abs(a.astype(int) - 60) > 8) for a in (light, heavy)]
    assert 0 < changed[0] < changed[1]
    assert np.array_equal(heavy, W.add_rain(img, 1.0, 1.0)) and not np.array_equal(heavy, W.add_rain(img, 1.1, 1.0))
