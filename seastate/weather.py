"""Weather and light: where the sun is, the clouds, how far you can see, and whether it rains.

What the day *looks* like changes what a sailor sees, and so the agent's observation:

* the sun's height and bearing: how bright everything is, warm low light at dawn and dusk, which
  side of a sail is lit, the glow around the sun,
* clouds (cover and how dark they are): actual clouds drifting across the sky, flatter light, grey
  water, the sun's glow hidden,
* visibility (haze, fog, rain): far boats and marks fade into the haze sooner,
* rain: streaks across the view and a grey veil,
* the water's own tint (bluer or greener from day to day).

Weather is a continuum, not a set of classes. A day is drawn by :func:`sample_conditions` from a
hidden *storminess* (how unsettled the day is) that is correlated with the wind speed: windier days
tend to be darker, hazier, wetter and to have a bigger, older sea, but each quantity has its own
noise, so a breezy sunny day or a dark calm one still happen. The time of day is drawn separately.
During a race :class:`WeatherProcess` lets the day drift: cloud cover and darkness wander, showers
come and go, the clouds move with the wind, the sun moves.

:data:`PRESETS` are named points on the continuum (``"clear"``, ``"morning"``, ``"golden"``,
``"dusk"``, ``"hazy"``, ``"overcast"``, ``"fog"``, ``"rain"``, ``"squall"``), fixed and static, for
tests, demos and keyboard play. ``make_conditions("random", rng)`` draws a day.

Sun direction follows the world convention: azimuth is the direction *towards* the sun, degrees
counter-clockwise from east.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Union

import numpy as np

# the reference palette (a clear day, sun 42 deg up): the first-person cameras' original colours
CLEAR_ZENITH = np.array([0.27, 0.48, 0.80])
CLEAR_HAZE = np.array([0.80, 0.85, 0.90])
CLEAR_WATER_CALM = np.array([0.38, 0.52, 0.60])
CLEAR_WATER_ROUGH = np.array([0.07, 0.17, 0.30])

GREY_SKY = np.array([0.66, 0.68, 0.70])
GREY_WATER_CALM = np.array([0.40, 0.45, 0.47])
GREY_WATER_ROUGH = np.array([0.13, 0.17, 0.20])
WARM_TINT = np.array([1.0, 0.88, 0.74])      # low sun (skylight keeps the shadows blue)
WARM_HAZE = np.array([0.98, 0.76, 0.58])     # horizon at sunrise / sunset
LOW_ZENITH = np.array([0.20, 0.33, 0.62])    # deeper blue overhead when the sun is low
FOG_WHITE = np.array([0.80, 0.82, 0.83])
CLOUD_WHITE = np.array([0.97, 0.97, 0.98])
CLOUD_LIGHT_BASE = np.array([0.78, 0.80, 0.83])  # the shaded base of a fair-weather cloud
CLOUD_DARK = np.array([0.30, 0.32, 0.36])        # a rain cloud's base
WATER_TINT = np.array([-0.03, -0.005, 0.04])     # + bluer, - greener

KOSCHMIEDER = 3.912  # visibility = 3.912 / extinction (2 % contrast threshold)
REF_VISIBILITY = 5477.0  # haze e-folding 1400 m: the cameras' original haze
CLOUD_HEIGHT = 1500.0  # m, for parallax and drift
CLOUD_SCALE = 0.16  # cloud texture units per (horizontal distance / cloud height)
RAIN_VISIBILITY = 1750.0  # m, in rain of intensity 1 and otherwise clear air (about 20 mm/h)
RAIN_COVER = 0.85  # rain falls from at least this much cloud
RAIN_LAG = 0.1  # the wind of a shower leads its rain by this fraction of its length


def rain_extinction(rain: float) -> float:
    """How much rain of intensity 0..1 dims the view, as an extinction coefficient (1/m). It grows with
    the 0.63 power of the rain rate (Atlas 1953)."""
    return KOSCHMIEDER / RAIN_VISIBILITY * max(rain, 0.0) ** 0.63


def _smooth(e0: float, e1: float, x: float) -> float:
    t = min(1.0, max(0.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


@dataclass(frozen=True)
class Conditions:
    """What the day looks like at one moment. ``visibility`` in metres (meteorological visibility:
    where a dark object fades to 2 % contrast); ``cloud_cover``, ``cloud_darkness``, ``rain`` 0..1;
    ``water_tint`` about -1 (greener) .. 1 (bluer); ``cloud_offset`` (texture units) moves the cloud
    field; ``storminess`` is the hidden driver it was drawn from (for analysis, not drawn)."""

    name: str = "clear"
    sun_elevation: float = 42.0   # degrees above the horizon (negative: after sunset)
    sun_azimuth: float = 215.0    # degrees CCW from east, towards the sun
    cloud_cover: float = 0.0
    cloud_darkness: float = 0.0
    visibility: float = REF_VISIBILITY
    rain: float = 0.0
    water_tint: float = 0.0
    cloud_offset: tuple = (0.0, 0.0)
    storminess: float = 0.0

    def replace(self, **kw) -> "Conditions":
        return dataclasses.replace(self, **kw)

    @property
    def sun(self) -> np.ndarray:
        el, az = math.radians(self.sun_elevation), math.radians(self.sun_azimuth)
        return np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])

    @property
    def fog_dist(self) -> float:
        """e-folding distance of the haze (m), as the cameras use it."""
        return max(self.visibility, 20.0) / KOSCHMIEDER

    def describe(self) -> str:
        """A short human description (the dashboard's "sky" line)."""
        if self.name not in ("random", ""):
            return self.name
        bits = [f"sun {self.sun_elevation:+.0f}°", f"cloud {self.cloud_cover:.0%}"]
        if self.cloud_cover > 0.2:
            bits.append("dark" if self.cloud_darkness > 0.6 else "grey" if self.cloud_darkness > 0.3 else "white")
        bits.append(f"vis {self.visibility / 1000:.1f}km")
        if self.rain > 0.02:
            bits.append(f"rain {self.rain:.1f}")
        return " ".join(bits)

    def palette(self) -> dict:
        """Colours (0..1 RGB) and numbers for the first-person cameras:

        ``sun`` (unit vector towards the sun), ``sun_tint``, ``zenith`` and ``haze`` (the sky between
        the clouds, overhead and at the horizon; haze is also the fog colour), ``water_calm`` /
        ``water_rough``, ``light`` (RGB multiplier for objects), ``directional`` (0 = flat overcast
        light, 1 = full sun), ``glow`` (the glow around the sun), ``cloud_cover``, ``cloud_lit`` /
        ``cloud_dark`` (cloud colours), ``cloud_offset``, ``fog_dist`` (m), ``rain``.

        On a clear day with the sun high this is exactly the cameras' original palette."""
        el = self.sun_elevation
        cover = min(1.0, max(0.0, self.cloud_cover))
        dark = min(1.0, max(0.0, self.cloud_darkness))
        day = _smooth(-8.0, 18.0, el)            # 0 in deep twilight, 1 with the sun 18 deg up
        night = _smooth(-4.0, -12.0, el)         # 0 in day/dusk, 1 at night (sailrl#36)
        low = 1.0 - _smooth(3.0, 25.0, el)       # how low (warm) the sun is
        sun_through = 1.0 - cover ** 1.3         # how much direct sun gets through on average
        # overall brightness: twilight is dim, night dimmer still (moonlit), cloud takes light away
        base_bright = (0.28 + 0.72 * day) * (1.0 - 0.68 * night)
        bright = base_bright * (1.0 - cover * (0.18 + 0.42 * dark ** 1.2))
        warm = low * sun_through * _smooth(-6.0, 0.0, el)
        tint = 1.0 + warm * (WARM_TINT - 1.0)
        if night > 0.0:
            tint = tint * (1.0 - night) + np.array([0.78, 0.86, 1.0]) * night
        light = bright * tint
        base_sky = (0.22 + 0.78 * _smooth(-9.0, 8.0, el)) * (1.0 - 0.74 * night)
        sky_bright = base_sky * (1.0 - cover * (0.12 + 0.35 * dark ** 1.2))

        # clear sky between the clouds; haze whitens it (clearer than the reference: deeper blue)
        turbid = float(np.clip(math.log(REF_VISIBILITY / max(self.visibility, 50.0)) / math.log(REF_VISIBILITY / 800.0),
                               -0.15, 0.7))
        zenith = CLEAR_ZENITH + low * (LOW_ZENITH - CLEAR_ZENITH)
        haze = CLEAR_HAZE + warm * (WARM_HAZE - CLEAR_HAZE)
        zenith = zenith + turbid * (haze - zenith)
        # under a full cloud deck the horizon is grey
        grey = cover ** 2
        haze = haze + grey * (GREY_SKY * (1.05 - 0.4 * dark) - haze)
        thick = 1.0 - _smooth(400.0, 3000.0, self.visibility)  # fog and heavy rain whiten the horizon
        haze = haze + thick * (FOG_WHITE * (1.0 - 0.3 * dark) - haze)
        zenith = zenith + thick * (FOG_WHITE * 0.97 - zenith)

        g = cover * (0.5 + 0.5 * dark)
        calm = CLEAR_WATER_CALM + g * (GREY_WATER_CALM - CLEAR_WATER_CALM) + self.water_tint * WATER_TINT
        rough = CLEAR_WATER_ROUGH + g * (GREY_WATER_ROUGH - CLEAR_WATER_ROUGH) + 0.5 * self.water_tint * WATER_TINT

        cloud_lit = CLOUD_WHITE * (1.0 + warm * (np.array([1.0, 0.85, 0.72]) - 1.0))
        cloud_dark = CLOUD_LIGHT_BASE + dark * (CLOUD_DARK - CLOUD_LIGHT_BASE)
        moon_az = math.radians((self.sun_azimuth + 180.0) % 360.0)
        moon_el = math.radians(32.0)
        moon = np.array([math.cos(moon_el) * math.cos(moon_az),
                         math.cos(moon_el) * math.sin(moon_az),
                         math.sin(moon_el)])
        return dict(
            sun=self.sun,
            sun_tint=np.clip(tint, 0.0, 1.0),
            moon=moon,
            night=float(night),
            zenith=np.clip(zenith * sky_bright, 0.0, 1.0),
            haze=np.clip(haze * sky_bright, 0.0, 1.0),
            water_calm=np.clip(calm * bright, 0.0, 1.0),
            water_rough=np.clip(rough * bright, 0.0, 1.0),
            light=np.clip(light, 0.0, 1.2),
            directional=float(day * (1.0 - 0.85 * cover ** 1.3)),
            glow=float(sun_through ** 2 * _smooth(-4.0, 2.0, el) * (1.0 + 1.5 * low)),
            cloud_cover=float(cover),
            cloud_darkness=float(dark),
            cloud_lit=np.clip(cloud_lit * sky_bright, 0.0, 1.0),
            cloud_dark=np.clip(cloud_dark * sky_bright, 0.0, 1.0),
            cloud_offset=np.asarray(self.cloud_offset, dtype=float),
            fog_dist=self.fog_dist,
            rain=float(self.rain),
        )


PRESETS = {
    "clear": Conditions("clear"),
    "morning": Conditions("morning", sun_elevation=14.0, sun_azimuth=20.0, cloud_cover=0.15, cloud_darkness=0.05,
                          visibility=4000.0, storminess=0.2),
    "golden": Conditions("golden", sun_elevation=6.0, sun_azimuth=200.0, cloud_cover=0.2, cloud_darkness=0.1,
                         visibility=4500.0, storminess=0.25),
    "dusk": Conditions("dusk", sun_elevation=-2.5, sun_azimuth=170.0, cloud_cover=0.25, cloud_darkness=0.2,
                       visibility=4000.0, storminess=0.3),
    "night": Conditions("night", sun_elevation=-20.0, sun_azimuth=140.0, cloud_cover=0.15, cloud_darkness=0.2,
                        visibility=4500.0, storminess=0.2),
    "hazy": Conditions("hazy", sun_elevation=35.0, sun_azimuth=230.0, cloud_cover=0.2, cloud_darkness=0.1,
                       visibility=1800.0, storminess=0.3),
    "overcast": Conditions("overcast", sun_elevation=35.0, sun_azimuth=215.0, cloud_cover=1.0, cloud_darkness=0.35,
                           visibility=4500.0, storminess=0.6),
    "fog": Conditions("fog", sun_elevation=25.0, sun_azimuth=215.0, cloud_cover=0.95, cloud_darkness=0.15,
                      visibility=350.0, storminess=0.3),
    "rain": Conditions("rain", sun_elevation=30.0, sun_azimuth=215.0, cloud_cover=1.0, cloud_darkness=0.65,
                       visibility=1500.0, rain=0.6, storminess=0.8),
    "squall": Conditions("squall", sun_elevation=30.0, sun_azimuth=215.0, cloud_cover=1.0, cloud_darkness=0.95,
                         visibility=700.0, rain=1.0, storminess=1.0),
}
NAMES = tuple(PRESETS)


# ----------------------------------------------------------------------------- drawing a day
def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def solar_position(hour: float, latitude_deg: float, declination_deg: float) -> tuple[float, float]:
    """Sun elevation and compass-free bearing (deg) at local solar ``hour``: the bearing is measured
    CCW from east with north at +90, as the world frame."""
    lat, dec = math.radians(latitude_deg), math.radians(declination_deg)
    h = math.radians(15.0 * (hour - 12.0))
    sin_el = math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(h)
    el = math.asin(max(-1.0, min(1.0, sin_el)))
    # azimuth from north, clockwise
    az_n = math.atan2(-math.sin(h) * math.cos(dec),
                      math.cos(lat) * math.sin(dec) - math.sin(lat) * math.cos(dec) * math.cos(h))
    return math.degrees(el), (90.0 - math.degrees(az_n)) % 360.0


def storminess_for_wind(wind_speed: float, rng: np.random.Generator) -> float:
    """The hidden storminess of a day with this mean wind (m/s): higher in a breeze, but noisy (a
    sunny 18-knotter and a dark 6-knot drizzle both happen)."""
    return _sigmoid(0.45 * (wind_speed - 6.5) + 1.2 * rng.standard_normal())


def sample_conditions(rng: np.random.Generator, wind_speed: Optional[float] = None,
                      storminess: Optional[float] = None) -> Conditions:
    """Draw a day from the continuum. ``storminess`` (0..1) drives cloud, darkness, haze and rain;
    if not given it is drawn from ``wind_speed`` (m/s; a 4-12 m/s day if that is None too)."""
    if storminess is None:
        if wind_speed is None:
            wind_speed = float(rng.uniform(3.0, 12.0))
        storminess = storminess_for_wind(wind_speed, rng)
    s = float(np.clip(storminess, 0.0, 1.0))
    # time of day: racing hours, any season, mid latitudes
    hour = float(rng.uniform(8.0, 19.0))
    el, az = solar_position(hour, float(rng.uniform(25.0, 55.0)), float(rng.uniform(-10.0, 23.0)))
    el = max(el, -2.0)
    cover = float(np.clip(_sigmoid(5.0 * (s - 0.5) + 1.3 * rng.standard_normal()), 0.0, 1.0))
    dark = float(np.clip((0.15 + 0.9 * s ** 1.5 + 0.15 * rng.standard_normal()) * math.sqrt(cover), 0.0, 1.0))
    log_vis = 4.05 - 1.1 * s ** 2 + 0.25 * rng.standard_normal()
    vis = 10 ** log_vis
    # fog belongs to light air and settled days
    calm = 1.0 if wind_speed is None else _smooth(7.0, 3.0, wind_speed)
    fog = rng.random() < 0.08 * calm * (1.0 - s)
    if fog:
        vis = float(rng.uniform(200.0, 900.0))
        cover = max(cover, 0.8)
        dark = min(dark, 0.3)
    rain = 0.0
    p_rain = max(0.0, (s - 0.45) * 1.6) * cover ** 2
    if rng.random() < p_rain:
        rain = float(np.clip(rng.uniform(0.15, 1.0) * (0.4 + 0.6 * s), 0.0, 1.0))
        dark = max(dark, 0.45 + 0.5 * rain)
        cover = max(cover, 0.85)
        vis = min(vis, 3500.0 / (0.4 + 1.6 * rain))
    elif not fog:
        vis *= 10 ** (0.6 * s ** 2)         # most of a stormy day's murk is its rain: between showers you see further
    return Conditions(
        name="random", sun_elevation=float(el), sun_azimuth=float(az), cloud_cover=cover,
        cloud_darkness=float(min(dark, 1.0)), visibility=float(np.clip(vis, 150.0, 40000.0)), rain=rain,
        water_tint=float(np.clip(0.5 * rng.standard_normal(), -1.0, 1.0)),
        cloud_offset=(float(rng.uniform(0, 1)), float(rng.uniform(0, 1))), storminess=s)


def random_conditions(rng: np.random.Generator, wind_speed: Optional[float] = None) -> Conditions:
    return sample_conditions(rng, wind_speed)


def make_conditions(spec: Union[None, str, Conditions] = None, rng: Optional[np.random.Generator] = None,
                    wind_speed: Optional[float] = None) -> Conditions:
    """``None`` -> clear, a preset name, ``"random"`` (needs ``rng``; correlated with ``wind_speed``
    if given), or a :class:`Conditions`."""
    if spec is None:
        return PRESETS["clear"]
    if isinstance(spec, Conditions):
        return spec
    if spec == "random":
        if rng is None:
            raise ValueError("weather='random' needs an rng")
        return sample_conditions(rng, wind_speed)
    if spec not in PRESETS:
        raise ValueError(f"unknown weather {spec!r}; choose from {NAMES + ('random',)}")
    return PRESETS[spec]


def sea_state_for(storminess: float, rng: np.random.Generator) -> dict:
    """How the day's storminess shapes the sea beyond the local wind: an unsettled day has an older,
    bigger sea (more fetch) and often a swell from elsewhere. Returns SpectralSea settings."""
    s = float(storminess)
    fetch = float(np.clip(20000.0 * math.exp(1.6 * (s - 0.35) + 0.35 * rng.standard_normal()), 4000.0, 150000.0))
    out = dict(fetch=fetch, swell_hs=0.0)
    if rng.random() < 0.15 + 0.6 * s:
        out.update(swell_hs=float(rng.uniform(0.1, 0.4) + 1.0 * s * rng.random()),
                   swell_tp=float(rng.uniform(7.0, 12.0)), swell_offset=float(rng.uniform(-1.0, 1.0)))
    return out


# ----------------------------------------------------------------------------- the day drifts
class WeatherProcess:
    """Lets a day drift during a race, around the values it was drawn with: cloud cover, darkness and
    visibility wander (Ornstein-Uhlenbeck, a few minutes' memory), showers come and go on unsettled
    days, the clouds drift with the wind, the sun moves (15 deg an hour along its arc, approximated
    as straight up or down). A shower's wind comes a little before its rain, and rain always has cloud
    above it and shortens the view. ``step(dt, wind_velocity)`` returns the new :class:`Conditions`."""

    TAU = 240.0  # s

    def __init__(self, base: Conditions, rng: np.random.Generator) -> None:
        self.base, self.rng = base, rng
        self.c = base
        self.cover_z = 0.0
        self.dark_z = 0.0
        self.vis_z = 0.0
        self.shower = 0.0        # current shower intensity
        self.shower_left = 0.0   # s
        self.shower_peak = 0.0
        self.shower_len = 1.0
        self.squall_shift_rad = 0.0  # wind direction shift (rad) brought by the active shower/squall (sailrl#32)
        self.squall_just_started = False
        self.offset = np.array(base.cloud_offset, dtype=float)
        self.sun_rate = float(rng.choice([-1.0, 1.0])) * 0.004  # deg/s (~15 deg/h)

    @property
    def wind_gust_factor(self) -> float:
        """Multiplicative wind-speed boost from an active shower/squall (1.0 in settled weather; sailrl#32)."""
        return 1.0 + 0.35 * self.shower

    @property
    def wind_shift_rad(self) -> float:
        """Temporary wind direction shift (rad) coupled to an active shower/squall (sailrl#32)."""
        return self.squall_shift_rad * self.shower

    def trigger_squall(self, duration: float = 120.0, peak: float = 0.85, shift_deg: float = 15.0) -> None:
        """Start a squall / shower right now (dark clouds, rain, gust front and wind shift; sailrl#32)."""
        self.shower_len = max(float(duration), 1.0)
        self.shower_left = self.shower_len
        self.shower_peak = float(np.clip(peak, 0.1, 1.0))
        self.squall_shift_rad = math.radians(shift_deg)
        self.squall_just_started = True

    def _ou(self, z, dt, sigma):
        a = math.exp(-dt / self.TAU)
        return z * a + sigma * math.sqrt(1 - a * a) * self.rng.standard_normal()

    def step(self, dt: float, wind_velocity=(0.0, 0.0)) -> Conditions:
        b = self.base
        s = b.storminess
        self.cover_z = self._ou(self.cover_z, dt, 0.12 + 0.1 * s)
        self.dark_z = self._ou(self.dark_z, dt, 0.08 + 0.1 * s)
        self.vis_z = self._ou(self.vis_z, dt, 0.12)
        # showers on unsettled days: a few per hour when it is dark and stormy
        self.squall_just_started = False
        rate = max(0.0, s - 0.4) * b.cloud_cover * 6.0 / 3600.0
        if self.shower_left <= 0.0 and self.rng.random() < rate * dt:
            self.shower_len = self.shower_left = float(self.rng.uniform(60.0, 300.0))
            self.shower_peak = float(self.rng.uniform(0.2, 1.0) * (0.4 + 0.6 * s))
            self.squall_shift_rad = math.radians(float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(8.0, 20.0)))
            self.squall_just_started = True
        if self.shower_left > 0.0:
            self.shower_left -= dt
            ph = 1.0 - self.shower_left / self.shower_len
            self.shower = self.shower_peak * math.sin(math.pi * min(max(ph, 0.0), 1.0))
            wet = min(max((ph - RAIN_LAG) / (1.0 - RAIN_LAG), 0.0), 1.0)
            shower_rain = self.shower_peak * math.sin(math.pi * wet)
        else:
            self.shower = shower_rain = 0.0
            self.squall_shift_rad = 0.0
        cover = float(np.clip(b.cloud_cover + self.cover_z + 0.5 * self.shower, 0.0, 1.0))
        dark = float(np.clip(b.cloud_darkness + self.dark_z + 0.4 * self.shower, 0.0, 1.0))
        rain = float(np.clip(b.rain * (1.0 + self.dark_z) + shower_rain, 0.0, 1.0))
        # rain needs cloud: the deck closes over and darkens as the rain sets in
        wet = _smooth(0.0, 0.1, rain)
        cover = max(cover, RAIN_COVER * wet)
        dark = max(dark, (0.35 + 0.5 * rain) * wet)
        # the day's own visibility already includes the rain it was drawn with
        ext = KOSCHMIEDER / (b.visibility * math.exp(self.vis_z))
        vis = KOSCHMIEDER / (ext + max(0.0, rain_extinction(rain) - rain_extinction(b.rain)))
        # clouds move with the wind aloft (a bit faster than at the surface). The offset is added to the
        # position being looked up, so the clouds move the opposite way to it
        u, v = wind_velocity
        self.offset -= np.array([u, v]) * 1.5 * dt / CLOUD_HEIGHT * CLOUD_SCALE
        # a day does not drift into the night, and a night is not lifted into dusk (sailrl#89)
        el = max(self.c.sun_elevation + self.sun_rate * dt, min(-6.0, b.sun_elevation))
        self.c = b.replace(cloud_cover=cover, cloud_darkness=dark, rain=rain, visibility=float(vis),
                           sun_elevation=float(el), cloud_offset=(float(self.offset[0]), float(self.offset[1])))
        return self.c


# ----------------------------------------------------------------------------- clouds
@lru_cache(maxsize=1)
def cloud_texture(n: int = 256) -> np.ndarray:
    """A tileable (n, n) float32 cloud-density field, uniformly distributed in [0, 1) (so a cover of
    0.3 covers about 30 % of the sky), the same everywhere it is used (both cameras)."""
    rng = np.random.default_rng(20261202)
    acc = np.zeros((n, n))
    amp, tot = 1.0, 0.0
    for period in (4, 8, 16, 32):
        lat = rng.random((period, period))
        x = np.arange(n) * period / n
        i0 = np.floor(x).astype(int)
        f = x - i0
        f = f * f * (3 - 2 * f)
        i1 = (i0 + 1) % period
        rows = lat[i0] * (1 - f)[:, None] + lat[i1] * f[:, None]
        acc += amp * (rows[:, i0] * (1 - f)[None, :] + rows[:, i1] * f[None, :])
        tot += amp
        amp *= 0.5
    flat = acc.ravel()
    ranks = np.empty(flat.size)
    ranks[np.argsort(flat, kind="stable")] = (np.arange(flat.size) + 0.5) / flat.size
    return ranks.reshape(n, n).astype(np.float32)


def sample_clouds(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bilinear, wrapped lookup of :func:`cloud_texture` at texture coordinates (u, v), as the GPU's
    LINEAR + REPEAT sampler does (u along the texture's x)."""
    tex = cloud_texture()
    n = tex.shape[0]
    x = np.asarray(u, dtype=np.float64) * n - 0.5
    y = np.asarray(v, dtype=np.float64) * n - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    x0 = x0.astype(np.int64) % n
    y0 = y0.astype(np.int64) % n
    x1, y1 = (x0 + 1) % n, (y0 + 1) % n
    a = tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx
    b = tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx
    return a * (1 - fy) + b * fy


def cloud_coords(dx, dy, dz, eye_xy, offset):
    """Texture coordinates of the cloud deck seen along world directions (dx, dy, dz > 0)."""
    k = CLOUD_SCALE / (np.maximum(dz, 0.0) + 0.08)
    return (dx * k + eye_xy[0] * CLOUD_SCALE / CLOUD_HEIGHT + offset[0],
            dy * k + eye_xy[1] * CLOUD_SCALE / CLOUD_HEIGHT + offset[1])


def cloud_alpha_shade(n, dz, cover):
    """Opacity and interior darkness of the clouds for density ``n`` (0..1) along rays with height dz."""
    lo = 1.0 - cover
    a = np.clip((n - lo) / 0.28, 0.0, 1.0)
    a = a * a * (3 - 2 * a)
    th = np.clip((n - lo) / 0.7, 0.0, 1.0)
    fade = np.clip(dz / 0.06, 0.0, 1.0)
    return a * fade * 0.97, th


def cloud_shadow(x, y, pal: dict) -> np.ndarray:
    """Water brightness multiplier (0.55..1.0) from clouds casting shadows on the sea (sailrl#36).
    Active on broken-cloud sunny days (0.02 < cloud_cover < 0.96, sun above horizon); creates
    dark patches that move with the cloud deck independently of wind puffs."""
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    cover = float(pal.get("cloud_cover", 0.0))
    sun = pal["sun"]
    if cover <= 0.02 or cover >= 0.96 or float(sun[2]) <= 0.05:
        return np.ones_like(x, dtype=np.float32)
    inv_sz = CLOUD_HEIGHT / max(float(sun[2]), 0.15)
    off = pal["cloud_offset"]
    k = CLOUD_SCALE / CLOUD_HEIGHT
    u = (x + np.float32(float(sun[0]) * inv_sz)) * np.float32(k) + np.float32(float(off[0]))
    v = (y + np.float32(float(sun[1]) * inv_sz)) * np.float32(k) + np.float32(float(off[1]))
    n = sample_clouds(u, v)
    lo = 1.0 - cover
    cov = np.clip((n - lo) / 0.28, 0.0, 1.0)
    cov = cov * cov * (3.0 - 2.0 * cov)
    strength = 0.40 * (1.0 - cover * 0.5) * min(1.0, (float(sun[2]) - 0.05) / 0.25)
    return (1.0 - strength * cov).astype(np.float32)


def puff_cloud_bonus(dx, dy, dz, eye_xy, wind, cloud_h: float = 450.0) -> np.ndarray:
    """Extra sky cloud density (0..0.45) directly above positive wind puffs in AnalyticalWind (sailrl#36)."""
    pxy = getattr(wind, "puff_xy", None)
    pr = getattr(wind, "puff_r", None)
    pa = getattr(wind, "puff_a", None)
    if pxy is None or pr is None or pa is None or len(pa) == 0:
        return np.zeros_like(dz, dtype=np.float32)
    pos = pa > 0.08
    if not np.any(pos):
        return np.zeros_like(dz, dtype=np.float32)
    t = cloud_h / np.maximum(dz, 0.05)
    sx = eye_xy[0] + dx * t
    sy = eye_xy[1] + dy * t
    rx = sx[:, None] - pxy[pos, 0][None, :]
    ry = sy[:, None] - pxy[pos, 1][None, :]
    r2 = (1.6 * pr[pos]) ** 2
    g = np.exp(-0.5 * (rx * rx + ry * ry) / r2[None, :])
    return np.clip((g * pa[pos][None, :]).sum(-1) * 0.9, 0.0, 0.45).astype(np.float32)


# ----------------------------------------------------------------------------- rain on the view
def rain_slant(wind_vel, cam_right, cam_up, cam_vel=(0.0, 0.0, 0.0),
               fall_speed: float = 7.0, max_slant: float = 1.8) -> float:
    """Screen-space rain streak slope ``dx / dy`` (pixels right per pixel down) from the 3D raindrop
    velocity relative to the camera (sailrl#77).

    ``wind_vel`` is ``(wx, wy)`` (m/s, direction the air is going), ``cam_right`` and ``cam_up`` are
    world-space unit vectors for screen-right and screen-up, and ``cam_vel`` is the camera's world
    velocity ``(vx, vy[, vz])``. Positive slant means streaks lean down-and-right (wind from the left)."""
    wx, wy = float(wind_vel[0]), float(wind_vel[1])
    cv = np.asarray(cam_vel, dtype=float).ravel()
    vx = float(cv[0]) if cv.size >= 1 else 0.0
    vy = float(cv[1]) if cv.size >= 2 else 0.0
    vz = float(cv[2]) if cv.size >= 3 else 0.0
    v_rel = np.array([wx - vx, wy - vy, -float(fall_speed) - vz], dtype=float)
    r = np.asarray(cam_right, dtype=float)
    u = np.asarray(cam_up, dtype=float)
    v_right = float(np.dot(v_rel, r))
    v_down = float(-np.dot(v_rel, u))
    return float(np.clip(v_right / max(v_down, 1.5), -max_slant, max_slant))


def add_rain(img: np.ndarray, t: float, intensity: float, haze=None, seed: int = 0,
             slant: float = 0.18) -> np.ndarray:
    """Rain streaks over an (H, W, 3) uint8 image: thin, wind-slanted light streaks, new ones
    every 1/20 s (motion-blurred drops a few metres in front of the eye), and a faint grey veil.
    Deterministic in ``t`` and ``seed``. Returns a new image."""
    if intensity <= 0.0:
        return img
    from PIL import Image, ImageDraw

    H, W = img.shape[:2]
    frame = int(math.floor(t * 20.0 + 1e-6))
    rng = np.random.default_rng([seed & 0xFFFFFFFF, frame & 0xFFFFFFFF, 7])
    n = int(intensity * W * H / 260.0)
    pad = abs(float(slant)) * 0.12 * H
    x = rng.uniform(-0.1 * W - pad, 1.1 * W + pad, n)
    y = rng.uniform(-0.1 * H, 1.0 * H, n)
    length = rng.uniform(0.04, 0.11, n) * H
    lean = float(slant) * (1.0 + 0.25 * rng.standard_normal(n))
    a = rng.uniform(0.25, 0.7, n)
    mask = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(mask)
    width = max(1, int(round(H / 400.0)))
    for xi, yi, li, si, ai in zip(x.tolist(), y.tolist(), length.tolist(), lean.tolist(), a.tolist()):
        d.line([(xi, yi), (xi + si * li, yi + li)], fill=int(255 * ai), width=width)
    m = np.asarray(mask, dtype=np.float32)[..., None] / 255.0 * (0.30 + 0.25 * intensity)
    streak = np.array([0.86, 0.88, 0.90]) if haze is None else np.clip(np.asarray(haze) * 1.12 + 0.05, 0, 1)
    out = img.astype(np.float32) / 255.0
    veil = 0.06 * intensity
    out = out * (1.0 - veil) + veil * streak
    out = out * (1.0 - m) + m * streak
    return (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
