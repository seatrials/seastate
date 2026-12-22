"""One day's weather, with its parts acting on one another.

A :class:`Day` holds a wind, a sea, a current and what the sky is doing, and couples them: a stormy day
brings a bigger, older sea; rain flattens the short waves; a squall arrives with a gust front, a stronger
wind and a shift. Every environment that uses it gets the same day from the same seed.

    day = Day(make_wind("analytical"), make_waves("spectral"), make_current(None), weather="random")
    day.reset(np.random.default_rng(0))
    while sailing:
        for _ in range(substeps):
            day.advance(physics_dt)      # air and water move
        day.step(control_dt)             # the sky changes, and may bring a squall
        u, v = day.wind_at(x, y)

What the weather then does to a boat is the environment's business.

Axes are x east, y north, in metres. Angles are counter-clockwise from east; the wind's direction is where
it comes from, the directions of waves and current are where they go.
"""

from __future__ import annotations

import copy
import math
from typing import Optional

import numpy as np

from .current import CurrentModel, make_current
from .waves import WaveModel, make_waves
from .weather import Conditions, WeatherProcess, make_conditions, sample_conditions, sea_state_for
from .wind import WindModel, make_wind

# each use of the day's randomness has its own stream, seeded from (not drawn from) the episode's
RANDOM_DAY, NAMED_DAY, SQUALL = 0xC10D, 0xC10E, 0x5C0A
_SEA_SETTINGS = ("fetch", "swell_hs", "swell_tp", "swell_direction")


def _stream(rng, *key):
    """A new generator that depends on ``rng`` and ``key`` and leaves ``rng`` as it was."""
    return np.random.default_rng([int(copy.deepcopy(rng).integers(2**62)), *key])


class Day:
    """``weather`` is ``"random"`` (drawn at every reset to suit the wind; it drifts), a preset name,
    :class:`Conditions`, or None for clear. ``coupled`` lets showers and rain reach the wind and the sea; without it
    they are only seen."""

    def __init__(self, wind="analytical", waves="spectral", current=None, weather=None, coupled: bool = True) -> None:
        self.wind: WindModel = make_wind(wind)
        self.waves: WaveModel = make_waves(waves)
        self.current: CurrentModel = make_current(current)
        self.weather, self.coupled = weather, bool(coupled)
        self.conditions: Conditions = make_conditions(None if weather == "random" else weather)
        self.process: Optional[WeatherProcess] = None       # how the day drifts; None = it does not
        self._set: Optional[Conditions] = None              # a fixed sky from set_weather, kept at resets
        self._squall_coupled = False                        # coupled only by trigger_squall, until the reset
        self._sea = {k: getattr(self.waves, k) for k in _SEA_SETTINGS if hasattr(self.waves, k)}
        self.rng: Optional[np.random.Generator] = None

    def reset(self, rng: np.random.Generator) -> None:
        """A new day, from the weather asked for and not from where the last one ended. Draws from ``rng`` for
        the wind, the sea and the current, in that order, whatever the weather."""
        self.rng = rng
        if self._squall_coupled:
            self.coupled = self._squall_coupled = False
        self.wind.reset(rng)
        for k, v in self._sea.items():
            setattr(self.waves, k, v)
        self.process = None
        if self.weather == "random":
            wrng = _stream(rng, RANDOM_DAY)
            self._draw(wrng)
            if "fetch" in self._sea and getattr(self.waves, "hs_in", None) is None:
                sea = sea_state_for(self.conditions.storminess, wrng)
                self.waves.fetch = sea["fetch"]
                if sea["swell_hs"] > 0 and self._sea.get("swell_hs", 0.0) == 0.0:
                    self.waves.swell_hs, self.waves.swell_tp = sea["swell_hs"], sea["swell_tp"]
                    self.waves.swell_direction = float(self.wind.base_direction) + math.pi + sea["swell_offset"]
        else:
            self.conditions = self._set or make_conditions(self.weather)
        self.waves.reset(rng, self.wind)
        if self.coupled:
            if self.process is None:
                self.process = WeatherProcess(self.conditions, _stream(rng, NAMED_DAY))
            self.waves.set_rain(self.conditions.rain)
            if self.conditions.storminess > 0.5 and hasattr(self.wind, "puff_a"):       # stormy air is gustier
                self.wind.puff_a = self.wind.puff_a * (1.0 + 0.35 * (self.conditions.storminess - 0.5))
        self.current.reset(rng, self.wind)

    def _draw(self, wrng) -> None:
        self.conditions = sample_conditions(wrng, wind_speed=float(getattr(self.wind, "base_speed", 5.0)))
        self.process = WeatherProcess(self.conditions, wrng)

    def advance(self, dt: float) -> None:
        """The physics step: the air and the water move."""
        self.wind.advance(dt)
        self.waves.advance(dt)
        self.current.advance(dt)

    def step(self, dt: float) -> None:
        """The control step: the sky changes; when coupled, rain falls on the sea and squalls bring gust fronts."""
        if self.process is None:
            return
        speed, source = float(getattr(self.wind, "base_speed", 0.0)), float(getattr(self.wind, "base_direction", 0.0))
        self.conditions = self.process.step(dt, (-speed * math.cos(source), -speed * math.sin(source)))
        if self.coupled:
            self.waves.set_rain(self.conditions.rain)
            if self.process.squall_just_started:
                self._gust_front(self.process.shower_peak, math.degrees(self.process.squall_shift_rad),
                                 self.process.shower_len)

    def _gust_front(self, peak: float, veer_deg: float, duration: float) -> None:
        """The cold air spreading out ahead of the rain. It runs at its own speed, 10 to 25 m/s, however light
        the wind it runs into, and reaches the middle of the course in the first part of the shower."""
        if hasattr(self.wind, "add_gust_front"):
            base = max(float(self.wind.base_speed), 0.5)
            speed = min(max(getattr(self.wind, "area_radius", 450.0) / (0.25 * duration), 10.0), 25.0)
            self.wind.add_gust_front(strength=0.45 * peak, veer_deg=veer_deg, speed_factor=max(speed / base, 0.9))

    def wind_at(self, x, y):
        """Air velocity (east, north) in m/s, with the gust and the shift of any shower overhead."""
        u, v = self.wind.velocity(x, y)
        if self.coupled and self.process is not None:
            gust, shift = self.process.wind_gust_factor, self.process.wind_shift_rad
            if gust != 1.0 or shift != 0.0:
                c, s = math.cos(shift), math.sin(shift)
                return (u * c - v * s) * gust, (u * s + v * c) * gust
        return u, v

    def set_wind_speed(self, speed: float) -> None:
        """Change the mean wind (m/s); the sea grows or shrinks to match."""
        self.wind.set_base_speed(speed)
        if hasattr(self.waves, "rescale_to_wind"):
            self.waves.rescale_to_wind(self.wind)

    def set_weather(self, weather, t: float = 0.0) -> None:
        """Change the sky: a preset name, :class:`Conditions` or None (fixed from then on), or ``"random"``
        (a new drifting day). ``t`` is the time in the episode, so that each change is a different day. The
        mean wind and the sea's size stay as they are. A fixed sky is kept at resets, unless the days are random."""
        self.process = None
        if weather == "random":
            self._draw(_stream(self.rng, int(t * 1000), RANDOM_DAY))
        else:
            self.conditions = self._set = make_conditions(weather)
        if self.coupled:
            self.waves.set_rain(self.conditions.rain)

    def trigger_squall(self, duration: float = 120.0, peak: float = 0.85, shift_deg: float = 15.0, t: float = 0.0) -> None:
        """Send a squall through now: dark cloud, rain, a gust front, stronger wind and a shift. Couples the
        day until the next reset."""
        if not self.coupled:
            self.coupled = self._squall_coupled = True
        if self.process is None:
            self.process = WeatherProcess(self.conditions, _stream(self.rng, int(t * 1000), SQUALL))
        self.process.trigger_squall(duration=duration, peak=peak, shift_deg=shift_deg)
        self._gust_front(peak, shift_deg, self.process.shower_len)
