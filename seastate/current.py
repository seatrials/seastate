"""Pluggable water current / tide models (sailrl#23).

A current adds a horizontal drift velocity ``(u, v)`` (m/s, east and north — where the water flows
TOWARDS) to the water under each boat (superposed with any wave orbital velocity in ``SeaSample``).
Boats already integrate hydrodynamic forces in the water-relative frame, so uniform currents obey
exact Galilean invariance while spatially varying or reversing tidal streams create real tactical
decisions (lee-bowing, channel relief, start-line drift).

Interface (every model):

* ``reset(rng, wind=None)``  - new episode; ``NoCurrent`` consumes no rng draws
* ``advance(dt)``            - move time forward (``t`` is the current time)
* ``velocity(x, y)``         - ``(u, v)`` at positions ``x, y`` (floats or numpy arrays), m/s

Backends:

* ``none``      - still water (default)
* ``uniform``   - steady, spatially uniform stream (fixed or randomised speed / direction)
* ``tidal``     - sinusoidally reversing tidal stream with optional cross-stream shear
* ``callable``  - any ``fn(x, y, t, context) -> (u, v)``
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np


class CurrentModel:
    """Base interface for water current / tide models."""

    def __init__(self) -> None:
        self.t: float = 0.0

    def reset(self, rng: np.random.Generator, wind=None) -> None:
        self.t = 0.0

    def advance(self, dt: float) -> None:
        self.t += dt

    def velocity(self, x, y) -> tuple[np.ndarray, np.ndarray]:  # pragma: no cover - interface
        raise NotImplementedError

    def speed(self, x, y) -> np.ndarray:
        u, v = self.velocity(x, y)
        return np.hypot(u, v)


class NoCurrent(CurrentModel):
    """Still water (zero current)."""

    def velocity(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        shape = np.broadcast(np.asarray(x, dtype=float), np.asarray(y, dtype=float)).shape
        return np.zeros(shape, dtype=float), np.zeros(shape, dtype=float)


class UniformCurrent(CurrentModel):
    """Steady, spatially uniform current.

    speed        fixed speed in m/s (overrides ``speed_range`` when given)
    speed_range  (lo, hi) m/s drawn uniformly at each reset when ``speed`` is None
    direction    direction the water flows TOWARDS (rad, CCW from +x); None = random at reset
    """

    def __init__(
        self,
        speed: Optional[float] = None,
        speed_range: tuple[float, float] = (0.25, 0.75),
        direction: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.speed_in = speed
        self.speed_range = speed_range
        self.direction_in = direction
        self.cur_speed: float = float(speed) if speed is not None else float(0.5 * sum(speed_range))
        self.cur_direction: float = float(direction) if direction is not None else 0.0

    def reset(self, rng: np.random.Generator, wind=None) -> None:
        super().reset(rng, wind)
        self.cur_speed = float(self.speed_in) if self.speed_in is not None else float(rng.uniform(*self.speed_range))
        self.cur_direction = (
            float(self.direction_in) if self.direction_in is not None else float(rng.uniform(-math.pi, math.pi))
        )

    def velocity(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        shape = np.broadcast(np.asarray(x, dtype=float), np.asarray(y, dtype=float)).shape
        ux = self.cur_speed * math.cos(self.cur_direction)
        vy = self.cur_speed * math.sin(self.cur_direction)
        return np.full(shape, ux, dtype=float), np.full(shape, vy, dtype=float)


class TidalCurrent(CurrentModel):
    """Sinusoidally reversing tidal stream with optional cross-stream shear.

    Stream speed along ``direction`` is ``max_speed * sin(2 * pi * (t / period) + phase)``
    modulated across the stream (coordinate ``s_perp`` perpendicular to ``direction``, + to port)
    by ``max(0, 1 + shear * s_perp)`` (e.g., ``shear = 0.002`` strengthens the stream by 20 %
    per 100 m towards port / deeper water, modelling channel relief).

    max_speed  peak flood/ebb speed (m/s)
    direction  flood direction (rad, CCW from +x; None = random at reset)
    period     tidal period in seconds (default 12.42 h = 44712 s, M2 semidiurnal tide)
    phase      initial phase in radians (None = random at reset; 0 = slack turning to flood,
               pi/2 = max flood, -pi/2 = max ebb)
    shear      fractional speed change per metre perpendicular to ``direction`` (default 0)
    """

    def __init__(
        self,
        max_speed: float = 0.75,
        direction: Optional[float] = None,
        period: float = 12.42 * 3600.0,
        phase: Optional[float] = None,
        shear: float = 0.0,
    ) -> None:
        super().__init__()
        self.max_speed = float(max_speed)
        self.direction_in = direction
        self.period = float(period)
        self.phase_in = phase
        self.shear = float(shear)
        self.cur_direction: float = float(direction) if direction is not None else 0.0
        self.cur_phase: float = float(phase) if phase is not None else math.pi / 2.0

    def reset(self, rng: np.random.Generator, wind=None) -> None:
        super().reset(rng, wind)
        self.cur_direction = (
            float(self.direction_in) if self.direction_in is not None else float(rng.uniform(-math.pi, math.pi))
        )
        self.cur_phase = float(self.phase_in) if self.phase_in is not None else float(rng.uniform(0.0, 2.0 * math.pi))

    def velocity(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        c, s = math.cos(self.cur_direction), math.sin(self.cur_direction)
        base = self.max_speed * math.sin(2.0 * math.pi * self.t / self.period + self.cur_phase)
        if self.shear != 0.0:
            s_perp = -s * xa + c * ya
            mod = np.maximum(0.0, 1.0 + self.shear * s_perp)
            sp = base * mod
        else:
            sp = np.full(xa.shape, base, dtype=float)
        return sp * c, sp * s


class CallableCurrent(CurrentModel):
    """Current from any user-supplied callable ``fn(x, y, t, context) -> (u, v)``."""

    def __init__(self, fn: Callable, context_sampler: Optional[Callable] = None) -> None:
        super().__init__()
        self.fn = fn
        self.context_sampler = context_sampler
        self.context: dict = {}

    def reset(self, rng: np.random.Generator, wind=None) -> None:
        super().reset(rng, wind)
        self.context = self.context_sampler(rng) if self.context_sampler else {}

    def velocity(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        u, v = self.fn(np.asarray(x, dtype=float), np.asarray(y, dtype=float), self.t, self.context)
        return np.asarray(u, dtype=float), np.asarray(v, dtype=float)


CURRENT_MODELS = {
    "none": NoCurrent,
    "uniform": UniformCurrent,
    "tidal": TidalCurrent,
    "callable": CallableCurrent,
}


def make_current(spec=None, **kwargs) -> CurrentModel:
    """Build a current model from a name (``none`` / ``uniform`` / ``tidal`` / ``callable``) or pass one through."""
    if isinstance(spec, CurrentModel):
        return spec
    if spec is None:
        return NoCurrent()
    if callable(spec):
        return CallableCurrent(spec, **kwargs)
    if spec not in CURRENT_MODELS:
        raise ValueError(f"unknown current model {spec!r}; choose from {list(CURRENT_MODELS)}")
    return CURRENT_MODELS[spec](**kwargs)
