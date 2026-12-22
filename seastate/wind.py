"""Pluggable wind models.

Every model implements the :class:`WindModel` interface:

* ``reset(rng)``        - start a new episode (randomise whatever the model randomises)
* ``advance(dt)``       - move the model forward in time
* ``velocity(x, y)``    - true wind velocity (u, v) in m/s at world positions x, y (numpy arrays
                          or floats). (u, v) is where the air is *going*; x = east, y = north.
* ``set_base_speed(v)``  - change the mean wind speed mid-run (e.g. keys 1-9 in keyboard play)
* ``base_direction``    - mean direction the wind blows FROM (radians, math convention), used to
                          lay out the course. ``base_speed`` is the mean speed in m/s.

Backends:

* ``analytical`` - procedural: oscillating shifts + drifting puffs/lulls (default)
* ``cfd``        - gridded, time-varying fields from a file (e.g. exported CFD output)
* ``neural``     - any callable ``f(x, y, t) -> (u, v)``, e.g. a trained neural surrogate
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

from .cfd_wind import (
    convert_cfd_to_npz as convert_cfd_to_npz,
    load_cfd_grid as load_cfd_grid,
    validate_grid_wind_npz as validate_grid_wind_npz,
)


def wind_profile_factor(z, z_ref: float = 10.0, z0: float = 0.001):
    """Marine logarithmic boundary-layer wind speed factor at height ``z`` (m) relative to ``z_ref``
    (default 10 m, open-water roughness ``z0 = 1e-3`` m; sailrl#31)."""
    z_arr = np.maximum(np.asarray(z, dtype=float), 2.0 * z0)
    return np.log(z_arr / z0) / math.log(max(z_ref, 2.0 * z0) / z0)


class WindModel:
    base_direction: float = math.pi / 2  # wind FROM the north
    base_speed: float = 5.0
    z_ref: float = 10.0
    z0: float = 0.001
    twist_deg_per_10m: float = 0.0

    def __init__(self) -> None:
        self.t = 0.0

    def reset(self, rng: np.random.Generator) -> None:
        self.t = 0.0

    def advance(self, dt: float) -> None:
        self.t += dt

    def velocity(self, x, y):  # pragma: no cover - interface
        raise NotImplementedError

    def velocity_at_height(self, x, y, z, z_ref: Optional[float] = None, z0: Optional[float] = None,
                           twist_deg_per_10m: Optional[float] = None):
        """Wind velocity (u, v) at altitude ``z`` (m), applying the logarithmic marine boundary-layer
        speed gradient and optional directional twist with height (sailrl#31)."""
        u, v = self.velocity(x, y)
        zr = self.z_ref if z_ref is None else float(z_ref)
        r0 = self.z0 if z0 is None else float(z0)
        tw = self.twist_deg_per_10m if twist_deg_per_10m is None else float(twist_deg_per_10m)
        fac = wind_profile_factor(z, z_ref=zr, z0=r0)
        u = np.asarray(u, dtype=float) * fac
        v = np.asarray(v, dtype=float) * fac
        if tw != 0.0:
            ang = math.radians(tw) * (np.asarray(z, dtype=float) - zr) / 10.0
            ca, sa = np.cos(ang), np.sin(ang)
            u, v = u * ca - v * sa, u * sa + v * ca
        return u, v

    def speed(self, x, y):
        u, v = self.velocity(x, y)
        return np.hypot(u, v)

    def set_base_speed(self, speed: float) -> None:
        """Change the mean wind speed (m/s) from now on, keeping the direction and the pattern of
        puffs and shifts (they scale with the mean)."""
        self.base_speed = float(speed)


def _from_dir_to_vec(from_dir, speed):
    """Wind blowing FROM ``from_dir`` moves the air towards ``from_dir + pi``."""
    return -speed * np.cos(from_dir), -speed * np.sin(from_dir)


# ---------------------------------------------------------------------------------------
class AnalyticalWind(WindModel):
    """Procedural wind: a mean breeze with slow oscillating shifts plus Gaussian puffs and lulls
    that drift downwind and get recycled upwind of the course."""

    def __init__(
        self,
        speed_range=(3.0, 8.0),
        direction_jitter_deg: float = 10.0,
        shift_amplitude_deg: float = 8.0,
        shift_period_s=(120.0, 300.0),
        persistent_shift_deg_per_min: float = 0.0,
        persistent_shift_cap_deg: float = 35.0,
        geo_shift_deg: float = 0.0,
        geo_shift_span: float = 300.0,
        n_puffs: int = 14,
        puff_radius=(30.0, 90.0),
        puff_strength=(-0.3, 0.4),
        puff_veer_deg: float = 6.0,
        n_fronts: int = 0,
        front_width: float = 45.0,
        front_strength: float = 0.45,
        front_veer_deg: float = 12.0,
        front_speed_factor: float = 0.85,
        twist_deg_per_10m: float = 0.0,
        area_radius: float = 450.0,
        center=(0.0, 200.0),
    ) -> None:
        super().__init__()
        self.speed_range = speed_range
        self.direction_jitter = math.radians(direction_jitter_deg)
        self.shift_amplitude = math.radians(shift_amplitude_deg)
        self.shift_period_range = shift_period_s
        self.persistent_shift_rate = math.radians(persistent_shift_deg_per_min) / 60.0
        self.persistent_shift_cap = math.radians(abs(persistent_shift_cap_deg))
        self.geo_shift = math.radians(geo_shift_deg)
        self.geo_shift_span = float(geo_shift_span)
        self.n_puffs = n_puffs
        self.puff_radius = puff_radius
        self.puff_strength = puff_strength
        self.puff_veer = math.radians(puff_veer_deg)
        self.n_fronts = int(n_fronts)
        self.front_width = float(front_width)
        self.front_strength = float(front_strength)
        self.front_veer = math.radians(front_veer_deg)
        self.front_speed_factor = float(front_speed_factor)
        self.twist_deg_per_10m = float(twist_deg_per_10m)
        self.area_radius = area_radius
        self.center = np.array(center, dtype=float)
        self.rng = np.random.default_rng(0)
        self.reset(self.rng)

    def reset(self, rng: np.random.Generator) -> None:
        super().reset(rng)
        self.rng = rng
        self.base_speed = float(rng.uniform(*self.speed_range))
        self.base_direction = math.pi / 2 + float(rng.uniform(-1, 1)) * self.direction_jitter
        self.shift_period = float(rng.uniform(*self.shift_period_range))
        self.shift_phase = float(rng.uniform(0, 2 * math.pi))
        n = self.n_puffs
        self.puff_xy = np.zeros((n, 2))
        self.puff_r = np.zeros(n)
        self.puff_a = np.zeros(n)
        self.puff_veer_k = np.zeros(n)
        self.puff_speed = np.zeros(n)
        for i in range(n):
            self._spawn(i, anywhere=True)
        # gust fronts (sailrl#31): linear cats-paw bands marching downwind across the course
        self.fronts: list[dict] = []
        for _ in range(self.n_fronts):
            self._spawn_front(anywhere=True)

    def _downwind(self):
        d = self.base_direction + math.pi
        return np.array([math.cos(d), math.sin(d)])

    def _spawn_front(self, anywhere: bool = False) -> dict:
        rng = self.rng
        R = self.area_radius
        tilt = math.radians(float(rng.uniform(-20.0, 20.0)))
        d = self.base_direction + math.pi + tilt
        normal = np.array([math.cos(d), math.sin(d)])
        along = float(rng.uniform(-R, R)) if anywhere else -R - float(rng.uniform(40.0, 180.0))
        front = dict(
            normal=normal,
            pos=along,
            width=self.front_width * float(rng.uniform(0.75, 1.25)),
            strength=self.front_strength * float(rng.uniform(0.75, 1.25)),
            veer=self.front_veer * float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.6, 1.2)),
            speed_factor=self.front_speed_factor,
            recycle=True,
        )
        self.fronts.append(front)
        return front

    def add_gust_front(self, along: Optional[float] = None, width: float = 55.0,
                       strength: float = 0.5, veer_deg: float = 15.0,
                       speed_factor: float = 0.9, recycle: bool = False) -> dict:
        """Inject a linear gust front upwind of the course (e.g. from an approaching squall; sailrl#31/#32)."""
        d = self.base_direction + math.pi
        front = dict(
            normal=np.array([math.cos(d), math.sin(d)]),
            pos=-self.area_radius if along is None else float(along),
            width=float(width),
            strength=float(strength),
            veer=math.radians(veer_deg),
            speed_factor=float(speed_factor),
            recycle=bool(recycle),
        )
        self.fronts.append(front)
        return front

    def _spawn(self, i: int, anywhere: bool) -> None:
        rng = self.rng
        R = self.area_radius
        dw = self._downwind()
        cross = np.array([-dw[1], dw[0]])
        along = rng.uniform(-R, R) if anywhere else -R - rng.uniform(0, 100)
        self.puff_xy[i] = self.center + along * dw + rng.uniform(-R, R) * cross
        self.puff_r[i] = rng.uniform(*self.puff_radius)
        self.puff_a[i] = rng.uniform(*self.puff_strength)
        self.puff_veer_k[i] = rng.uniform(-1, 1)
        self.puff_speed[i] = rng.uniform(0.5, 0.8)

    def current_direction(self) -> float:
        osc = self.shift_amplitude * math.sin(2 * math.pi * self.t / self.shift_period + self.shift_phase)
        pers = 0.0
        if self.persistent_shift_rate != 0.0:
            pers = max(-self.persistent_shift_cap, min(self.persistent_shift_cap, self.persistent_shift_rate * self.t))
        return self.base_direction + osc + pers

    def advance(self, dt: float) -> None:
        super().advance(dt)
        dw = self._downwind()
        self.puff_xy += (self.puff_speed * self.base_speed * dt)[:, None] * dw[None, :]
        along = (self.puff_xy - self.center) @ dw
        for i in np.nonzero(along > self.area_radius + 100)[0]:
            self._spawn(int(i), anywhere=False)
        keep = []
        for f in self.fronts:
            f["pos"] += f["speed_factor"] * self.base_speed * dt
            if f["pos"] > self.area_radius + 150.0:
                if f["recycle"]:
                    f["pos"] = -self.area_radius - float(self.rng.uniform(40.0, 180.0))
                    keep.append(f)
            else:
                keep.append(f)
        self.fronts = keep

    def velocity(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        dx = x[..., None] - self.puff_xy[:, 0]
        dy = y[..., None] - self.puff_xy[:, 1]
        g = np.exp(-(dx * dx + dy * dy) / (2 * self.puff_r**2))
        speed_mod = (g * self.puff_a).sum(-1)
        dir_mod = (g * self.puff_veer_k).sum(-1) * self.puff_veer
        if self.geo_shift != 0.0:
            dw = self._downwind()
            cross = np.array([-dw[1], dw[0]])
            c_coord = (x - self.center[0]) * cross[0] + (y - self.center[1]) * cross[1]
            dir_mod = dir_mod + self.geo_shift * np.tanh(c_coord / max(self.geo_shift_span, 1.0))
        for f in self.fronts:
            n = f["normal"]
            dist = (x - self.center[0]) * n[0] + (y - self.center[1]) * n[1] - f["pos"]
            band = np.exp(-0.5 * (dist / max(f["width"], 1.0)) ** 2)
            speed_mod = speed_mod + f["strength"] * band
            dir_mod = dir_mod + f["veer"] * band
        speed = np.maximum(self.base_speed * (1.0 + speed_mod), 0.3)
        direction = self.current_direction() + dir_mod
        return _from_dir_to_vec(direction, speed)


# ---------------------------------------------------------------------------------------
class GridWind(WindModel):
    """Wind from gridded, time-varying fields, e.g. exported from a CFD run.

    The file is an ``.npz`` with:
        x  (nx,)          grid x coordinates in metres (east), increasing
        y  (ny,)          grid y coordinates in metres (north), increasing
        t  (nt,)          snapshot times in seconds, increasing (nt may be 1 for steady fields)
        u  (nt, ny, nx)   east component of wind velocity, m/s
        v  (nt, ny, nx)   north component of wind velocity, m/s

    Space is bilinearly interpolated, time linearly, and time loops after the last snapshot.
    Outside the grid the nearest edge value is used. ``scale`` multiplies the speed, and
    ``random_start`` begins each episode at a random time in the record.
    """

    def __init__(self, path: Optional[str] = None, data: Optional[dict] = None, scale: float = 1.0,
                 random_start: bool = True, offset=(0.0, 0.0)) -> None:
        super().__init__()
        if data is None:
            if path is None:
                raise ValueError("GridWind needs a path to an .npz file or a data dict")
            data = dict(np.load(path))
        self.gx = np.asarray(data["x"], dtype=float)
        self.gy = np.asarray(data["y"], dtype=float)
        self.gt = np.atleast_1d(np.asarray(data["t"], dtype=float))
        self.gu = np.asarray(data["u"], dtype=float).reshape(len(self.gt), len(self.gy), len(self.gx))
        self.gv = np.asarray(data["v"], dtype=float).reshape(len(self.gt), len(self.gy), len(self.gx))
        self.scale = scale
        self.random_start = random_start
        self.offset = np.asarray(offset, dtype=float)
        self.t0 = 0.0
        mu, mv = self.gu.mean(), self.gv.mean()
        self.base_speed = float(np.hypot(mu, mv)) * scale
        self.base_direction = math.atan2(-mv, -mu)

    @classmethod
    def from_cfd(
        cls,
        src,
        *,
        scale: float = 1.0,
        random_start: bool = True,
        offset=(0.0, 0.0),
        **convert_kwargs,
    ) -> "GridWind":
        """Build a :class:`GridWind` directly from CFD outputs (OpenFOAM ``postProcessing``,
        legacy ASCII VTK, CSV/TSV/raw tables, or ``.npz``/``.h5`` snapshots)."""
        data = load_cfd_grid(src, **convert_kwargs)
        return cls(data=data, scale=scale, random_start=random_start, offset=offset)

    def reset(self, rng: np.random.Generator) -> None:
        super().reset(rng)
        span = self.gt[-1] - self.gt[0]
        self.t0 = float(rng.uniform(0, span)) if (self.random_start and span > 0) else 0.0

    def _time_weights(self):
        if len(self.gt) == 1:
            return 0, 0, 0.0
        span = self.gt[-1] - self.gt[0]
        t = self.gt[0] + (self.t + self.t0) % span
        i = int(np.clip(np.searchsorted(self.gt, t) - 1, 0, len(self.gt) - 2))
        w = (t - self.gt[i]) / (self.gt[i + 1] - self.gt[i])
        return i, i + 1, float(w)

    def _interp(self, field, x, y):
        fx = np.interp(x, self.gx, np.arange(len(self.gx)))
        fy = np.interp(y, self.gy, np.arange(len(self.gy)))
        i0 = np.clip(np.floor(fx).astype(int), 0, len(self.gx) - 2)
        j0 = np.clip(np.floor(fy).astype(int), 0, len(self.gy) - 2)
        wx = fx - i0
        wy = fy - j0
        f00 = field[j0, i0]
        f01 = field[j0, i0 + 1]
        f10 = field[j0 + 1, i0]
        f11 = field[j0 + 1, i0 + 1]
        return (f00 * (1 - wx) + f01 * wx) * (1 - wy) + (f10 * (1 - wx) + f11 * wx) * wy

    def velocity(self, x, y):
        x = np.asarray(x, dtype=float) - self.offset[0]
        y = np.asarray(y, dtype=float) - self.offset[1]
        a, b, w = self._time_weights()
        u = self._interp(self.gu[a], x, y) * (1 - w) + self._interp(self.gu[b], x, y) * w
        v = self._interp(self.gv[a], x, y) * (1 - w) + self._interp(self.gv[b], x, y) * w
        return u * self.scale, v * self.scale

    def set_base_speed(self, speed: float) -> None:
        if self.base_speed > 0:
            self.scale *= float(speed) / self.base_speed
        self.base_speed = float(speed)


def export_grid(model: WindModel, path: str, x, y, t, rng=None) -> None:
    """Sample any wind model onto a grid and save it in the format :class:`GridWind` reads.
    Useful for testing the pipeline or as a template for converting CFD output."""
    rng = rng or np.random.default_rng(0)
    model.reset(rng)
    X, Y = np.meshgrid(x, y)
    us, vs = [], []
    last = 0.0
    for ti in t:
        model.advance(ti - last)
        last = ti
        u, v = model.velocity(X, Y)
        us.append(u)
        vs.append(v)
    np.savez_compressed(path, x=np.asarray(x), y=np.asarray(y), t=np.asarray(t), u=np.array(us), v=np.array(vs))


# ---------------------------------------------------------------------------------------
class NeuralWind(WindModel):
    """Wind from a learned model (or any function).

    ``fn(x, y, t, context) -> (u, v)`` must accept numpy arrays of positions and a scalar time and
    return arrays of the same shape. ``context`` is a dict the model can use for per-episode
    conditioning (e.g. a sampled latent or boundary condition); ``context_sampler(rng)`` creates
    it at each reset. Wrap a PyTorch/JAX model in such a function; nothing here depends on a
    framework.
    """

    def __init__(self, fn: Callable, base_direction: float = math.pi / 2, base_speed: float = 5.0,
                 context_sampler: Optional[Callable] = None) -> None:
        super().__init__()
        self.fn = fn
        self.base_direction = base_direction
        self.base_speed = base_speed
        self.context_sampler = context_sampler
        self.context: dict = {}

    def reset(self, rng: np.random.Generator) -> None:
        super().reset(rng)
        self.context = self.context_sampler(rng) if self.context_sampler else {}
        self.base_direction = self.context.get("base_direction", self.base_direction)
        self.base_speed = self.context.get("base_speed", self.base_speed)

    def set_base_speed(self, speed: float) -> None:
        """Stored in ``context["base_speed"]``; whether the model uses it is up to the model."""
        self.base_speed = float(speed)
        self.context["base_speed"] = self.base_speed

    def velocity(self, x, y):
        u, v = self.fn(np.asarray(x, dtype=float), np.asarray(y, dtype=float), self.t, self.context)
        return np.asarray(u, dtype=float), np.asarray(v, dtype=float)


WIND_MODELS = {"analytical": AnalyticalWind, "cfd": GridWind, "neural": NeuralWind}


def boat_sail_height(boat) -> float:
    """Tallest sail head height (m) of an upright boat, or 0.0 if capsized / unrigged (sailrl#30)."""
    if getattr(boat, "capsized", False):
        return 0.0
    geom = getattr(boat, "geometry", None)
    sails = getattr(geom, "sails", ()) if geom is not None else ()
    if not sails:
        return 0.0
    return float(max(float(s.head[1]) for s in sails))


def apply_wind_shadow(boats, winds, strength: float = 1.0) -> tuple[list[tuple[float, float]], np.ndarray]:
    """Perturb each boat's wind velocity by the leeward wind shadow / dirty-air wake of other
    upright sailing boats (sailrl#30). Works on top of any :class:`WindModel` backend.

    Returns ``(perturbed_winds, factors)`` where ``factors[i]`` in ``[0.45, 1.0]`` is the net
    speed multiplier at boat ``i`` (1.0 = clean air, < 1.0 = in another boat's shadow).
    """
    n = len(boats)
    factors = np.ones(n, dtype=float)
    if strength <= 0.0 or n <= 1:
        return list(winds), factors
    heights = [boat_sail_height(b) for b in boats]
    xs = [float(b.state.x) for b in boats]
    ys = [float(b.state.y) for b in boats]
    out = []
    for i in range(n):
        ui, vi = float(winds[i][0]), float(winds[i][1])
        fac = 1.0
        veer = 0.0
        for k in range(n):
            if k == i or heights[k] <= 0.0:
                continue
            H = heights[k]
            uk, vk = float(winds[k][0]), float(winds[k][1])
            sp = math.hypot(uk, vk)
            if sp < 0.3:
                continue
            dwx, dwy = uk / sp, vk / sp  # downwind unit vector
            cwx, cwy = -dwy, dwx         # crosswind unit vector
            rx, ry = xs[i] - xs[k], ys[i] - ys[k]
            d = rx * dwx + ry * dwy
            if d <= 0.5 or d >= 7.0 * H:
                continue
            c = rx * cwx + ry * cwy
            sigma = 0.35 * H + 0.14 * d
            w = math.exp(-d / (2.5 * H)) * math.exp(-0.5 * (c / sigma) ** 2)
            if w < 1e-4:
                continue
            fac *= 1.0 - min(0.45, 0.40 * strength * w)
            veer += math.radians(5.0) * strength * w * math.tanh(c / sigma)
        fac = max(0.45, fac)
        factors[i] = fac
        if fac < 1.0 or veer != 0.0:
            ca, sa = math.cos(veer), math.sin(veer)
            ui, vi = (ui * ca - vi * sa) * fac, (ui * sa + vi * ca) * fac
        out.append((ui, vi))
    return out, factors


def make_wind(spec="analytical", **kwargs) -> WindModel:
    """Build a wind model from a name (``analytical`` / ``cfd`` / ``neural``) or pass one through."""
    if isinstance(spec, WindModel):
        return spec
    if spec not in WIND_MODELS:
        raise ValueError(f"unknown wind model {spec!r}; choose from {list(WIND_MODELS)}")
    return WIND_MODELS[spec](**kwargs)
