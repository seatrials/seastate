"""Pluggable sea-state (wave) models.

Waves matter for more than looks: a boat on the face of a wave is pushed downhill by gravity
and carried by the water's orbital motion, which is how dinghies (and keelboats downwind)
surf. Physics, the first-person camera and the cinematic renderer should all read the same sea
through this interface so what you see is what pushes the boat.

Interface (every model):

* ``reset(rng, wind=None)``  - new episode; may size the sea from the wind model
* ``advance(dt)``            - move time forward (``t`` is the current time)
* ``sample(x, y)``           - :class:`SeaSample` at positions x, y (floats or numpy arrays):
                               elevation, surface slope, surface orbital velocity, vertical velocity
* ``elevation(x, y)``        - just the surface height (cheap path for renderers)
* ``significant_height``     - Hs in metres; ``peak_period`` Tp in seconds; ``components`` exposes the
                               wave components (for GPU shaders that want to evaluate the same sea)

Backends:

* ``flat``      - no waves
* ``spectral``  - linear (Airy) superposition of many components drawn from a JONSWAP spectrum with
                  directional spreading: a wind sea sized from the wind (or given Hs/Tp), plus an
                  optional swell from another direction. Deep water. Deterministic for a seed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

G = 9.81
MAX_STEEPNESS = 1.0 / 15.0  # Hs over the peak wavelength: steeper seas break (DNV-RP-C205, Tp <= 8 s)


@dataclass
class SeaSample:
    eta: np.ndarray  # surface elevation (m, + up)
    slope_x: np.ndarray  # d(eta)/dx
    slope_y: np.ndarray  # d(eta)/dy
    u: np.ndarray  # horizontal orbital velocity at the surface, east (m/s)
    v: np.ndarray  # north (m/s)
    w: np.ndarray  # vertical velocity of the surface (m/s)


@dataclass
class WaveComponents:
    """Linear wave components: eta = sum a cos(kx x + ky y - omega t + phase)."""

    amplitude: np.ndarray
    kx: np.ndarray
    ky: np.ndarray
    omega: np.ndarray
    phase: np.ndarray

    @property
    def k(self) -> np.ndarray:
        return np.hypot(self.kx, self.ky)

    @property
    def phase_speed(self) -> np.ndarray:
        return self.omega / np.maximum(self.k, 1e-9)


class WaveModel:
    significant_height: float = 0.0
    peak_period: float = 0.0

    def __init__(self) -> None:
        self.t = 0.0

    def reset(self, rng: np.random.Generator, wind=None) -> None:
        self.t = 0.0

    def advance(self, dt: float) -> None:
        self.t += dt

    def sample(self, x, y) -> SeaSample:  # pragma: no cover - interface
        raise NotImplementedError

    def elevation(self, x, y):
        return self.sample(x, y).eta

    def set_rain(self, rain: float) -> None:
        """Couple rainfall intensity (0..1) into short-wave damping (sailrl#32)."""

    def breaking_mask(self, x, y, wind_speed: float = 0.0):
        """Whitecap / breaking-wave intensity (0..1) at (x, y) (sailrl#32)."""
        return np.zeros(np.broadcast(np.asarray(x, dtype=float), np.asarray(y, dtype=float)).shape)

    @property
    def components(self) -> Optional[WaveComponents]:
        return None


def whitecap_coverage(wind_speed: float) -> float:
    """Empirical open-water whitecap area fraction for the wind at 10 m (Monahan & O'Muircheartaigh 1980;
    sailrl#32): 0.2 % at 12 kn (6 m/s), 1 % at 20 kn, 4 % at 30 kn."""
    return float(min(0.25, 2.95e-6 * max(0.0, float(wind_speed)) ** 3.52))


def whitecap_intensity(wind_speed: float) -> float:
    """Normalized whitecap / breaking-sea intensity in [0, 1] for renderers and diagnostics (sailrl#32)."""
    if wind_speed <= 6.0:
        return 0.0
    t = min(1.0, (float(wind_speed) - 6.0) / 9.0)  # 0 at ~12 kn, ~0.2 at 15 kn, 1.0 at ~29 kn
    return float(t * t * (3.0 - 2.0 * t))


class FlatSea(WaveModel):
    def sample(self, x, y) -> SeaSample:
        z = np.zeros(np.broadcast(np.asarray(x, dtype=float), np.asarray(y, dtype=float)).shape)
        return SeaSample(z, z, z, z, z, z)

    def elevation(self, x, y):
        return np.zeros(np.broadcast(np.asarray(x, dtype=float), np.asarray(y, dtype=float)).shape)


def jonswap(omega: np.ndarray, hs: float, tp: float, gamma: float = 3.3) -> np.ndarray:
    """JONSWAP spectral density S(omega) (m^2 s), normalised so that 4 sqrt(m0) = hs."""
    wp = 2 * math.pi / tp
    sigma = np.where(omega <= wp, 0.07, 0.09)
    r = np.exp(-((omega - wp) ** 2) / (2 * sigma**2 * wp**2))
    s = (G**2 / np.maximum(omega, 1e-9) ** 5) * np.exp(-1.25 * (wp / np.maximum(omega, 1e-9)) ** 4) * gamma**r
    m0 = np.trapezoid(s, omega)
    return s * (hs / 4.0) ** 2 / max(m0, 1e-12)


def wind_sea(wind_speed: float, fetch: float = 20000.0) -> tuple[float, float]:
    """Fetch-limited wind sea (JONSWAP growth laws, capped at fully developed).

    Returns (Hs, Tp). With the default 20 km of fetch: 6 m/s of wind gives ~0.43 m / 3.1 s waves
    travelling at ~4.8 m/s, 8 m/s gives ~0.58 m / 3.4 s at ~5.3 m/s, close to a dinghy's downwind
    speed, so waves can be caught and surfed. 5 km of fetch gives short chop; 100 km builds open-water
    seas (8 m/s: ~1.3 m / 5.8 s)."""
    u = max(wind_speed, 0.5)
    hs = 0.0016 * math.sqrt(G * fetch / u**2) * u**2 / G
    fp = 3.5 * (G / u) * (G * fetch / u**2) ** (-1 / 3)  # peak frequency, Hz
    tp = 1.0 / fp
    hs_fd, tp_fd = 0.21 * u**2 / G, 7.14 * u / G  # fully developed (Pierson-Moskowitz)
    return min(hs, hs_fd), min(tp, tp_fd)


class SpectralSea(WaveModel):
    """Random-phase linear sea from a JONSWAP spectrum with cos^2s directional spreading.

    hs, tp          wind-sea height/period; None -> sized from the wind model at reset
    fetch           fetch (m) used when sizing from the wind
    direction       direction the waves travel TOWARDS (rad); None -> with the mean wind
    spread_s        directional spreading exponent (higher = more long-crested)
    swell_hs/tp/direction   optional swell (narrow-banded, long-crested)
    n_freq, n_dir   number of frequency and direction bins (components = n_freq * n_dir + swell)
    """

    def __init__(
        self,
        hs: Optional[float] = None,
        tp: Optional[float] = None,
        fetch: float = 20000.0,
        direction: Optional[float] = None,
        gamma: float = 3.3,
        spread_s: float = 8.0,
        swell_hs: float = 0.0,
        swell_tp: float = 9.0,
        swell_direction: Optional[float] = None,
        n_freq: int = 24,
        n_dir: int = 5,
    ) -> None:
        super().__init__()
        self.hs_in, self.tp_in, self.fetch = hs, tp, fetch
        self.direction_in = direction
        self.gamma, self.spread_s = gamma, spread_s
        self.swell_hs, self.swell_tp, self.swell_direction = swell_hs, swell_tp, swell_direction
        self.n_freq, self.n_dir = n_freq, n_dir
        self._comp: Optional[WaveComponents] = None
        self._base_amp: Optional[np.ndarray] = None
        self._rain: float = 0.0
        self.reset(np.random.default_rng(0))

    def reset(self, rng: np.random.Generator, wind=None) -> None:
        super().reset(rng, wind)
        speed = getattr(wind, "base_speed", 5.0)
        hs, tp = wind_sea(speed, self.fetch)
        hs = self.hs_in if self.hs_in is not None else hs
        tp = self.tp_in if self.tp_in is not None else tp
        if self.direction_in is not None:
            mean_dir = self.direction_in
        elif wind is not None:
            mean_dir = wind.base_direction + math.pi  # waves run downwind
        else:
            mean_dir = -math.pi / 2
        self.significant_height, self.peak_period, self.mean_direction = hs, tp, mean_dir

        amps, kxs, kys, oms = [], [], [], []
        if hs > 0:
            wp = 2 * math.pi / tp
            edges = np.linspace(0.6 * wp, 3.0 * wp, self.n_freq + 1)
            om = 0.5 * (edges[:-1] + edges[1:]) + rng.uniform(-0.5, 0.5, self.n_freq) * np.diff(edges)
            fine = np.linspace(0.3 * wp, 4.0 * wp, 2000)
            S = np.interp(om, fine, jonswap(fine, hs, tp, self.gamma))
            dirs = np.linspace(-math.pi / 2, math.pi / 2, self.n_dir + 2)[1:-1]
            D = np.cos(dirs) ** (2 * self.spread_s)
            D = D / D.sum()
            for i in range(self.n_freq):
                var = S[i] * np.diff(edges)[i]
                k = om[i] ** 2 / G
                for j in range(self.n_dir):
                    th = mean_dir + dirs[j] + rng.uniform(-0.5, 0.5) * (dirs[1] - dirs[0] if self.n_dir > 1 else 0)
                    amps.append(math.sqrt(2 * var * D[j]))
                    kxs.append(k * math.cos(th))
                    kys.append(k * math.sin(th))
                    oms.append(om[i])
        if self.swell_hs > 0:
            sd = self.swell_direction if self.swell_direction is not None else mean_dir + 0.6
            wps = 2 * math.pi / self.swell_tp
            for f, frac in ((0.95, 0.3), (1.0, 0.4), (1.05, 0.3)):  # narrow band -> slow groups
                w = wps * f
                k = w * w / G
                amps.append(math.sqrt(2 * (self.swell_hs / 4) ** 2 * frac))
                kxs.append(k * math.cos(sd))
                kys.append(k * math.sin(sd))
                oms.append(w)
        n = len(amps)
        self._comp = WaveComponents(
            amplitude=np.array(amps), kx=np.array(kxs), ky=np.array(kys), omega=np.array(oms),
            phase=rng.uniform(0, 2 * math.pi, n),
        )
        self._base_amp = self._comp.amplitude.copy()
        self._rain = 0.0
        if self.swell_hs > 0:
            self.significant_height = math.hypot(hs, self.swell_hs)

    @property
    def components(self) -> WaveComponents:
        return self._comp

    def set_rain(self, rain: float) -> None:
        """Rain flattens short high-frequency waves while leaving longer waves and swell intact (sailrl#32)."""
        self._rain = float(np.clip(rain, 0.0, 1.0))
        if self._comp is None or self._base_amp is None or len(self._base_amp) == 0:
            return
        wp = 2 * math.pi / max(self.peak_period, 0.5)
        n_swell = 3 if self.swell_hs > 0 else 0
        n_sea = len(self._base_amp) - n_swell
        damp = np.ones_like(self._base_amp)
        if n_sea > 0 and self._rain > 0.0:
            ratio = np.maximum(0.0, self._comp.omega[:n_sea] / wp - 1.2)
            damp[:n_sea] = np.exp(-0.55 * self._rain * ratio)
        self._comp.amplitude = self._base_amp * damp

    def breaking_mask(self, x, y, wind_speed: float = 0.0):
        """Local breaking / whitecap intensity (0..1) from wave steepness and wind speed (sailrl#32)."""
        wi = whitecap_intensity(wind_speed)
        if wi <= 0.0 or self._comp is None or len(self._comp.amplitude) == 0:
            return np.zeros(np.broadcast(np.asarray(x, dtype=float), np.asarray(y, dtype=float)).shape)
        sm = self.sample(x, y)
        steep = np.hypot(sm.slope_x, sm.slope_y)
        crest = np.maximum(0.0, sm.eta / max(0.35 * self.significant_height, 0.1))
        # Breaking concentrates on steep crests in stronger wind
        return np.clip(wi * np.clip((steep - 0.12) / 0.25, 0.0, 1.0) * np.clip(crest, 0.0, 1.0), 0.0, 1.0)

    def rescale_to_wind(self, wind) -> None:
        """The wind changed: grow or shrink the wind sea to the new wind's height. Phases, directions
        and frequencies are kept so the surface changes smoothly (an approximation: a real sea also
        lengthens its period, and takes time to build). As the waves keep their length, they only grow until
        they would break. Swell and a fixed ``hs`` are left alone."""
        if self.hs_in is not None or self._comp is None or self.significant_height <= 0:
            return
        hs_new, _ = wind_sea(getattr(wind, "base_speed", 5.0), self.fetch)
        hs_new = min(hs_new, MAX_STEEPNESS * G * self.peak_period**2 / (2 * math.pi))
        n_swell = 3 if self.swell_hs > 0 else 0
        n_sea = len(self._comp.amplitude) - n_swell
        hs_sea = math.sqrt(max(self.significant_height**2 - self.swell_hs**2, 1e-12)) if n_swell else self.significant_height
        k = hs_new / max(hs_sea, 1e-9)
        if self._base_amp is not None:
            self._base_amp[:n_sea] *= k
            self.set_rain(self._rain)
        else:
            self._comp.amplitude[:n_sea] *= k
        self.significant_height = math.hypot(hs_new, self.swell_hs) if n_swell else hs_new

    def _theta(self, x, y):
        c = self._comp
        x = np.asarray(x, dtype=float)[..., None]
        y = np.asarray(y, dtype=float)[..., None]
        return c.kx * x + c.ky * y - c.omega * self.t + c.phase

    def elevation(self, x, y):
        c = self._comp
        if len(c.amplitude) == 0:
            return FlatSea().elevation(x, y)
        return (c.amplitude * np.cos(self._theta(x, y))).sum(-1)

    def sample(self, x, y) -> SeaSample:
        c = self._comp
        if len(c.amplitude) == 0:
            return FlatSea().sample(x, y)
        th = self._theta(x, y)
        cs, sn = np.cos(th), np.sin(th)
        a = c.amplitude
        k = np.maximum(c.k, 1e-9)
        eta = (a * cs).sum(-1)
        sx = (-a * c.kx * sn).sum(-1)
        sy = (-a * c.ky * sn).sum(-1)
        # deep-water linear theory at the surface: horizontal velocity along k, in phase with eta
        u = (a * c.omega * cs * c.kx / k).sum(-1)
        v = (a * c.omega * cs * c.ky / k).sum(-1)
        w = (a * c.omega * sn).sum(-1)
        return SeaSample(eta, sx, sy, u, v, w)


# ----------------------------------------------------------------------------- physical boat wakes (sailrl#72)
KELVIN_TAN = 1.0 / math.sqrt(8.0)  # tan(arcsin(1/3)) = 0.353553... (19.47 deg Kelvin half-angle)
KELVIN_COS_D = math.sqrt(2.0 / 3.0)  # cos(35.26 deg) at the Kelvin cusp
KELVIN_SIN_D = math.sqrt(1.0 / 3.0)  # sin(35.26 deg) at the Kelvin cusp


@dataclass
class WakeSource:
    """Instantaneous Kelvin wave source trailing a moving boat (sailrl#72)."""

    boat_id: int
    x_stern: float
    y_stern: float
    psi: float
    speed: float
    length: float
    beam: float
    mass: float
    amp: float
    k_d: float
    k_t: float
    max_dist: float


def wake_source_from_boat(boat, boat_id: int) -> Optional[WakeSource]:
    """Compute a boat's Kelvin wave source from its public ``BoatModel`` properties (speed, length,
    beam, mass, capsized). Returns ``None`` when stationary or capsized."""
    if getattr(boat, "capsized", False):
        return None
    spd = float(boat.speed())
    if spd < 0.35:
        return None
    L = max(float(getattr(boat, "length", 4.2)), 1.0)
    geom = getattr(boat, "geometry", None)
    beam = 2.0 * float(np.max(geom.deck_y)) if geom is not None and len(getattr(geom, "deck_y", ())) else 0.32 * L
    mass = max(float(getattr(boat, "mass", 140.0)), 20.0)
    fr = spd / math.sqrt(G * L)
    # Wave-making envelope: zero at rest, peaks near hull speed (Fr ~ 0.45-0.55), tapers when planing
    fr_env = (fr / 0.45) ** 2 / (1.0 + (fr / 0.55) ** 3.2)
    h_scale = 0.145 * (mass / 1000.0) ** (1.0 / 3.0) * math.sqrt(max(beam / L, 0.1) / 0.32)
    amp = float(min(0.45, h_scale * fr_env))
    if amp < 1e-4:
        return None
    # Deep-water Kelvin wave numbers (clamped so slow boats don't emit sub-grid ripples)
    v_eff = max(spd, 1.1)
    k_max = 2.0 * math.pi / max(0.35 * L, 1.2)
    k_t = min(G / (v_eff * v_eff), k_max)
    k_d = min(G / (v_eff * v_eff * KELVIN_COS_D * KELVIN_COS_D), 1.6 * k_max)
    st = boat.state
    c, s = math.cos(st.psi), math.sin(st.psi)
    stern_x = float(geom.deck_x[-1]) if geom is not None and len(getattr(geom, "deck_x", ())) else -0.5 * L
    return WakeSource(
        boat_id=int(boat_id),
        x_stern=float(st.x + stern_x * c),
        y_stern=float(st.y + stern_x * s),
        psi=float(st.psi),
        speed=spd,
        length=L,
        beam=beam,
        mass=mass,
        amp=amp,
        k_d=k_d,
        k_t=k_t,
        max_dist=max(40.0, min(140.0, 9.0 * L + 8.0 * spd)),
    )


class BoatWakeField:
    """Backend-agnostic Kelvin wave perturbation layer generated by moving boats (sailrl#72).

    Evaluates divergent (~19.47 deg Kelvin cusp arms) and transverse stern waves with exact
    analytical surface slopes and deep-water linear orbital velocities, excluding each boat's own
    wake when ``exclude_boat`` is supplied (no self-forcing)."""

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = float(scale)
        self.sources: list[WakeSource] = []

    def reset(self) -> None:
        self.sources = []

    def update(self, boats) -> None:
        """Refresh active wake sources from a sequence of ``BoatModel`` instances."""
        if self.scale <= 0.0:
            self.sources = []
            return
        out = []
        for idx, b in enumerate(boats):
            src = wake_source_from_boat(b, idx)
            if src is not None:
                if self.scale != 1.0:
                    src.amp *= self.scale
                out.append(src)
        self.sources = out

    def sample(self, x, y, exclude_boat: Optional[int] = None) -> SeaSample:
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        shape = xa.shape
        eta = np.zeros(shape, dtype=float)
        sx = np.zeros(shape, dtype=float)
        sy = np.zeros(shape, dtype=float)
        u = np.zeros(shape, dtype=float)
        v = np.zeros(shape, dtype=float)
        w = np.zeros(shape, dtype=float)
        if not self.sources or self.scale <= 0.0:
            return SeaSample(eta, sx, sy, u, v, w)

        for src in self.sources:
            if exclude_boat is not None and src.boat_id == exclude_boat:
                continue
            c, sp = math.cos(src.psi), math.sin(src.psi)
            dx = xa - src.x_stern
            dy = ya - src.y_stern
            # s > 0 aft of stern; n > 0 to port
            s = -(dx * c + dy * sp)
            n = -dx * sp + dy * c
            active = (s > 0.0) & (s < src.max_dist * 3.0)
            if not np.any(active):
                continue
            sa = s[active]
            na = n[active]

            # Smooth entry ramp behind the transom + downstream decay
            r0 = 0.35 * src.length
            ur = np.clip(sa / r0, 0.0, 1.0)
            ramp = ur * ur * (3.0 - 2.0 * ur)
            dramp = np.where(sa < r0, 6.0 * ur * (1.0 - ur) / r0, 0.0)
            sd = 2.2 * src.length
            dec = (1.0 + sa / sd) ** (-0.55) * np.exp(-sa / src.max_dist)
            ddec = dec * (-0.55 / (sd + sa) - 1.0 / src.max_dist)
            env_s = ramp * dec
            denv_s = dramp * dec + ramp * ddec

            eta_a = np.zeros_like(sa)
            ds_a = np.zeros_like(sa)
            dn_a = np.zeros_like(sa)
            u_a = np.zeros_like(sa)
            v_a = np.zeros_like(sa)
            w_a = np.zeros_like(sa)

            # 1. Divergent Kelvin cusp arms (port sgn=+1, starboard sgn=-1)
            k_aft = src.k_d * KELVIN_COS_D
            k_lat = src.k_d * KELVIN_SIN_D
            om_d = math.sqrt(G * src.k_d)
            w_arm = 0.45 * src.beam + 0.20 * sa * KELVIN_TAN
            dw_arm = 0.20 * KELVIN_TAN
            for sgn in (1.0, -1.0):
                n_c = sgn * sa * KELVIN_TAN
                z = (na - n_c) / w_arm
                env_n = np.exp(-0.5 * z * z)
                dz_dn = 1.0 / w_arm
                dz_ds = (-sgn * KELVIN_TAN - z * dw_arm) / w_arm
                denv_dn = -z * env_n * dz_dn
                denv_ds = -z * env_n * dz_ds

                A = src.amp * env_s * env_n
                dA_ds = src.amp * (denv_s * env_n + env_s * denv_ds)
                dA_dn = src.amp * env_s * denv_dn

                th = k_aft * sa - sgn * k_lat * na
                cs, sn = np.cos(th), np.sin(th)
                eta_a += A * cs
                ds_a += dA_ds * cs - A * sn * k_aft
                dn_a += dA_dn * cs + A * sn * (sgn * k_lat)

                # Physical propagation wavevector: +k_aft*fwd + sgn*k_lat*port
                kxp = k_aft * c - sgn * k_lat * sp
                kyp = k_aft * sp + sgn * k_lat * c
                u_a += A * om_d * cs * (kxp / src.k_d)
                v_a += A * om_d * cs * (kyp / src.k_d)
                w_a += A * om_d * sn

            # 2. Transverse stern waves inside the Kelvin wedge
            om_t = math.sqrt(G * src.k_t)
            w_tr = 0.55 * src.beam + 0.85 * sa * KELVIN_TAN
            dw_tr = 0.85 * KELVIN_TAN
            zt = na / w_tr
            env_nt = np.exp(-0.5 * zt * zt)
            dzt_dn = 1.0 / w_tr
            dzt_ds = -zt * dw_tr / w_tr
            denv_nt_dn = -zt * env_nt * dzt_dn
            denv_nt_ds = -zt * env_nt * dzt_ds

            At = 0.45 * src.amp * env_s * env_nt
            dAt_ds = 0.45 * src.amp * (denv_s * env_nt + env_s * denv_nt_ds)
            dAt_dn = 0.45 * src.amp * env_s * denv_nt_dn
            th_t = src.k_t * sa
            cst, snt = np.cos(th_t), np.sin(th_t)
            eta_a += At * cst
            ds_a += dAt_ds * cst - At * snt * src.k_t
            dn_a += dAt_dn * cst
            u_a += At * om_t * cst * c
            v_a += At * om_t * cst * sp
            w_a += At * om_t * snt

            eta[active] += eta_a
            # ds/dx = -c, ds/dy = -sp; dn/dx = -sp, dn/dy = c
            sx[active] += ds_a * (-c) + dn_a * (-sp)
            sy[active] += ds_a * (-sp) + dn_a * c
            u[active] += u_a
            v[active] += v_a
            w[active] += w_a

        return SeaSample(eta, sx, sy, u, v, w)

    def sample_boats(self, xs, ys, exclude_ids=None) -> tuple:
        """Fast scalar-loop evaluation of wake perturbations at boat positions ``(xs, ys)``,
        skipping each boat's own wake. Returns ``(eta, sx, sy, u, v, w)`` float arrays."""
        n_q = len(xs)
        eta = np.zeros(n_q, dtype=float)
        sx = np.zeros(n_q, dtype=float)
        sy = np.zeros(n_q, dtype=float)
        u = np.zeros(n_q, dtype=float)
        v = np.zeros(n_q, dtype=float)
        w = np.zeros(n_q, dtype=float)
        if not self.sources or self.scale <= 0.0:
            return eta, sx, sy, u, v, w

        _cos, _sin, _exp, _sqrt = math.cos, math.sin, math.exp, math.sqrt
        for src in self.sources:
            bid = src.boat_id
            x0, y0 = src.x_stern, src.y_stern
            c, sp = _cos(src.psi), _sin(src.psi)
            max_d = src.max_dist
            lim = max_d * 3.0
            r0 = 0.35 * src.length
            sd = 2.2 * src.length
            amp = src.amp
            k_d, k_t = src.k_d, src.k_t
            k_aft, k_lat = k_d * KELVIN_COS_D, k_d * KELVIN_SIN_D
            om_d, om_t = _sqrt(G * k_d), _sqrt(G * k_t)
            inv_kd = 1.0 / k_d
            B = src.beam
            for k in range(n_q):
                if exclude_ids is not None and exclude_ids[k] == bid:
                    continue
                dx = float(xs[k]) - x0
                if dx > lim or dx < -lim:
                    continue
                dy = float(ys[k]) - y0
                if dy > lim or dy < -lim:
                    continue
                sa = -(dx * c + dy * sp)
                if sa <= 0.0 or sa >= lim:
                    continue
                na = -dx * sp + dy * c
                if abs(na) > sa * KELVIN_TAN * 2.5 + 3.0 * B:
                    continue
                if sa < r0:
                    ur = sa / r0
                    ramp = ur * ur * (3.0 - 2.0 * ur)
                    dramp = 6.0 * ur * (1.0 - ur) / r0
                else:
                    ramp, dramp = 1.0, 0.0
                dec = (1.0 + sa / sd) ** (-0.55) * _exp(-sa / max_d)
                ddec = dec * (-0.55 / (sd + sa) - 1.0 / max_d)
                env_s = ramp * dec
                denv_s = dramp * dec + ramp * ddec

                eta_a = ds_a = dn_a = u_a = v_a = w_a = 0.0
                w_arm = 0.45 * B + 0.20 * sa * KELVIN_TAN
                dw_arm = 0.20 * KELVIN_TAN
                inv_wa = 1.0 / w_arm
                for sgn in (1.0, -1.0):
                    z = (na - sgn * sa * KELVIN_TAN) * inv_wa
                    if z > 4.5 or z < -4.5:
                        continue
                    env_n = _exp(-0.5 * z * z)
                    denv_dn = -z * env_n * inv_wa
                    denv_ds = -z * env_n * (-sgn * KELVIN_TAN - z * dw_arm) * inv_wa
                    A = amp * env_s * env_n
                    dA_ds = amp * (denv_s * env_n + env_s * denv_ds)
                    dA_dn = amp * env_s * denv_dn
                    th = k_aft * sa - sgn * k_lat * na
                    cs, sn = _cos(th), _sin(th)
                    eta_a += A * cs
                    ds_a += dA_ds * cs - A * sn * k_aft
                    dn_a += dA_dn * cs + A * sn * (sgn * k_lat)
                    kxp = k_aft * c - sgn * k_lat * sp
                    kyp = k_aft * sp + sgn * k_lat * c
                    u_a += A * om_d * cs * (kxp * inv_kd)
                    v_a += A * om_d * cs * (kyp * inv_kd)
                    w_a += A * om_d * sn

                w_tr = 0.55 * B + 0.85 * sa * KELVIN_TAN
                dw_tr = 0.85 * KELVIN_TAN
                inv_wt = 1.0 / w_tr
                zt = na * inv_wt
                if -4.5 < zt < 4.5:
                    env_nt = _exp(-0.5 * zt * zt)
                    denv_nt_dn = -zt * env_nt * inv_wt
                    denv_nt_ds = -zt * env_nt * (-zt * dw_tr * inv_wt)
                    At = 0.45 * amp * env_s * env_nt
                    dAt_ds = 0.45 * amp * (denv_s * env_nt + env_s * denv_nt_ds)
                    dAt_dn = 0.45 * amp * env_s * denv_nt_dn
                    th_t = k_t * sa
                    cst, snt = _cos(th_t), _sin(th_t)
                    eta_a += At * cst
                    ds_a += dAt_ds * cst - At * snt * k_t
                    dn_a += dAt_dn * cst
                    u_a += At * om_t * cst * c
                    v_a += At * om_t * cst * sp
                    w_a += At * om_t * snt

                eta[k] += eta_a
                sx[k] += ds_a * (-c) + dn_a * (-sp)
                sy[k] += ds_a * (-sp) + dn_a * c
                u[k] += u_a
                v[k] += v_a
                w[k] += w_a
        return eta, sx, sy, u, v, w

    def elevation(self, x, y, exclude_boat: Optional[int] = None):
        return self.sample(x, y, exclude_boat=exclude_boat).eta


class WakeSea(WaveModel):
    """Composable ``WaveModel`` combining a background sea (``FlatSea`` / ``SpectralSea``) with a
    :class:`BoatWakeField`, optionally excluding ``exclude_boat`` (sailrl#72)."""

    def __init__(self, base: WaveModel, wakes: BoatWakeField, exclude_boat: Optional[int] = None) -> None:
        super().__init__()
        self.base = base
        self.wakes = wakes
        self.exclude_boat = exclude_boat

    @property
    def t(self) -> float:
        return self.base.t

    @t.setter
    def t(self, value: float) -> None:
        if hasattr(self, "base"):
            self.base.t = value

    @property
    def significant_height(self) -> float:
        return self.base.significant_height

    @property
    def peak_period(self) -> float:
        return self.base.peak_period

    @property
    def components(self) -> Optional[WaveComponents]:
        return self.base.components

    def reset(self, rng: np.random.Generator, wind=None) -> None:
        self.base.reset(rng, wind)
        self.wakes.reset()

    def advance(self, dt: float) -> None:
        self.base.advance(dt)

    def set_rain(self, rain: float) -> None:
        self.base.set_rain(rain)

    def sample(self, x, y) -> SeaSample:
        b = self.base.sample(x, y)
        w = self.wakes.sample(x, y, exclude_boat=self.exclude_boat)
        return SeaSample(b.eta + w.eta, b.slope_x + w.slope_x, b.slope_y + w.slope_y,
                         b.u + w.u, b.v + w.v, b.w + w.w)

    def elevation(self, x, y):
        return self.base.elevation(x, y) + self.wakes.elevation(x, y, exclude_boat=self.exclude_boat)


WAVE_MODELS = {"flat": FlatSea, "spectral": SpectralSea}


def make_waves(spec="spectral", **kwargs) -> WaveModel:
    """Build a wave model from a name (``flat`` / ``spectral``) or pass one through."""
    if isinstance(spec, WaveModel):
        return spec
    if spec is None:
        return FlatSea()
    if spec not in WAVE_MODELS:
        raise ValueError(f"unknown wave model {spec!r}; choose from {list(WAVE_MODELS)}")
    return WAVE_MODELS[spec](**kwargs)
