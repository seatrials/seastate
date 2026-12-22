"""Convert CFD velocity exports into the ``.npz`` format read by :class:`seastate.wind.GridWind`.

Supported input formats (zero required dependencies beyond NumPy and the Python standard library;
optional ``scipy`` and ``h5py`` are used automatically when installed):

* **OpenFOAM ``postProcessing``** numeric time-directory trees (``<sample>/<time>/*.raw``,
  ``*.csv``, ``*.vtk``, ``*.xy``)
* **Legacy ASCII VTK** (``STRUCTURED_POINTS``, ``RECTILINEAR_GRID``, ``STRUCTURED_GRID``,
  ``POLYDATA``, ``UNSTRUCTURED_GRID`` with ``VECTORS`` or ``FIELD`` velocity arrays, in either
  ``POINT_DATA`` or ``CELL_DATA``)
* **CSV / TSV / whitespace tables** (``.csv``, ``.tsv``, ``.raw``, ``.dat``, ``.xy``),
  auto-detecting ParaView headers (``Points:0,Points:1,U:0,U:1``), OpenFOAM comment headers
  (``# x y z Ux Uy Uz`` / ``# x y z U_x U_y U_z``), or headerless numeric tables
* **NumPy ``.npz`` / ``.npy``** snapshots (existing ``GridWind`` grids, 3D velocity lattices
  ``(3, nx, ny, nz)`` with optional fluid masks, or point-cloud dicts)
* **HDF5 ``.h5`` / ``.hdf5``** (optional, requires ``h5py``)

Conventions match :mod:`seastate.wind`:
* ``x`` = east (m), ``y`` = north (m), ``z`` = up (m)
* ``(u, v)`` = wind velocity vector (where the air is *going*, m/s), shape ``(nt, ny, nx)``
"""

from __future__ import annotations

import csv
import fnmatch
import glob
import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

SUPPORTED_EXTENSIONS = (
    ".raw",
    ".vtk",
    ".csv",
    ".tsv",
    ".xy",
    ".dat",
    ".npz",
    ".npy",
    ".h5",
    ".hdf5",
)

_NUM_DIR_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_FILENAME_NUM_RE = re.compile(r"(?:^|[^0-9a-zA-Z])([+-]?(?:\d+\.?\d*|\.\d+))(?=[^0-9]|$)")

_X_ALIASES = frozenset({"x", "points:0", "points_0", "x_m", "coordx", "ccx", "x-coordinate", "x_coord"})
_Y_ALIASES = frozenset({"y", "points:1", "points_1", "y_m", "coordy", "ccy", "y-coordinate", "y_coord"})
_Z_ALIASES = frozenset({"z", "points:2", "points_2", "z_m", "coordz", "ccz", "z-coordinate", "z_coord"})
_U_ALIASES = frozenset({
    "u", "ux", "u_x", "u:0", "u_0", "u0",
    "umean:0", "umean_x", "umean_0", "umeanx",
    "vx", "v_x", "velx", "vel_x", "velocity:0", "velocity_x", "u_east",
})
_V_ALIASES = frozenset({
    "v", "uy", "u_y", "u:1", "u_1", "u1",
    "umean:1", "umean_y", "umean_1", "umeany",
    "vy", "v_y", "vely", "vel_y", "velocity:1", "velocity_y", "v_north",
})
_W_ALIASES = frozenset({
    "w", "uz", "u_z", "u:2", "u_2", "u2",
    "umean:2", "umean_z", "umean_2", "umeanz",
    "vz", "v_z", "velz", "vel_z", "velocity:2", "velocity_z",
})
_VEL_NAME_PREF = ("u", "umean", "velocity", "vel", "wind")


@dataclass
class VelocitySnapshot:
    """One time slice of CFD velocity samples ``(u, v[, w])`` at ``(x, y[, z])`` in SI units."""

    x: np.ndarray
    y: np.ndarray
    u: np.ndarray
    v: np.ndarray
    t: float = 0.0
    z: Optional[np.ndarray] = None
    w: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=np.float64).ravel()
        self.y = np.asarray(self.y, dtype=np.float64).ravel()
        self.u = np.asarray(self.u, dtype=np.float64).ravel()
        self.v = np.asarray(self.v, dtype=np.float64).ravel()
        n = len(self.x)
        if not (len(self.y) == len(self.u) == len(self.v) == n):
            raise ValueError(
                f"VelocitySnapshot array length mismatch: x={len(self.x)}, y={len(self.y)}, "
                f"u={len(self.u)}, v={len(self.v)}"
            )
        if self.z is not None:
            self.z = np.asarray(self.z, dtype=np.float64).ravel()
            if len(self.z) != n:
                raise ValueError(f"VelocitySnapshot z length {len(self.z)} != {n}")
        if self.w is not None:
            self.w = np.asarray(self.w, dtype=np.float64).ravel()
            if len(self.w) != n:
                raise ValueError(f"VelocitySnapshot w length {len(self.w)} != {n}")
        self.t = float(self.t)

    def finite_only(self) -> "VelocitySnapshot":
        mask = np.isfinite(self.x) & np.isfinite(self.y) & np.isfinite(self.u) & np.isfinite(self.v)
        if self.z is not None:
            mask &= np.isfinite(self.z)
        return VelocitySnapshot(
            x=self.x[mask],
            y=self.y[mask],
            u=self.u[mask],
            v=self.v[mask],
            t=self.t,
            z=self.z[mask] if self.z is not None else None,
            w=self.w[mask] if self.w is not None else None,
        )


# --------------------------------------------------------------------------- table reader (CSV/TSV/raw/xy/dat)
def _clean_header_token(tok: str) -> str:
    return tok.strip().strip('"').strip("'").lower()


def _detect_delimiter(lines: list[str]) -> Optional[str]:
    """Return ',', ';', or '\\t' if delimited, or None for general whitespace."""
    sample = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")][:8]
    if not sample:
        sample = [ln.lstrip("#").strip() for ln in lines if ln.strip()][:4]
    for delim in (",", ";", "\t"):
        if sample and all(delim in ln for ln in sample):
            return delim
    return None


def _split_row(line: str, delim: Optional[str]) -> list[str]:
    if delim is not None:
        return next(csv.reader([line], delimiter=delim))
    return re.sub(r"[()]", " ", line).split()


def _is_numeric_row(tokens: list[str]) -> bool:
    if len(tokens) < 4:
        return False
    try:
        for tok in tokens:
            float(tok)
        return True
    except ValueError:
        return False


def _resolve_table_columns(
    headers: Optional[list[str]],
    ncols: int,
    columns: Optional[dict[str, str | int]] = None,
) -> dict[str, Optional[int]]:
    idx: dict[str, Optional[int]] = {"x": None, "y": None, "z": None, "u": None, "v": None, "w": None}
    norm_headers = [_clean_header_token(h) for h in headers] if headers else []

    if columns:
        for key, spec in columns.items():
            k = key.lower()
            if k not in idx:
                raise ValueError(f"Unknown column key {key!r}; expected x, y, z, u, v, w")
            if isinstance(spec, int):
                idx[k] = spec
            else:
                target = _clean_header_token(str(spec))
                if target not in norm_headers:
                    raise ValueError(f"Column {spec!r} not found in headers {headers!r}")
                idx[k] = norm_headers.index(target)

    if norm_headers:
        alias_map = (
            ("x", _X_ALIASES),
            ("y", _Y_ALIASES),
            ("z", _Z_ALIASES),
            ("u", _U_ALIASES),
            ("v", _V_ALIASES),
            ("w", _W_ALIASES),
        )
        for key, aliases in alias_map:
            if idx[key] is not None:
                continue
            for col_i, h in enumerate(norm_headers):
                if h in aliases:
                    idx[key] = col_i
                    break
        # OpenFOAM sometimes writes headers like "U_x(m/s)" or "Points:0 [m]"
        for key, aliases in alias_map:
            if idx[key] is not None:
                continue
            for col_i, h in enumerate(norm_headers):
                base = re.split(r"[\s(\[]", h, maxsplit=1)[0]
                if base in aliases:
                    idx[key] = col_i
                    break

    if idx["x"] is None and idx["y"] is None and idx["u"] is None and idx["v"] is None:
        if ncols == 4:
            idx.update(x=0, y=1, u=2, v=3)
        elif ncols == 5:
            idx.update(x=0, y=1, z=2, u=3, v=4)
        elif ncols >= 6:
            idx.update(x=0, y=1, z=2, u=3, v=4, w=5)

    missing = [k for k in ("x", "y", "u", "v") if idx[k] is None]
    if missing:
        raise ValueError(
            f"Could not identify required columns {missing} "
            f"(headers={headers!r}, ncols={ncols}). Pass explicit columns={{...}}."
        )
    return idx


def read_table_snapshot(
    path: str | os.PathLike,
    *,
    t: float = 0.0,
    columns: Optional[dict[str, str | int]] = None,
) -> VelocitySnapshot:
    """Read a CSV, TSV, or whitespace-separated (``.raw`` / ``.xy`` / ``.dat``) velocity table."""
    p = Path(path)
    with p.open("r", encoding="utf-8", errors="replace") as fh:
        raw_lines = [ln.strip() for ln in fh if ln.strip()]
    if not raw_lines:
        raise ValueError(f"{p}: file is empty")

    delim = _detect_delimiter(raw_lines)
    header_tokens: Optional[list[str]] = None
    data_rows: list[list[float]] = []
    comment_headers: list[list[str]] = []

    for ln in raw_lines:
        if ln.startswith("#"):
            body = ln.lstrip("#").strip()
            if body:
                toks = _split_row(body, delim if (delim and delim in body) else None)
                if len(toks) >= 4 and not _is_numeric_row(toks):
                    comment_headers.append(toks)
            continue
        toks = _split_row(ln, delim)
        if not toks:
            continue
        if _is_numeric_row(toks):
            data_rows.append([float(v) for v in toks])
        elif header_tokens is None and not data_rows:
            header_tokens = toks

    if header_tokens is None and comment_headers:
        # Prefer the last comment line whose tokens match known velocity/coordinate aliases.
        for cand in reversed(comment_headers):
            cleaned = {_clean_header_token(c) for c in cand}
            if (cleaned & _X_ALIASES) and (cleaned & _Y_ALIASES):
                header_tokens = cand
                break
        if header_tokens is None:
            header_tokens = comment_headers[-1]

    if not data_rows:
        raise ValueError(f"{p}: no numeric velocity rows found")

    ncols = len(data_rows[0])
    if any(len(r) != ncols for r in data_rows):
        raise ValueError(f"{p}: inconsistent column counts in numeric rows")

    arr = np.asarray(data_rows, dtype=np.float64)
    col_idx = _resolve_table_columns(header_tokens, ncols, columns=columns)
    return VelocitySnapshot(
        x=arr[:, col_idx["x"]],
        y=arr[:, col_idx["y"]],
        u=arr[:, col_idx["u"]],
        v=arr[:, col_idx["v"]],
        t=t,
        z=arr[:, col_idx["z"]] if col_idx["z"] is not None else None,
        w=arr[:, col_idx["w"]] if col_idx["w"] is not None else None,
    ).finite_only()


# --------------------------------------------------------------------------- legacy ASCII VTK reader
def _vtk_cell_centres(points: np.ndarray, cells: list[list[int]]) -> np.ndarray:
    out = np.empty((len(cells), 3), dtype=np.float64)
    for idx, verts in enumerate(cells):
        out[idx] = points[verts].mean(axis=0)
    return out


def _structured_cell_centres_from_axes(
    xs: np.ndarray, ys: np.ndarray, zs: np.ndarray
) -> np.ndarray:
    cx = 0.5 * (xs[:-1] + xs[1:]) if len(xs) > 1 else xs
    cy = 0.5 * (ys[:-1] + ys[1:]) if len(ys) > 1 else ys
    cz = 0.5 * (zs[:-1] + zs[1:]) if len(zs) > 1 else zs
    Z, Y, X = np.meshgrid(cz, cy, cx, indexing="ij")
    return np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])


def _structured_cell_centres_from_points(points: np.ndarray, dims: tuple[int, int, int]) -> np.ndarray:
    nx, ny, nz = dims
    grid = points.reshape(nz, ny, nx, 3)
    if nx > 1:
        grid = 0.5 * (grid[:, :, :-1, :] + grid[:, :, 1:, :])
    if ny > 1:
        grid = 0.5 * (grid[:, :-1, :, :] + grid[:, 1:, :, :])
    if nz > 1:
        grid = 0.5 * (grid[:-1, :, :, :] + grid[1:, :, :, :])
    return grid.reshape(-1, 3)


def _pick_vtk_velocity(
    vectors: dict[str, dict[str, np.ndarray]],
    scalars: dict[str, dict[str, np.ndarray]],
    field: Optional[str],
) -> tuple[str, np.ndarray]:
    """Select ``(section, U_array)`` from parsed ``POINT_DATA`` / ``CELL_DATA`` dicts."""
    sections = ("POINT_DATA", "CELL_DATA")
    if field is not None:
        want = field.lower()
        for sec in sections:
            for name, arr in vectors[sec].items():
                if name.lower() == want:
                    return sec, arr
        avail = {sec: list(vectors[sec].keys()) for sec in sections}
        raise ValueError(f"Velocity field {field!r} not found in VTK file (available vectors: {avail})")

    for pref in _VEL_NAME_PREF:
        for sec in sections:
            for name, arr in vectors[sec].items():
                if name.lower() == pref:
                    return sec, arr

    for sec in sections:
        if vectors[sec]:
            first_name = next(iter(vectors[sec]))
            return sec, vectors[sec][first_name]

    # Fall back to paired scalar components (e.g. Ux, Uy[, Uz])
    for sec in sections:
        sc = {k.lower(): v for k, v in scalars[sec].items()}
        u_arr = next((sc[k] for k in _U_ALIASES if k in sc), None)
        v_arr = next((sc[k] for k in _V_ALIASES if k in sc), None)
        if u_arr is not None and v_arr is not None:
            w_arr = next((sc[k] for k in _W_ALIASES if k in sc), np.zeros_like(u_arr))
            return sec, np.column_stack([u_arr, v_arr, w_arr])

    raise ValueError("No velocity vector or scalar component arrays found in VTK file")


def read_vtk_snapshot(
    path: str | os.PathLike,
    *,
    t: float = 0.0,
    field: Optional[str] = None,
) -> VelocitySnapshot:
    """Read a legacy ASCII VTK file (``STRUCTURED_POINTS``, ``RECTILINEAR_GRID``,
    ``STRUCTURED_GRID``, ``POLYDATA``, or ``UNSTRUCTURED_GRID``)."""
    p = Path(path)
    with p.open("rb") as fh:
        raw = fh.read()

    lines = raw.splitlines()
    if len(lines) < 4:
        raise ValueError(f"{p}: file too short to be legacy VTK")
    header0 = lines[0].decode("ascii", errors="replace").strip()
    if not header0.lower().startswith("# vtk datafile"):
        raise ValueError(f"{p}: not a legacy VTK file (header: {header0!r})")
    fmt = lines[2].decode("ascii", errors="replace").strip().upper()
    if fmt != "ASCII":
        raise ValueError(
            f"{p}: VTK format is {fmt!r}; only legacy ASCII VTK is supported without extra dependencies. "
            "Re-export as ASCII VTK, CSV, or OpenFOAM .raw."
        )

    tokens = b" ".join(lines[3:]).decode("ascii", errors="replace").split()
    pos = 0
    ntok = len(tokens)

    dataset: Optional[str] = None
    dims: Optional[tuple[int, int, int]] = None
    origin = (0.0, 0.0, 0.0)
    spacing = (1.0, 1.0, 1.0)
    x_coords: Optional[np.ndarray] = None
    y_coords: Optional[np.ndarray] = None
    z_coords: Optional[np.ndarray] = None
    points: Optional[np.ndarray] = None
    cells: list[list[int]] = []

    section: Optional[str] = None
    section_n = 0
    vectors: dict[str, dict[str, np.ndarray]] = {"POINT_DATA": {}, "CELL_DATA": {}}
    scalars: dict[str, dict[str, np.ndarray]] = {"POINT_DATA": {}, "CELL_DATA": {}}

    def read_floats(count: int) -> np.ndarray:
        nonlocal pos
        if pos + count > ntok:
            raise ValueError(f"{p}: unexpected EOF while reading {count} floats")
        arr = np.asarray(tokens[pos : pos + count], dtype=np.float64)
        pos += count
        return arr

    def read_ints(count: int) -> np.ndarray:
        nonlocal pos
        if pos + count > ntok:
            raise ValueError(f"{p}: unexpected EOF while reading {count} integers")
        arr = np.asarray(tokens[pos : pos + count], dtype=np.int64)
        pos += count
        return arr

    while pos < ntok:
        kw = tokens[pos].upper()
        pos += 1
        if kw == "DATASET":
            dataset = tokens[pos].upper()
            pos += 1
        elif kw == "DIMENSIONS":
            dims = (int(tokens[pos]), int(tokens[pos + 1]), int(tokens[pos + 2]))
            pos += 3
        elif kw == "ORIGIN":
            origin = (float(tokens[pos]), float(tokens[pos + 1]), float(tokens[pos + 2]))
            pos += 3
        elif kw in ("SPACING", "ASPECT_RATIO"):
            spacing = (float(tokens[pos]), float(tokens[pos + 1]), float(tokens[pos + 2]))
            pos += 3
        elif kw == "X_COORDINATES":
            n = int(tokens[pos])
            pos += 2  # skip count and dtype
            x_coords = read_floats(n)
        elif kw == "Y_COORDINATES":
            n = int(tokens[pos])
            pos += 2
            y_coords = read_floats(n)
        elif kw == "Z_COORDINATES":
            n = int(tokens[pos])
            pos += 2
            z_coords = read_floats(n)
        elif kw == "POINTS":
            n = int(tokens[pos])
            pos += 2  # skip count and dtype
            points = read_floats(3 * n).reshape(n, 3)
        elif kw in ("VERTICES", "LINES", "POLYGONS", "TRIANGLE_STRIPS", "CELLS"):
            n_items = int(tokens[pos])
            size = int(tokens[pos + 1])
            pos += 2
            if pos < ntok and tokens[pos].upper() == "OFFSETS":
                # VTK 5.1 legacy syntax: OFFSETS <type> (n_items vals) CONNECTIVITY <type> (size vals)
                pos += 2
                offsets = read_ints(n_items)
                if pos < ntok and tokens[pos].upper() == "CONNECTIVITY":
                    pos += 2
                conn = read_ints(size)
                if kw in ("POLYGONS", "CELLS", "TRIANGLE_STRIPS"):
                    for c_i in range(len(offsets) - 1):
                        cells.append(conn[offsets[c_i] : offsets[c_i + 1]].tolist())
            else:
                raw_cells = read_ints(size)
                if kw in ("POLYGONS", "CELLS", "TRIANGLE_STRIPS"):
                    cpos = 0
                    for _ in range(n_items):
                        if cpos >= len(raw_cells):
                            break
                        k = int(raw_cells[cpos])
                        cpos += 1
                        cells.append(raw_cells[cpos : cpos + k].tolist())
                        cpos += k
        elif kw == "CELL_TYPES":
            n = int(tokens[pos])
            pos += 1 + n
        elif kw in ("POINT_DATA", "CELL_DATA"):
            section = kw
            section_n = int(tokens[pos])
            pos += 1
        elif kw == "VECTORS" and section is not None:
            name = tokens[pos]
            pos += 2  # name + dtype
            vectors[section][name] = read_floats(3 * section_n).reshape(section_n, 3)
        elif kw == "NORMALS" and section is not None:
            pos += 2 + 3 * section_n
        elif kw == "TENSORS" and section is not None:
            pos += 2 + 9 * section_n
        elif kw == "TCOORDS" and section is not None:
            dim = int(tokens[pos + 1])
            pos += 3 + dim * section_n
        elif kw == "SCALARS" and section is not None:
            name = tokens[pos]
            pos += 2  # name + dtype
            ncomp = 1
            if pos < ntok and tokens[pos].upper() != "LOOKUP_TABLE":
                try:
                    ncomp = int(tokens[pos])
                    pos += 1
                except ValueError:
                    ncomp = 1
            if pos < ntok and tokens[pos].upper() == "LOOKUP_TABLE":
                pos += 2  # LOOKUP_TABLE <table_name>
            arr = read_floats(ncomp * section_n)
            if ncomp == 1:
                scalars[section][name] = arr
            elif ncomp in (2, 3):
                vectors[section][name] = arr.reshape(section_n, ncomp)
        elif kw == "COLOR_SCALARS" and section is not None:
            nvals = int(tokens[pos + 1])
            pos += 2 + nvals * section_n
        elif kw == "LOOKUP_TABLE":
            size = int(tokens[pos + 1])
            pos += 2 + 4 * size
        elif kw == "FIELD" and section is not None:
            n_arrays = int(tokens[pos + 1])
            pos += 2
            for _ in range(n_arrays):
                if pos + 4 > ntok:
                    break
                arr_name = tokens[pos]
                ncomp = int(tokens[pos + 1])
                ntuples = int(tokens[pos + 2])
                pos += 4  # name, ncomp, ntuples, dtype
                arr = read_floats(ncomp * ntuples)
                if ntuples == section_n:
                    if ncomp in (2, 3):
                        vectors[section][arr_name] = arr.reshape(ntuples, ncomp)
                    elif ncomp == 1:
                        scalars[section][arr_name] = arr
        elif kw == "METADATA":
            # Skip optional VTK metadata blocks if encountered
            while pos < ntok and tokens[pos].upper() not in (
                "POINT_DATA", "CELL_DATA", "VECTORS", "SCALARS", "FIELD", "NORMALS", "TENSORS",
            ):
                pos += 1
        else:
            # Unknown token: advance safely
            continue

    if dataset is None:
        raise ValueError(f"{p}: missing DATASET declaration")

    sec, vel = _pick_vtk_velocity(vectors, scalars, field)

    # Resolve coordinates matching either POINT_DATA or CELL_DATA
    if dataset == "STRUCTURED_POINTS":
        if dims is None:
            raise ValueError(f"{p}: STRUCTURED_POINTS missing DIMENSIONS")
        nx, ny, nz = dims
        xs = origin[0] + np.arange(nx, dtype=np.float64) * spacing[0]
        ys = origin[1] + np.arange(ny, dtype=np.float64) * spacing[1]
        zs = origin[2] + np.arange(nz, dtype=np.float64) * spacing[2]
        if sec == "POINT_DATA":
            Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
            coords = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
        else:
            coords = _structured_cell_centres_from_axes(xs, ys, zs)
    elif dataset == "RECTILINEAR_GRID":
        if x_coords is None or y_coords is None or z_coords is None:
            raise ValueError(f"{p}: RECTILINEAR_GRID missing coordinate arrays")
        if sec == "POINT_DATA":
            Z, Y, X = np.meshgrid(z_coords, y_coords, x_coords, indexing="ij")
            coords = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
        else:
            coords = _structured_cell_centres_from_axes(x_coords, y_coords, z_coords)
    elif dataset == "STRUCTURED_GRID":
        if points is None or dims is None:
            raise ValueError(f"{p}: STRUCTURED_GRID missing POINTS or DIMENSIONS")
        coords = points if sec == "POINT_DATA" else _structured_cell_centres_from_points(points, dims)
    elif dataset in ("POLYDATA", "UNSTRUCTURED_GRID"):
        if points is None:
            raise ValueError(f"{p}: {dataset} missing POINTS")
        if sec == "POINT_DATA":
            coords = points
        else:
            if not cells:
                raise ValueError(f"{p}: velocity is in CELL_DATA but no POLYGONS/CELLS were found")
            coords = _vtk_cell_centres(points, cells)
    else:
        raise ValueError(f"{p}: unsupported VTK DATASET {dataset!r}")

    if len(coords) != len(vel):
        raise ValueError(f"{p}: coordinate count ({len(coords)}) != velocity count ({len(vel)})")

    return VelocitySnapshot(
        x=coords[:, 0],
        y=coords[:, 1],
        z=coords[:, 2],
        u=vel[:, 0],
        v=vel[:, 1],
        w=vel[:, 2] if vel.shape[1] >= 3 else None,
        t=t,
    ).finite_only()


# --------------------------------------------------------------------------- NPZ / NPY / HDF5 readers
def _extract_from_mapping(
    data: dict,
    *,
    t: float = 0.0,
    field: Optional[str] = None,
    spacing: Optional[float] = None,
) -> list[VelocitySnapshot]:
    keys = set(data.keys())
    lower_map = {k.lower(): k for k in keys}

    # Layout 1: GridWind-style (x, y, u, v[, t]) where u, v are (nt, ny, nx) or (ny, nx)
    if {"x", "y", "u", "v"} <= lower_map.keys():
        x = np.asarray(data[lower_map["x"]], dtype=np.float64)
        y = np.asarray(data[lower_map["y"]], dtype=np.float64)
        u = np.asarray(data[lower_map["u"]], dtype=np.float64)
        v = np.asarray(data[lower_map["v"]], dtype=np.float64)
        z = np.asarray(data[lower_map["z"]], dtype=np.float64) if "z" in lower_map else None
        if x.ndim == 1 and y.ndim == 1 and u.ndim in (2, 3) and v.shape == u.shape:
            if u.ndim == 2 and u.shape == (len(y), len(x)):
                u = u[None, ...]
                v = v[None, ...]
                ts = np.array([t], dtype=np.float64)
            elif u.ndim == 3 and u.shape[1:] == (len(y), len(x)):
                ts = (
                    np.atleast_1d(np.asarray(data[lower_map["t"]], dtype=np.float64))
                    if "t" in lower_map
                    else np.arange(u.shape[0], dtype=np.float64)
                )
            else:
                ts = None
            if ts is not None:
                X, Y = np.meshgrid(x, y)
                snaps = []
                for ti, ui, vi in zip(ts, u, v):
                    snaps.append(
                        VelocitySnapshot(x=X.ravel(), y=Y.ravel(), u=ui.ravel(), v=vi.ravel(), t=float(ti)).finite_only()
                    )
                return snaps
        # Otherwise treat as matching point arrays (1D or ND)
        return [
            VelocitySnapshot(x=x, y=y, z=z, u=u, v=v, t=t).finite_only()
        ]

    # Layout 2: 3D velocity lattice, e.g. u of shape (3, nx, ny, nz) or (nx, ny, nz, 3)
    vel_key = None
    if field is not None and field.lower() in lower_map:
        vel_key = lower_map[field.lower()]
    else:
        for cand in _VEL_NAME_PREF:
            if cand in lower_map:
                vel_key = lower_map[cand]
                break

    if vel_key is not None:
        vel = np.asarray(data[vel_key], dtype=np.float64)
        if vel.ndim == 4 and (vel.shape[0] in (2, 3) or vel.shape[-1] in (2, 3)):
            if vel.shape[0] in (2, 3) and vel.shape[-1] not in (2, 3):
                # (3, nx, ny, nz) -> (nx, ny, nz, 3)
                vel = np.moveaxis(vel, 0, -1)
            nx, ny, nz, ncomp = vel.shape
            dx = float(spacing) if spacing is not None else float(
                data[lower_map["dx"]] if "dx" in lower_map else (
                    data[lower_map["spacing"]] if "spacing" in lower_map else 1.0
                )
            )
            xs = np.asarray(data[lower_map["x"]], dtype=np.float64) if "x" in lower_map else np.arange(nx, dtype=np.float64) * dx
            ys = np.asarray(data[lower_map["y"]], dtype=np.float64) if "y" in lower_map else np.arange(ny, dtype=np.float64) * dx
            zs = np.asarray(data[lower_map["z"]], dtype=np.float64) if "z" in lower_map else np.arange(nz, dtype=np.float64) * dx
            X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
            mask = np.ones((nx, ny, nz), dtype=bool)
            if "labels" in lower_map:
                labels = np.asarray(data[lower_map["labels"]])
                if labels.shape == mask.shape:
                    mask &= labels == 0
            for mkey in ("valid", "fluid", "mask"):
                if mkey in lower_map:
                    m = np.asarray(data[lower_map[mkey]], dtype=bool)
                    if m.shape == mask.shape:
                        mask &= m
            return [
                VelocitySnapshot(
                    x=X[mask],
                    y=Y[mask],
                    z=Z[mask],
                    u=vel[..., 0][mask],
                    v=vel[..., 1][mask],
                    w=vel[..., 2][mask] if ncomp >= 3 else None,
                    t=t,
                ).finite_only()
            ]

        # Layout 3: Point-cloud dict with points/coords/cell_centres + velocity array
        pts_key = next((lower_map[k] for k in ("points", "coords", "cell_centres", "xyz", "xy") if k in lower_map), None)
        if pts_key is not None:
            pts = np.asarray(data[pts_key], dtype=np.float64)
            if pts.ndim == 2 and pts.shape[1] >= 2 and vel.ndim == 2 and vel.shape[0] == pts.shape[0]:
                return [
                    VelocitySnapshot(
                        x=pts[:, 0],
                        y=pts[:, 1],
                        z=pts[:, 2] if pts.shape[1] >= 3 else None,
                        u=vel[:, 0],
                        v=vel[:, 1],
                        w=vel[:, 2] if vel.shape[1] >= 3 else None,
                        t=t,
                    ).finite_only()
                ]

    raise ValueError(f"Unrecognised snapshot keys {sorted(keys)}; expected (x, y, u, v), 3D lattice u, or (points, U)")


def read_npz_snapshot(
    path: str | os.PathLike,
    *,
    t: float = 0.0,
    field: Optional[str] = None,
    spacing: Optional[float] = None,
) -> list[VelocitySnapshot]:
    """Read one or more :class:`VelocitySnapshot` slices from an ``.npz`` or ``.npy`` file."""
    p = Path(path)
    if p.suffix.lower() == ".npy":
        obj = np.load(p, allow_pickle=True)
        if obj.ndim == 0 and isinstance(obj.item(), dict):
            return _extract_from_mapping(obj.item(), t=t, field=field, spacing=spacing)
        arr = np.asarray(obj, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 4:
            raise ValueError(f"{p}: expected 2D array with >= 4 columns, got shape {arr.shape}")
        if arr.shape[1] == 4:
            return [VelocitySnapshot(x=arr[:, 0], y=arr[:, 1], u=arr[:, 2], v=arr[:, 3], t=t).finite_only()]
        if arr.shape[1] == 5:
            return [VelocitySnapshot(x=arr[:, 0], y=arr[:, 1], z=arr[:, 2], u=arr[:, 3], v=arr[:, 4], t=t).finite_only()]
        return [
            VelocitySnapshot(
                x=arr[:, 0], y=arr[:, 1], z=arr[:, 2], u=arr[:, 3], v=arr[:, 4], w=arr[:, 5], t=t
            ).finite_only()
        ]

    with np.load(p, allow_pickle=False) as npz:
        data = {k: npz[k] for k in npz.files}
    return _extract_from_mapping(data, t=t, field=field, spacing=spacing)


def read_h5_snapshot(
    path: str | os.PathLike,
    *,
    t: float = 0.0,
    field: Optional[str] = None,
    spacing: Optional[float] = None,
) -> list[VelocitySnapshot]:
    """Read velocity snapshot(s) from an HDF5 file (optional; requires ``h5py``)."""
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "Reading HDF5 (.h5/.hdf5) CFD files requires the optional 'h5py' package."
        ) from exc

    p = Path(path)
    with h5py.File(p, "r") as h:
        # Packed OpenFOAM run layout: /mesh/cell_centres + /fields/UMean (or /fields/U)
        if "mesh" in h and "cell_centres" in h["mesh"] and "fields" in h:
            pts = np.asarray(h["mesh"]["cell_centres"][()], dtype=np.float64)
            fgrp = h["fields"]
            fkeys = {k.lower(): k for k in fgrp.keys()}
            chosen = None
            if field is not None and field.lower() in fkeys:
                chosen = fkeys[field.lower()]
            else:
                for cand in ("umean", "u", "velocity", "vel"):
                    if cand in fkeys:
                        chosen = fkeys[cand]
                        break
            if chosen is None:
                raise ValueError(f"{p}: no velocity field in /fields (found {list(fgrp.keys())})")
            vel = np.asarray(fgrp[chosen][()], dtype=np.float64)
            return [
                VelocitySnapshot(
                    x=pts[:, 0],
                    y=pts[:, 1],
                    z=pts[:, 2] if pts.shape[1] >= 3 else None,
                    u=vel[:, 0],
                    v=vel[:, 1],
                    w=vel[:, 2] if vel.shape[1] >= 3 else None,
                    t=t,
                ).finite_only()
            ]

        # Flat HDF5 layout
        data = {k: h[k][()] for k in h.keys() if isinstance(h[k], h5py.Dataset)}
        return _extract_from_mapping(data, t=t, field=field, spacing=spacing)


def read_cfd_snapshot(
    path: str | os.PathLike,
    *,
    t: float = 0.0,
    field: Optional[str] = None,
    spacing: Optional[float] = None,
    columns: Optional[dict[str, str | int]] = None,
) -> list[VelocitySnapshot]:
    """Dispatch to the appropriate reader based on file extension."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".vtk":
        return [read_vtk_snapshot(p, t=t, field=field)]
    if ext in (".npz", ".npy"):
        return read_npz_snapshot(p, t=t, field=field, spacing=spacing)
    if ext in (".h5", ".hdf5"):
        return read_h5_snapshot(p, t=t, field=field, spacing=spacing)
    if ext in (".csv", ".tsv", ".raw", ".dat", ".xy", ".txt"):
        return [read_table_snapshot(p, t=t, columns=columns)]
    # Fallback: sniff VTK header, otherwise try table reader
    with p.open("rb") as fh:
        head = fh.read(32)
    if head.lower().startswith(b"# vtk datafile"):
        return [read_vtk_snapshot(p, t=t, field=field)]
    return [read_table_snapshot(p, t=t, columns=columns)]


# --------------------------------------------------------------------------- source discovery
def _select_file_in_time_dir(tdir: Path, pattern: Optional[str]) -> Optional[Path]:
    files = sorted(
        f for f in tdir.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if pattern:
        files = [f for f in files if fnmatch.fnmatch(f.name, pattern)]
    if not files:
        return None
    if len(files) == 1:
        return files[0]
    # Prefer files whose stem mentions velocity (e.g. U_zPlane.raw over p_zPlane.raw)
    vel_matches = [
        f for f in files
        if any(tok in re.split(r"[^a-z0-9]+", f.stem.lower()) for tok in _VEL_NAME_PREF)
    ]
    if len(vel_matches) == 1:
        return vel_matches[0]
    raise ValueError(
        f"Multiple candidate CFD files in {tdir}: {[f.name for f in files]}. "
        "Pass pattern=... (e.g. pattern='*_U.raw') to select one."
    )


def _infer_time_from_name(path: Path) -> Optional[float]:
    matches = _FILENAME_NUM_RE.findall(path.stem)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def _natural_sort_key(path: Path) -> tuple:
    parts = re.split(r"(\d+(?:\.\d+)?)", path.name)
    out = []
    for part in parts:
        if re.fullmatch(r"\d+(?:\.\d+)?", part):
            out.append((0, float(part)))
        else:
            out.append((1, part.lower()))
    return tuple(out)


def discover_cfd_sources(
    src: str | os.PathLike | Sequence[str | os.PathLike],
    *,
    pattern: Optional[str] = None,
) -> list[tuple[Path, Optional[float]]]:
    """Resolve a file, glob, list of paths, or OpenFOAM ``postProcessing`` directory into
    ordered ``[(path, inferred_time), ...]`` pairs."""
    if isinstance(src, (str, os.PathLike)):
        src_str = os.fspath(src)
        if any(ch in src_str for ch in ("*", "?", "[")):
            matched = [Path(m) for m in glob.glob(src_str, recursive=True) if os.path.isfile(m)]
            if not matched:
                raise FileNotFoundError(f"No CFD files matched pattern {src_str!r}")
            # If parent dirs are numeric (OpenFOAM postProcessing/*/*.raw), sort by parent float
            if all(_NUM_DIR_RE.match(p.parent.name) for p in matched):
                matched.sort(key=lambda p: (float(p.parent.name), p.name))
                return [(p, float(p.parent.name)) for p in matched]
            matched.sort(key=_natural_sort_key)
            return [(p, _infer_time_from_name(p)) for p in matched]

        p = Path(src_str)
        if not p.exists():
            raise FileNotFoundError(f"CFD input path does not exist: {p}")
        if p.is_file():
            return [(p, None)]

        # Directory: descend through postProcessing/ if given an OpenFOAM case root
        if (p / "postProcessing").is_dir() and not any(_NUM_DIR_RE.match(c.name) for c in p.iterdir() if c.is_dir()):
            p = p / "postProcessing"

        # If this directory has a single non-numeric subdir and no files, descend (e.g. postProcessing/<sample>)
        subdirs = sorted(c for c in p.iterdir() if c.is_dir())
        num_dirs = [d for d in subdirs if _NUM_DIR_RE.match(d.name)]
        if not num_dirs and len(subdirs) == 1 and not any(
            c.is_file() and c.suffix.lower() in SUPPORTED_EXTENSIONS for c in p.iterdir()
        ):
            p = subdirs[0]
            subdirs = sorted(c for c in p.iterdir() if c.is_dir())
            num_dirs = [d for d in subdirs if _NUM_DIR_RE.match(d.name)]

        # OpenFOAM time-directory tree: <sample>/<time>/<file>
        if num_dirs:
            num_dirs.sort(key=lambda d: float(d.name))
            found: list[tuple[Path, Optional[float]]] = []
            for tdir in num_dirs:
                chosen = _select_file_in_time_dir(tdir, pattern)
                if chosen is not None:
                    found.append((chosen, float(tdir.name)))
            if not found:
                raise FileNotFoundError(
                    f"No supported CFD files found under numeric time directories in {p}"
                )
            return found

        # Flat directory of snapshot files
        files = sorted(
            (
                f for f in p.iterdir()
                if f.is_file()
                and f.suffix.lower() in SUPPORTED_EXTENSIONS
                and (pattern is None or fnmatch.fnmatch(f.name, pattern))
            ),
            key=_natural_sort_key,
        )
        if not files:
            raise FileNotFoundError(f"No supported CFD files found in directory {p}")
        return [(f, _infer_time_from_name(f)) for f in files]

    # Sequence of paths (each element may itself be a path or glob)
    out: list[tuple[Path, Optional[float]]] = []
    for item in src:
        out.extend(discover_cfd_sources(item, pattern=pattern))
    if not out:
        raise ValueError("Empty CFD input list")
    return out


# --------------------------------------------------------------------------- slicing, transforms & gridding
def slice_snapshot_height(
    snap: VelocitySnapshot,
    z_slice: Optional[float],
    z_tol: Optional[float] = None,
) -> VelocitySnapshot:
    """Filter a 3D snapshot to points near height ``z_slice`` (m)."""
    if z_slice is None or snap.z is None:
        return snap
    z = snap.z
    if len(z) == 0:
        raise ValueError("Cannot height-slice an empty snapshot")
    z_slice = float(z_slice)
    dz = np.abs(z - z_slice)

    if z_tol is not None:
        if z_tol < 0:
            raise ValueError(f"z_tol must be non-negative, got {z_tol}")
        mask = dz <= float(z_tol)
        if not np.any(mask):
            raise ValueError(
                f"No points within z={z_slice} +/- {z_tol} m "
                f"(available z range: [{float(z.min()):.3f}, {float(z.max()):.3f}])"
            )
    else:
        # Check for discrete horizontal layers first (structured grids / sampled planes)
        uniq_z = np.unique(np.round(z, 5))
        nearest_z = float(uniq_z[int(np.argmin(np.abs(uniq_z - z_slice)))])
        plane_mask = np.abs(z - nearest_z) <= 1e-4
        if len(uniq_z) < max(4, len(z) // 4) and int(plane_mask.sum()) >= 4:
            mask = plane_mask
        else:
            # Scattered 3D cloud: select a thin adaptive slab around z_slice
            z_span = max(float(z.max() - z.min()), 1e-3)
            min_pts = min(len(z), max(16, int(round(len(z) ** (2.0 / 3.0)))))
            order = np.argsort(dz)
            kth_dz = float(dz[order[min_pts - 1]])
            tol = max(kth_dz, 0.02 * z_span)
            mask = dz <= tol

    return VelocitySnapshot(
        x=snap.x[mask],
        y=snap.y[mask],
        z=snap.z[mask],
        u=snap.u[mask],
        v=snap.v[mask],
        w=snap.w[mask] if snap.w is not None else None,
        t=snap.t,
    )


def transform_snapshot(
    snap: VelocitySnapshot,
    *,
    origin: tuple[float, float] = (0.0, 0.0),
    rotate_deg: float = 0.0,
    scale: float = 1.0,
) -> VelocitySnapshot:
    """Shift coordinates by ``origin``, rotate coordinates and velocity CCW by ``rotate_deg``,
    and scale velocity magnitude by ``scale``."""
    x = snap.x - float(origin[0])
    y = snap.y - float(origin[1])
    u = snap.u * float(scale)
    v = snap.v * float(scale)
    if rotate_deg != 0.0:
        ang = math.radians(float(rotate_deg))
        ca, sa = math.cos(ang), math.sin(ang)
        x, y = x * ca - y * sa, x * sa + y * ca
        u, v = u * ca - v * sa, u * sa + v * ca
    return VelocitySnapshot(
        x=x,
        y=y,
        z=snap.z,
        u=u,
        v=v,
        w=snap.w * float(scale) if snap.w is not None else None,
        t=snap.t,
    )


def _detect_rectilinear_grid(
    x: np.ndarray, y: np.ndarray, u: np.ndarray, v: np.ndarray
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """If ``(x, y)`` forms a complete 2D rectilinear grid, return ``(ux, uy, U2d, V2d)``."""
    n = len(x)
    if n < 4:
        return None
    x_span = float(x.max() - x.min())
    y_span = float(y.max() - y.min())
    if x_span <= 0.0 or y_span <= 0.0:
        return None
    xtol = 1e-6 * max(1.0, x_span)
    ytol = 1e-6 * max(1.0, y_span)

    qx = np.round(x / xtol).astype(np.int64)
    qy = np.round(y / ytol).astype(np.int64)
    uqx, ix = np.unique(qx, return_inverse=True)
    uqy, iy = np.unique(qy, return_inverse=True)
    nx_s, ny_s = len(uqx), len(uqy)
    if nx_s < 2 or ny_s < 2 or nx_s * ny_s != n:
        return None

    counts = np.zeros((ny_s, nx_s), dtype=np.int32)
    np.add.at(counts, (iy, ix), 1)
    if not np.all(counts == 1):
        return None

    ux = np.zeros(nx_s, dtype=np.float64)
    uy = np.zeros(ny_s, dtype=np.float64)
    np.add.at(ux, ix, x)
    np.add.at(uy, iy, y)
    ux /= ny_s
    uy /= nx_s
    if np.max(np.abs(x - ux[ix])) > 2.0 * xtol or np.max(np.abs(y - uy[iy])) > 2.0 * ytol:
        return None

    U2d = np.empty((ny_s, nx_s), dtype=np.float64)
    V2d = np.empty((ny_s, nx_s), dtype=np.float64)
    U2d[iy, ix] = u
    V2d[iy, ix] = v
    return ux, uy, U2d, V2d


def _bilinear_rectilinear(
    ux: np.ndarray, uy: np.ndarray, field: np.ndarray, gx: np.ndarray, gy: np.ndarray
) -> np.ndarray:
    """Exact separable bilinear interpolation of ``field(ny_s, nx_s)`` onto ``(gy, gx)`` with edge clamping."""
    fx = np.interp(gx, ux, np.arange(len(ux), dtype=np.float64))
    fy = np.interp(gy, uy, np.arange(len(uy), dtype=np.float64))
    i0 = np.clip(np.floor(fx).astype(np.int64), 0, len(ux) - 2)
    j0 = np.clip(np.floor(fy).astype(np.int64), 0, len(uy) - 2)
    wx = (fx - i0)[None, :]
    wy = (fy - j0)[:, None]
    f00 = field[j0[:, None], i0[None, :]]
    f01 = field[j0[:, None], (i0 + 1)[None, :]]
    f10 = field[(j0 + 1)[:, None], i0[None, :]]
    f11 = field[(j0 + 1)[:, None], (i0 + 1)[None, :]]
    return (f00 * (1.0 - wx) + f01 * wx) * (1.0 - wy) + (f10 * (1.0 - wx) + f11 * wx) * wy


def _decimate_dense_cloud(
    x: np.ndarray, y: np.ndarray, u: np.ndarray, v: np.ndarray,
    gx: np.ndarray, gy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compress a very large scattered cloud onto a ``(2*ny, 2*nx)`` centroid raster so pure-NumPy
    k-NN IDW stays fast and low-memory while preserving exact bin centroids."""
    bx = max(8, 2 * len(gx))
    by = max(8, 2 * len(gy))
    x0, x1 = float(gx[0]), float(gx[-1])
    y0, y1 = float(gy[0]), float(gy[-1])
    pad_x = 0.05 * max(x1 - x0, 1.0)
    pad_y = 0.05 * max(y1 - y0, 1.0)
    keep = (x >= x0 - pad_x) & (x <= x1 + pad_x) & (y >= y0 - pad_y) & (y <= y1 + pad_y)
    if int(keep.sum()) >= 16:
        x, y, u, v = x[keep], y[keep], u[keep], v[keep]

    ix = np.clip(np.floor((x - (x0 - pad_x)) / max((x1 - x0) + 2 * pad_x, 1e-9) * bx).astype(np.int64), 0, bx - 1)
    iy = np.clip(np.floor((y - (y0 - pad_y)) / max((y1 - y0) + 2 * pad_y, 1e-9) * by).astype(np.int64), 0, by - 1)
    cell = iy * bx + ix
    nbins = bx * by
    cnt = np.bincount(cell, minlength=nbins)
    occ = cnt > 0
    c = cnt[occ].astype(np.float64)
    rx = np.bincount(cell, weights=x, minlength=nbins)[occ] / c
    ry = np.bincount(cell, weights=y, minlength=nbins)[occ] / c
    ru = np.bincount(cell, weights=u, minlength=nbins)[occ] / c
    rv = np.bincount(cell, weights=v, minlength=nbins)[occ] / c
    return rx, ry, ru, rv


def _knn_idw_grid(
    x: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    *,
    k: int = 8,
    power: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Chunked pure-NumPy k-nearest-neighbour inverse-distance-weighted gridding."""
    if len(x) > 8192 and len(x) > 4 * len(gx) * len(gy):
        x, y, u, v = _decimate_dense_cloud(x, y, u, v, gx, gy)

    X, Y = np.meshgrid(gx, gy)
    tx = X.ravel()
    ty = Y.ravel()
    n_pts = len(x)
    n_tgt = len(tx)
    kk = min(max(1, int(k)), n_pts)

    # Normalise distances so anisotropic domains don't distort nearest neighbours
    sx = max(float(gx[-1] - gx[0]), 1e-9)
    sy = max(float(gy[-1] - gy[0]), 1e-9)
    xn, yn = x / sx, y / sy
    txn, tyn = tx / sx, ty / sy

    u_out = np.empty(n_tgt, dtype=np.float64)
    v_out = np.empty(n_tgt, dtype=np.float64)
    chunk = max(32, min(512, 2_000_000 // max(n_pts, 1)))

    for start in range(0, n_tgt, chunk):
        stop = min(n_tgt, start + chunk)
        dx = txn[start:stop, None] - xn[None, :]
        dy = tyn[start:stop, None] - yn[None, :]
        d2 = dx * dx + dy * dy
        if kk == 1:
            idx = np.argmin(d2, axis=1)
            u_out[start:stop] = u[idx]
            v_out[start:stop] = v[idx]
            continue

        if kk < n_pts:
            idx = np.argpartition(d2, kk - 1, axis=1)[:, :kk]
            d2_k = np.take_along_axis(d2, idx, axis=1)
        else:
            idx = np.broadcast_to(np.arange(n_pts, dtype=np.int64), (stop - start, n_pts))
            d2_k = d2

        exact = d2_k <= 1e-24
        has_exact = np.any(exact, axis=1)
        # Avoid divide-by-zero for exact hits
        safe_d2 = np.where(exact, 1.0, d2_k)
        w = safe_d2 ** (-0.5 * power)
        w = np.where(has_exact[:, None], exact.astype(np.float64), w)
        w_sum = np.sum(w, axis=1)
        u_out[start:stop] = np.sum(w * u[idx], axis=1) / w_sum
        v_out[start:stop] = np.sum(w * v[idx], axis=1) / w_sum

    return u_out.reshape(len(gy), len(gx)), v_out.reshape(len(gy), len(gx))


def resample_to_grid(
    snapshot: VelocitySnapshot,
    *,
    nx: int = 64,
    ny: int = 64,
    gx: Optional[np.ndarray] = None,
    gy: Optional[np.ndarray] = None,
    xlim: Optional[tuple[float, float]] = None,
    ylim: Optional[tuple[float, float]] = None,
    z_slice: Optional[float] = None,
    z_tol: Optional[float] = None,
    origin: tuple[float, float] = (0.0, 0.0),
    rotate_deg: float = 0.0,
    scale: float = 1.0,
    method: str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Slice, transform, and resample one :class:`VelocitySnapshot` onto a regular ``(ny, nx)`` grid.

    Returns ``(gx, gy, U, V)`` where ``U, V`` have shape ``(ny, nx)``.
    """
    if method not in ("auto", "linear", "idw", "nearest"):
        raise ValueError(f"Unknown resampling method {method!r}; choose auto, linear, idw, or nearest")

    snap = slice_snapshot_height(snapshot.finite_only(), z_slice=z_slice, z_tol=z_tol)
    snap = transform_snapshot(snap, origin=origin, rotate_deg=rotate_deg, scale=scale)
    if len(snap.x) == 0:
        raise ValueError("No finite velocity samples available for gridding")

    if gx is None:
        if nx < 2:
            raise ValueError(f"nx must be >= 2, got {nx}")
        x0, x1 = (float(xlim[0]), float(xlim[1])) if xlim is not None else (float(snap.x.min()), float(snap.x.max()))
        if not x1 > x0:
            raise ValueError(f"Degenerate x domain [{x0}, {x1}]; cannot build 2D grid")
        gx = np.linspace(x0, x1, int(nx), dtype=np.float64)
    else:
        gx = np.asarray(gx, dtype=np.float64)

    if gy is None:
        if ny < 2:
            raise ValueError(f"ny must be >= 2, got {ny}")
        y0, y1 = (float(ylim[0]), float(ylim[1])) if ylim is not None else (float(snap.y.min()), float(snap.y.max()))
        if not y1 > y0:
            raise ValueError(f"Degenerate y domain [{y0}, {y1}]; cannot build 2D grid")
        gy = np.linspace(y0, y1, int(ny), dtype=np.float64)
    else:
        gy = np.asarray(gy, dtype=np.float64)

    # Fast exact path when source points already sit on a complete rectilinear 2D grid
    if method in ("auto", "linear"):
        rect = _detect_rectilinear_grid(snap.x, snap.y, snap.u, snap.v)
        if rect is not None:
            ux, uy, U2d, V2d = rect
            return (
                gx,
                gy,
                _bilinear_rectilinear(ux, uy, U2d, gx, gy),
                _bilinear_rectilinear(ux, uy, V2d, gx, gy),
            )

    # Optional SciPy Delaunay linear interpolation (with nearest fill outside convex hull)
    if method in ("auto", "linear"):
        try:
            from scipy.interpolate import griddata
        except ImportError:
            griddata = None
        if griddata is not None and len(snap.x) >= 3:
            pts = np.column_stack([snap.x, snap.y])
            X, Y = np.meshgrid(gx, gy)
            U = griddata(pts, snap.u, (X, Y), method="linear")
            V = griddata(pts, snap.v, (X, Y), method="linear")
            nan_mask = ~np.isfinite(U) | ~np.isfinite(V)
            if np.any(nan_mask):
                Un = griddata(pts, snap.u, (X[nan_mask], Y[nan_mask]), method="nearest")
                Vn = griddata(pts, snap.v, (X[nan_mask], Y[nan_mask]), method="nearest")
                U = np.where(nan_mask, np.nan_to_num(U), U)
                V = np.where(nan_mask, np.nan_to_num(V), V)
                U[nan_mask] = Un
                V[nan_mask] = Vn
            return gx, gy, np.asarray(U, dtype=np.float64), np.asarray(V, dtype=np.float64)

    if method == "nearest":
        U, V = _knn_idw_grid(snap.x, snap.y, snap.u, snap.v, gx, gy, k=1)
        return gx, gy, U, V

    U, V = _knn_idw_grid(snap.x, snap.y, snap.u, snap.v, gx, gy, k=8, power=2.0)
    return gx, gy, U, V


# --------------------------------------------------------------------------- validation & high-level API
def validate_grid_wind_npz(path_or_data: str | os.PathLike | dict) -> dict:
    """Validate a :class:`seastate.wind.GridWind` ``.npz`` file or dict and return a summary.

    Raises :class:`ValueError` if any array is missing, non-finite, non-monotonic, or has an
    incompatible shape.
    """
    if isinstance(path_or_data, dict):
        data = path_or_data
    else:
        p = Path(path_or_data)
        if not p.exists():
            raise FileNotFoundError(f"GridWind file does not exist: {p}")
        with np.load(p, allow_pickle=False) as npz:
            data = {k: npz[k] for k in npz.files}

    required = ("x", "y", "t", "u", "v")
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError(f"GridWind data missing required arrays: {missing}")

    x = np.asarray(data["x"], dtype=np.float64)
    y = np.asarray(data["y"], dtype=np.float64)
    t = np.atleast_1d(np.asarray(data["t"], dtype=np.float64))
    u = np.asarray(data["u"], dtype=np.float64)
    v = np.asarray(data["v"], dtype=np.float64)

    if x.ndim != 1 or len(x) < 2:
        raise ValueError(f"'x' must be a 1D array of length >= 2, got shape {x.shape}")
    if y.ndim != 1 or len(y) < 2:
        raise ValueError(f"'y' must be a 1D array of length >= 2, got shape {y.shape}")
    if t.ndim != 1 or len(t) < 1:
        raise ValueError(f"'t' must be a 1D array of length >= 1, got shape {t.shape}")

    for name, arr in (("x", x), ("y", y), ("t", t), ("u", u), ("v", v)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"GridWind array {name!r} contains non-finite values (NaN or Inf)")

    if not np.all(np.diff(x) > 0):
        raise ValueError("'x' coordinates must be strictly increasing")
    if not np.all(np.diff(y) > 0):
        raise ValueError("'y' coordinates must be strictly increasing")
    if len(t) > 1 and not np.all(np.diff(t) > 0):
        raise ValueError("'t' timestamps must be strictly increasing")

    expected = (len(t), len(y), len(x))
    if u.shape != expected or v.shape != expected:
        raise ValueError(f"'u' and 'v' must have shape {expected}, got u={u.shape}, v={v.shape}")

    speed = np.hypot(u, v)
    mu, mv = float(u.mean()), float(v.mean())
    base_speed = float(math.hypot(mu, mv))
    base_dir = math.atan2(-mv, -mu) if base_speed > 0.0 else 0.0

    return {
        "nt": len(t),
        "ny": len(y),
        "nx": len(x),
        "xlim": (float(x[0]), float(x[-1])),
        "ylim": (float(y[0]), float(y[-1])),
        "t_range": (float(t[0]), float(t[-1])),
        "mean_speed": float(speed.mean()),
        "min_speed": float(speed.min()),
        "max_speed": float(speed.max()),
        "base_speed": base_speed,
        "base_direction_deg": float(math.degrees(base_dir)),
    }


def load_cfd_grid(
    src: str | os.PathLike | Sequence[str | os.PathLike],
    *,
    nx: int = 64,
    ny: int = 64,
    xlim: Optional[tuple[float, float]] = None,
    ylim: Optional[tuple[float, float]] = None,
    z_slice: Optional[float] = None,
    z_tol: Optional[float] = None,
    origin: tuple[float, float] = (0.0, 0.0),
    rotate_deg: float = 0.0,
    scale: float = 1.0,
    times: Optional[Sequence[float]] = None,
    dt: Optional[float] = None,
    method: str = "auto",
    field: Optional[str] = None,
    pattern: Optional[str] = None,
    spacing: Optional[float] = None,
    columns: Optional[dict[str, str | int]] = None,
    dtype: str = "float32",
) -> dict[str, np.ndarray]:
    """Load CFD velocity output(s) and return a validated ``GridWind`` data dict
    ``{"x", "y", "t", "u", "v"}``."""
    sources = discover_cfd_sources(src, pattern=pattern)
    snapshots: list[VelocitySnapshot] = []
    inferred_times: list[Optional[float]] = []

    for path, t_dir in sources:
        loaded = read_cfd_snapshot(
            path,
            t=0.0 if t_dir is None else float(t_dir),
            field=field,
            spacing=spacing,
            columns=columns,
        )
        for snap in loaded:
            snapshots.append(snap)
            inferred_times.append(t_dir if len(loaded) == 1 else snap.t)

    if not snapshots:
        raise ValueError("No CFD snapshots loaded")

    nt = len(snapshots)
    if times is not None:
        gt = np.asarray(times, dtype=np.float64)
        if gt.ndim != 1 or len(gt) != nt:
            raise ValueError(f"Expected {nt} timestamps in 'times', got shape {gt.shape}")
    elif dt is not None:
        if float(dt) <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        gt = np.arange(nt, dtype=np.float64) * float(dt)
    else:
        if nt == 1:
            gt = np.array([0.0 if inferred_times[0] is None else float(inferred_times[0])], dtype=np.float64)
        elif all(tv is not None for tv in inferred_times) and np.all(np.diff(inferred_times) > 0):
            gt = np.asarray(inferred_times, dtype=np.float64)
        else:
            gt = np.arange(nt, dtype=np.float64)

    # Slice and transform every snapshot first so we can compute a consistent shared bounding box
    prepared = [
        transform_snapshot(
            slice_snapshot_height(s.finite_only(), z_slice=z_slice, z_tol=z_tol),
            origin=origin,
            rotate_deg=rotate_deg,
            scale=scale,
        )
        for s in snapshots
    ]

    if xlim is None:
        x0 = min(float(s.x.min()) for s in prepared)
        x1 = max(float(s.x.max()) for s in prepared)
    else:
        x0, x1 = float(xlim[0]), float(xlim[1])
    if ylim is None:
        y0 = min(float(s.y.min()) for s in prepared)
        y1 = max(float(s.y.max()) for s in prepared)
    else:
        y0, y1 = float(ylim[0]), float(ylim[1])

    if not x1 > x0 or not y1 > y0:
        raise ValueError(f"Degenerate domain bounds xlim=({x0}, {x1}), ylim=({y0}, {y1})")

    gx = np.linspace(x0, x1, int(nx), dtype=np.float64)
    gy = np.linspace(y0, y1, int(ny), dtype=np.float64)

    out_dtype = np.dtype(dtype)
    gu = np.empty((nt, len(gy), len(gx)), dtype=out_dtype)
    gv = np.empty((nt, len(gy), len(gx)), dtype=out_dtype)

    for k, s in enumerate(prepared):
        _, _, Uk, Vk = resample_to_grid(s, gx=gx, gy=gy, method=method)
        gu[k] = Uk.astype(out_dtype, copy=False)
        gv[k] = Vk.astype(out_dtype, copy=False)

    data = {"x": gx, "y": gy, "t": gt, "u": gu, "v": gv}
    validate_grid_wind_npz(data)
    return data


def convert_cfd_to_npz(
    src: str | os.PathLike | Sequence[str | os.PathLike],
    dst: str | os.PathLike,
    *,
    nx: int = 64,
    ny: int = 64,
    xlim: Optional[tuple[float, float]] = None,
    ylim: Optional[tuple[float, float]] = None,
    z_slice: Optional[float] = None,
    z_tol: Optional[float] = None,
    origin: tuple[float, float] = (0.0, 0.0),
    rotate_deg: float = 0.0,
    scale: float = 1.0,
    times: Optional[Sequence[float]] = None,
    dt: Optional[float] = None,
    method: str = "auto",
    field: Optional[str] = None,
    pattern: Optional[str] = None,
    spacing: Optional[float] = None,
    columns: Optional[dict[str, str | int]] = None,
    dtype: str = "float32",
    verify: bool = True,
) -> dict:
    """Convert CFD velocity output(s) into a compressed ``.npz`` file readable by
    :class:`seastate.wind.GridWind`.

    Returns the validation summary dict from :func:`validate_grid_wind_npz`.
    """
    data = load_cfd_grid(
        src,
        nx=nx,
        ny=ny,
        xlim=xlim,
        ylim=ylim,
        z_slice=z_slice,
        z_tol=z_tol,
        origin=origin,
        rotate_deg=rotate_deg,
        scale=scale,
        times=times,
        dt=dt,
        method=method,
        field=field,
        pattern=pattern,
        spacing=spacing,
        columns=columns,
        dtype=dtype,
    )
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with dst_path.open("wb") as fh:
        np.savez_compressed(fh, **data)

    summary = validate_grid_wind_npz(dst_path) if verify else validate_grid_wind_npz(data)
    summary["output"] = str(dst_path)
    return summary


# --------------------------------------------------------------------------- reproducible 2D Navier-Stokes example
def _solve_2d_incompressible_wind(
    *,
    xlim: tuple[float, float] = (-300.0, 300.0),
    ylim: tuple[float, float] = (-150.0, 500.0),
    mean_speed: float = 6.2,
    mean_from_deg: float = 90.0,
    turb_rms: float = 1.15,
    duration: float = 120.0,
    dt_out: float = 10.0,
    nu: float = 2.0,
    n_spec: int = 64,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run a 2D unsteady incompressible pseudo-spectral Navier-Stokes simulation
    (vorticity-streamfunction formulation with 2/3 dealiasing and RK4 time-stepping)
    to generate divergence-free turbulent eddies and coherent gust bands advecting
    across a race course."""
    Lx = float(xlim[1] - xlim[0])
    Ly = float(ylim[1] - ylim[0])
    nx_s = int(n_spec)
    ny_s = int(n_spec)

    xs = np.linspace(xlim[0], xlim[1], nx_s, endpoint=False, dtype=np.float64)
    ys = np.linspace(ylim[0], ylim[1], ny_s, endpoint=False, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)

    kx = 2.0 * math.pi * np.fft.rfftfreq(nx_s, d=Lx / nx_s)
    ky = 2.0 * math.pi * np.fft.fftfreq(ny_s, d=Ly / ny_s)
    KX, KY = np.meshgrid(kx, ky)
    K2 = KX * KX + KY * KY
    inv_K2 = np.where(K2 > 0.0, 1.0 / np.where(K2 > 0.0, K2, 1.0), 0.0)

    # Orszag 2/3 spectral dealiasing mask
    kx_cut = (2.0 / 3.0) * (math.pi * nx_s / Lx)
    ky_cut = (2.0 / 3.0) * (math.pi * ny_s / Ly)
    dealias = (np.abs(KX) <= kx_cut) & (np.abs(KY) <= ky_cut)

    # Background mean wind blowing FROM mean_from_deg (90 deg = north -> air moves toward -y)
    from_rad = math.radians(mean_from_deg)
    u_bar = -float(mean_speed) * math.cos(from_rad)
    v_bar = -float(mean_speed) * math.sin(from_rad)

    # Multi-scale initial streamfunction: mesoscale turbulent eddies + coherent oblique gust band
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0.0, 2.0 * math.pi, size=K2.shape)
    k_mag = np.sqrt(K2)
    k_peak = 2.0 * math.pi / 220.0
    amp = np.where(
        (k_mag > 0.0) & dealias,
        (k_mag / k_peak) ** 1.5 * np.exp(-1.2 * (k_mag / k_peak) ** 2),
        0.0,
    )
    psi_hat = amp * (np.cos(phase) + 1j * np.sin(phase))
    # Enforce conjugate symmetry for real-valued physical streamfunction
    psi0 = np.fft.irfft2(psi_hat, s=(ny_s, nx_s))
    # Add coherent oblique gust-band streamfunction mode
    band = 0.65 * np.sin(2.0 * math.pi * (X / Lx + 2.0 * Y / Ly) + 0.4)
    band += 0.35 * np.cos(2.0 * math.pi * (2.0 * X / Lx - Y / Ly) - 0.7)
    psi0 = psi0 / max(float(np.std(psi0)), 1e-9) + 0.7 * band

    psi_hat = np.fft.rfft2(psi0)
    psi_hat *= dealias
    u0 = np.fft.irfft2(1j * KY * psi_hat, s=(ny_s, nx_s))
    v0 = np.fft.irfft2(-1j * KX * psi_hat, s=(ny_s, nx_s))
    rms0 = math.sqrt(float(np.mean(u0 * u0 + v0 * v0)))
    psi_hat *= float(turb_rms) / max(rms0, 1e-9)
    omega_hat = K2 * psi_hat  # -laplacian(psi) = omega -> k^2 * psi_hat

    def rhs(w_hat: np.ndarray) -> np.ndarray:
        p_hat = w_hat * inv_K2
        u = u_bar + np.fft.irfft2(1j * KY * p_hat, s=(ny_s, nx_s))
        v = v_bar + np.fft.irfft2(-1j * KX * p_hat, s=(ny_s, nx_s))
        wx = np.fft.irfft2(1j * KX * w_hat, s=(ny_s, nx_s))
        wy = np.fft.irfft2(1j * KY * w_hat, s=(ny_s, nx_s))
        adv_hat = np.fft.rfft2(u * wx + v * wy) * dealias
        return -adv_hat - float(nu) * K2 * w_hat

    def velocity_from_omega(w_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_hat = w_hat * inv_K2
        u = u_bar + np.fft.irfft2(1j * KY * p_hat, s=(ny_s, nx_s))
        v = v_bar + np.fft.irfft2(-1j * KX * p_hat, s=(ny_s, nx_s))
        return u, v

    n_out = int(round(duration / dt_out)) + 1
    dt_step = 0.5
    substeps = max(1, int(round(dt_out / dt_step)))
    dt_sub = dt_out / substeps

    ts = np.arange(n_out, dtype=np.float64) * dt_out
    us = np.empty((n_out, ny_s, nx_s), dtype=np.float64)
    vs = np.empty((n_out, ny_s, nx_s), dtype=np.float64)

    for frame in range(n_out):
        us[frame], vs[frame] = velocity_from_omega(omega_hat)
        if frame + 1 < n_out:
            for _ in range(substeps):
                k1 = rhs(omega_hat)
                k2 = rhs(omega_hat + 0.5 * dt_sub * k1)
                k3 = rhs(omega_hat + 0.5 * dt_sub * k2)
                k4 = rhs(omega_hat + dt_sub * k3)
                omega_hat = omega_hat + (dt_sub / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    # Append periodic endpoint so physical coordinates span [xlim[0], xlim[1]] x [ylim[0], ylim[1]]
    xs_full = np.append(xs, xlim[1])
    ys_full = np.append(ys, ylim[1])
    us_full = np.pad(us, ((0, 0), (0, 1), (0, 1)), mode="wrap")
    vs_full = np.pad(vs, ((0, 0), (0, 1), (0, 1)), mode="wrap")
    return xs_full, ys_full, ts, us_full, vs_full


def generate_example_cfd_npz(
    dst: str | os.PathLike,
    *,
    nx: int = 44,
    ny: int = 48,
    xlim: tuple[float, float] = (-300.0, 300.0),
    ylim: tuple[float, float] = (-150.0, 500.0),
    mean_speed: float = 6.2,
    mean_from_deg: float = 90.0,
    duration: float = 120.0,
    dt_out: float = 10.0,
    seed: int = 2026,
) -> dict:
    """Generate a compact, realistic unsteady 2D incompressible Navier-Stokes wind scene,
    write OpenFOAM-style time-directory ``.raw`` slices to a temporary directory, and convert
    them through :func:`convert_cfd_to_npz` into ``dst``."""
    xs, ys, ts, us, vs = _solve_2d_incompressible_wind(
        xlim=xlim,
        ylim=ylim,
        mean_speed=mean_speed,
        mean_from_deg=mean_from_deg,
        duration=duration,
        dt_out=dt_out,
        seed=seed,
    )
    X, Y = np.meshgrid(xs, ys)
    x_flat = X.ravel()
    y_flat = Y.ravel()
    z_flat = np.full_like(x_flat, 10.0)
    w_flat = np.zeros_like(x_flat)

    with tempfile.TemporaryDirectory() as tmp:
        sample_root = Path(tmp) / "postProcessing" / "zPlane"
        for ti, uk, vk in zip(ts, us, vs):
            tdir = sample_root / f"{ti:g}"
            tdir.mkdir(parents=True, exist_ok=True)
            table = np.column_stack([x_flat, y_flat, z_flat, uk.ravel(), vk.ravel(), w_flat])
            np.savetxt(
                tdir / "U_zPlane.raw",
                table,
                fmt="%.5f",
                header="Surface: zPlane\nx y z U_x U_y U_z",
            )
        return convert_cfd_to_npz(
            sample_root,
            dst,
            nx=nx,
            ny=ny,
            xlim=xlim,
            ylim=ylim,
            dtype="float32",
            verify=True,
        )

