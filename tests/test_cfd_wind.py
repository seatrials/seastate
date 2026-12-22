"""Unit and integration tests for CFD-to-GridWind conversion (issue #17)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from seastate.cfd_wind import (
    VelocitySnapshot,
    convert_cfd_to_npz,
    read_cfd_snapshot,
    read_table_snapshot,
    read_vtk_snapshot,
    resample_to_grid,
    validate_grid_wind_npz,
)
from seastate.wind import GridWind


def _write_openfoam_raw(path: Path, xs, ys, u_fn, v_fn, z_val: float = 10.0) -> None:
    lines = [
        "# Surface: zPlane",
        "# x y z U_x U_y U_z",
    ]
    for y in ys:
        for x in xs:
            lines.append(f"{x:.6f} {y:.6f} {z_val:.6f} {u_fn(x, y):.6f} {v_fn(x, y):.6f} 0.0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_vtk_polydata_cell_field(path: Path, nx_cells: int, ny_cells: int, u_fn, v_fn, z_val: float = 10.0) -> None:
    """OpenFOAM sampledSurfaces-style legacy ASCII VTK POLYDATA with CELL_DATA FIELD U."""
    dx, dy = 20.0, 20.0
    pts = []
    for j in range(ny_cells + 1):
        for i in range(nx_cells + 1):
            pts.append((i * dx, j * dy, z_val))
    polys = []
    centres = []
    for j in range(ny_cells):
        for i in range(nx_cells):
            p0 = j * (nx_cells + 1) + i
            p1 = p0 + 1
            p2 = p1 + (nx_cells + 1)
            p3 = p0 + (nx_cells + 1)
            polys.append((p0, p1, p2, p3))
            centres.append(((i + 0.5) * dx, (j + 0.5) * dy))

    lines = [
        "# vtk DataFile Version 3.0",
        "OpenFOAM zPlane sample",
        "ASCII",
        "DATASET POLYDATA",
        f"POINTS {len(pts)} float",
    ]
    for x, y, z in pts:
        lines.append(f"{x:.4f} {y:.4f} {z:.4f}")
    lines.append(f"POLYGONS {len(polys)} {len(polys) * 5}")
    for p0, p1, p2, p3 in polys:
        lines.append(f"4 {p0} {p1} {p2} {p3}")
    lines.append(f"CELL_DATA {len(polys)}")
    lines.append("FIELD attributes 1")
    lines.append(f"U 3 {len(polys)} float")
    for cx, cy in centres:
        lines.append(f"{u_fn(cx, cy):.6f} {v_fn(cx, cy):.6f} 0.0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_vtk_structured_points(path: Path, dims=(6, 5, 3), origin=(0.0, 0.0, 2.0), spacing=(20.0, 25.0, 4.0)):
    nx, ny, nz = dims
    npts = nx * ny * nz
    lines = [
        "# vtk DataFile Version 2.0",
        "3D structured wind field",
        "ASCII",
        "DATASET STRUCTURED_POINTS",
        f"DIMENSIONS {nx} {ny} {nz}",
        f"ORIGIN {origin[0]} {origin[1]} {origin[2]}",
        f"SPACING {spacing[0]} {spacing[1]} {spacing[2]}",
        f"POINT_DATA {npts}",
        "VECTORS U float",
    ]
    # VTK order: x fastest, then y, then z
    for k in range(nz):
        z = origin[2] + k * spacing[2]
        for j in range(ny):
            y = origin[1] + j * spacing[1]
            for i in range(nx):
                x = origin[0] + i * spacing[0]
                u = 0.5 + 0.01 * x + 0.2 * z
                v = -4.0 - 0.005 * y - 0.5 * z
                lines.append(f"{u:.6f} {v:.6f} 0.0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- OpenFOAM postProcessing trees
def test_openfoam_postprocessing_raw_and_vtk(tmp_path):
    xs = np.linspace(0.0, 120.0, 7)
    ys = np.linspace(-60.0, 60.0, 7)

    # 1) OpenFOAM case/postProcessing/zPlane/<time>/U_zPlane.raw (+ distractor p_zPlane.raw)
    case_dir = tmp_path / "of_case"
    sample_dir = case_dir / "postProcessing" / "zPlane"
    for t_str, t_val in (("0.5", 0.5), ("2.0", 2.0), ("10", 10.0)):
        td = sample_dir / t_str
        td.mkdir(parents=True)
        _write_openfoam_raw(
            td / "U_zPlane.raw",
            xs,
            ys,
            u_fn=lambda x, y, tv=t_val: 1.0 + 0.1 * tv,
            v_fn=lambda x, y, tv=t_val: -5.0 - 0.05 * tv,
        )
        # Distractor pressure file should be skipped in favour of U_zPlane.raw
        (td / "p_zPlane.raw").write_text("# x y z p\n0 0 10 0\n", encoding="utf-8")
    # Non-numeric folder should be ignored
    (sample_dir / "notes").mkdir()

    out_raw = tmp_path / "of_raw.npz"
    # Pass case root directly to test automatic postProcessing/<sample> descent
    summary = convert_cfd_to_npz(case_dir, out_raw, nx=13, ny=13)
    assert summary["nt"] == 3
    assert summary["t_range"] == pytest.approx((0.5, 10.0))

    gw = GridWind(path=str(out_raw), random_start=False)
    gw.reset(np.random.default_rng(0))
    u0, v0 = gw.velocity(60.0, 0.0)
    assert float(u0) == pytest.approx(1.05, abs=1e-4)
    assert float(v0) == pytest.approx(-5.025, abs=1e-4)

    # 2) OpenFOAM postProcessing/<sample>/<time>/*.vtk (POLYDATA CELL_DATA FIELD U)
    vtk_sample = tmp_path / "postProcessing" / "surfaces"
    for t_str, t_val in (("0", 0.0), ("5.5", 5.5)):
        td = vtk_sample / t_str
        td.mkdir(parents=True)
        _write_vtk_polydata_cell_field(
            td / "zPlane.vtk",
            nx_cells=5,
            ny_cells=4,
            u_fn=lambda x, y, tv=t_val: 0.5 * tv + 0.01 * x,
            v_fn=lambda x, y, tv=t_val: -4.0 - 0.02 * y,
        )

    out_vtk = tmp_path / "of_vtk.npz"
    summary_v = convert_cfd_to_npz(vtk_sample, out_vtk, nx=11, ny=9)
    assert summary_v["nt"] == 2
    assert summary_v["t_range"] == pytest.approx((0.0, 5.5))

    gw_v = GridWind(path=str(out_vtk), random_start=False)
    gw_v.reset(np.random.default_rng(0))
    # Interior cell centre at (30, 30) at t=0
    uv0, vv0 = gw_v.velocity(30.0, 30.0)
    assert float(uv0) == pytest.approx(0.3, abs=1e-3)
    assert float(vv0) == pytest.approx(-4.6, abs=1e-3)
    # At t = 5.5 -> wait, GridWind loops modulo span=5.5, so check halfway t = 2.75
    gw_v.advance(2.75)
    uv_mid, vv_mid = gw_v.velocity(30.0, 30.0)
    assert float(uv_mid) == pytest.approx(0.5 * 2.75 + 0.3, abs=1e-3)
    assert float(vv_mid) == pytest.approx(-4.6, abs=1e-3)


# --------------------------------------------------------------------------- Legacy ASCII VTK variants & z_slice
def test_vtk_structured_points_and_height_slice(tmp_path):
    vtk_path = tmp_path / "wind3d.vtk"
    # z planes at 2.0, 6.0, 10.0 m
    _write_vtk_structured_points(vtk_path, dims=(6, 5, 3), origin=(0.0, 0.0, 2.0), spacing=(20.0, 25.0, 4.0))

    # Slice at z = 10.0 m
    out_z10 = tmp_path / "z10.npz"
    convert_cfd_to_npz(vtk_path, out_z10, nx=11, ny=11, z_slice=10.0)
    gw10 = GridWind(path=str(out_z10), random_start=False)
    gw10.reset(np.random.default_rng(0))
    u10, v10 = gw10.velocity(50.0, 50.0)
    assert float(u10) == pytest.approx(0.5 + 0.01 * 50.0 + 0.2 * 10.0, abs=1e-4)
    assert float(v10) == pytest.approx(-4.0 - 0.005 * 50.0 - 0.5 * 10.0, abs=1e-4)

    # Slice at z = 2.0 m with explicit z_tol
    out_z2 = tmp_path / "z2.npz"
    convert_cfd_to_npz(vtk_path, out_z2, nx=11, ny=11, z_slice=2.0, z_tol=0.5)
    gw2 = GridWind(path=str(out_z2), random_start=False)
    gw2.reset(np.random.default_rng(0))
    u2, v2 = gw2.velocity(50.0, 50.0)
    assert float(u2) == pytest.approx(0.5 + 0.01 * 50.0 + 0.2 * 2.0, abs=1e-4)
    assert float(v2) == pytest.approx(-4.0 - 0.005 * 50.0 - 0.5 * 2.0, abs=1e-4)

    # Height slice outside domain with tight z_tol raises clearly
    with pytest.raises(ValueError, match="No points within z="):
        convert_cfd_to_npz(vtk_path, tmp_path / "bad.npz", z_slice=50.0, z_tol=1.0)


def test_vtk_rectilinear_and_unstructured_and_binary_rejection(tmp_path):
    # RECTILINEAR_GRID
    rect_vtk = tmp_path / "rect.vtk"
    rect_vtk.write_text(
        "\n".join([
            "# vtk DataFile Version 2.0",
            "Rectilinear",
            "ASCII",
            "DATASET RECTILINEAR_GRID",
            "DIMENSIONS 3 2 1",
            "X_COORDINATES 3 float",
            "0 10 30",
            "Y_COORDINATES 2 float",
            "0 20",
            "Z_COORDINATES 1 float",
            "10",
            "POINT_DATA 6",
            "VECTORS UMean float",
            "1 -5 0",
            "2 -5 0",
            "4 -5 0",
            "1 -6 0",
            "2 -6 0",
            "4 -6 0",
        ]) + "\n",
        encoding="utf-8",
    )
    gw = GridWind.from_cfd(rect_vtk, nx=7, ny=5, random_start=False)
    gw.reset(np.random.default_rng(0))
    u, v = gw.velocity(20.0, 10.0)
    assert float(u) == pytest.approx(3.0, abs=1e-4)
    assert float(v) == pytest.approx(-5.5, abs=1e-4)

    # UNSTRUCTURED_GRID with CELL_DATA
    uns_vtk = tmp_path / "uns.vtk"
    uns_vtk.write_text(
        "\n".join([
            "# vtk DataFile Version 2.0",
            "Unstructured",
            "ASCII",
            "DATASET UNSTRUCTURED_GRID",
            "POINTS 6 float",
            "0 0 10  10 0 10  20 0 10",
            "0 10 10  10 10 10  20 10 10",
            "CELLS 2 10",
            "4 0 1 4 3",
            "4 1 2 5 4",
            "CELL_TYPES 2",
            "9 9",
            "CELL_DATA 2",
            "VECTORS U float",
            "0 -4 0",
            "0 -8 0",
        ]) + "\n",
        encoding="utf-8",
    )
    snap = read_vtk_snapshot(uns_vtk)
    assert np.allclose(snap.x, [5.0, 15.0])
    assert np.allclose(snap.y, [5.0, 5.0])
    assert np.allclose(snap.v, [-4.0, -8.0])

    # Binary VTK raises clear ValueError
    bin_vtk = tmp_path / "bin.vtk"
    bin_vtk.write_bytes(b"# vtk DataFile Version 3.0\ntitle\nBINARY\nDATASET POLYDATA\n")
    with pytest.raises(ValueError, match="only legacy ASCII VTK"):
        read_vtk_snapshot(bin_vtk)


# --------------------------------------------------------------------------- NPZ / 3D lattice / transforms
def test_3d_lattice_npz_with_mask_rotation_and_scaling(tmp_path):
    # OpenFOAM-like normalised 3D velocity lattice u/U of shape (3, nx, ny, nz) with wind along +x
    nx, ny, nz = 16, 12, 5
    dx = 10.0
    u_lat = np.zeros((3, nx, ny, nz), dtype=np.float32)
    u_lat[0] = 1.0  # wind along +x (normalised)
    u_lat[1] = 0.0
    # Add a wake deficit in the +x half (x > 80 m, near y = 60 m)
    u_lat[0, 9:, 4:8, :] = 0.6
    labels = np.zeros((nx, ny, nz), dtype=np.uint8)
    labels[7, 5:7, :] = 10  # solid obstacle (masked out)

    src_npz = tmp_path / "mean.npz"
    np.savez_compressed(src_npz, u=u_lat, labels=labels)

    # Rotate -90 deg CCW so wind along +x becomes wind from North (blowing toward -y),
    # and scale by U_ref = 7.0 m/s
    out_npz = tmp_path / "rotated.npz"
    summary = convert_cfd_to_npz(
        src_npz,
        out_npz,
        nx=24,
        ny=24,
        spacing=dx,
        z_slice=20.0,
        origin=(70.0, 55.0),
        rotate_deg=-90.0,
        scale=7.0,
    )
    assert summary["base_direction_deg"] == pytest.approx(90.0, abs=2.0)  # wind FROM north (+90 deg)

    gw = GridWind(path=str(out_npz), random_start=False)
    gw.reset(np.random.default_rng(0))
    # Upwind (+y in rotated frame, corresponding to x < 70 in CFD) should be clean ~ (0, -7) m/s
    u_up, v_up = gw.velocity(0.0, 50.0)
    assert float(u_up) == pytest.approx(0.0, abs=0.2)
    assert float(v_up) == pytest.approx(-7.0, abs=0.2)
    # Downwind (-y in rotated frame, corresponding to x > 90 in CFD) should show the 0.6 * 7 = 4.2 m/s wake
    u_dn, v_dn = gw.velocity(0.0, -50.0)
    assert float(u_dn) == pytest.approx(0.0, abs=0.2)
    assert float(v_dn) == pytest.approx(-4.2, abs=0.4)


def test_scattered_cloud_idw_nearest_and_dense_decimation():
    rng = np.random.default_rng(42)
    # Scattered 3D cloud (no rectilinear structure)
    n = 400
    x = rng.uniform(-100.0, 100.0, n)
    y = rng.uniform(-100.0, 100.0, n)
    z = rng.uniform(0.0, 20.0, n)
    u = 2.0 + 0.01 * x
    v = -5.0 + 0.01 * y
    snap = VelocitySnapshot(x=x, y=y, z=z, u=u, v=v)

    gx, gy, U_idw, V_idw = resample_to_grid(snap, nx=15, ny=15, z_slice=10.0, method="idw")
    assert U_idw.shape == (15, 15)
    assert np.all(np.isfinite(U_idw)) and np.all(np.isfinite(V_idw))
    assert float(U_idw.mean()) == pytest.approx(2.0, abs=0.25)
    assert float(V_idw.mean()) == pytest.approx(-5.0, abs=0.25)

    _, _, U_nn, V_nn = resample_to_grid(snap, nx=15, ny=15, z_slice=10.0, method="nearest")
    assert np.all(np.isfinite(U_nn)) and np.all(np.isfinite(V_nn))
    assert float(U_nn.mean()) == pytest.approx(2.0, abs=0.4)
    assert float(V_nn.mean()) == pytest.approx(-5.0, abs=0.4)

    # Dense cloud > 8192 points exercises fast centroid decimation on a spatially varying field
    nd = 12000
    xd = rng.uniform(0.0, 200.0, nd)
    yd = rng.uniform(0.0, 200.0, nd)
    snap_d = VelocitySnapshot(x=xd, y=yd, u=1.5 + 0.01 * xd, v=-6.5 + 0.01 * yd)
    gxd, gyd, Ud, Vd = resample_to_grid(snap_d, nx=16, ny=16, method="idw")
    assert np.allclose(Ud, 1.5 + 0.01 * gxd[None, :], atol=0.15)
    assert np.allclose(Vd, -6.5 + 0.01 * gyd[:, None], atol=0.15)


def test_table_openfoam_tuple_syntax_and_headerless(tmp_path):
    # OpenFOAM tuple syntax: x y z (ux uy uz)
    f_tuple = tmp_path / "probes.xy"
    f_tuple.write_text(
        "0 0 10 (1.0 -4.0 0.0)\n"
        "10 0 10 (2.0 -4.0 0.0)\n"
        "0 10 10 (1.0 -5.0 0.0)\n"
        "10 10 10 (2.0 -5.0 0.0)\n",
        encoding="utf-8",
    )
    snap = read_table_snapshot(f_tuple)
    assert len(snap.x) == 4
    assert snap.z is not None and np.allclose(snap.z, 10.0)
    assert np.allclose(snap.u, [1.0, 2.0, 1.0, 2.0])
    assert np.allclose(snap.v, [-4.0, -4.0, -5.0, -5.0])

    # .npy point-cloud dict
    npy_path = tmp_path / "cloud.npy"
    np.save(
        npy_path,
        {"points": np.array([[0, 0], [10, 0], [0, 10], [10, 10]], float),
         "U": np.array([[0, -5], [0, -5], [0, -5], [0, -5]], float)},
    )
    snaps = read_cfd_snapshot(npy_path)
    assert len(snaps) == 1 and len(snaps[0].x) == 4


# --------------------------------------------------------------------------- validation errors
def test_validate_grid_wind_npz_catches_errors():
    good = {
        "x": np.array([0.0, 10.0, 20.0]),
        "y": np.array([0.0, 10.0]),
        "t": np.array([0.0, 5.0]),
        "u": np.ones((2, 2, 3)),
        "v": -4.0 * np.ones((2, 2, 3)),
    }
    info = validate_grid_wind_npz(good)
    assert info["nx"] == 3 and info["ny"] == 2 and info["nt"] == 2

    # Missing key
    bad_missing = {k: v for k, v in good.items() if k != "v"}
    with pytest.raises(ValueError, match="missing required arrays"):
        validate_grid_wind_npz(bad_missing)

    # Non-monotonic x
    bad_x = dict(good, x=np.array([0.0, 20.0, 10.0]))
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_grid_wind_npz(bad_x)

    # Non-monotonic t
    bad_t = dict(good, t=np.array([5.0, 5.0]))
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_grid_wind_npz(bad_t)

    # NaN velocity
    bad_u = good["u"].copy()
    bad_u[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        validate_grid_wind_npz(dict(good, u=bad_u))

    # Wrong shape
    with pytest.raises(ValueError, match="must have shape"):
        validate_grid_wind_npz(dict(good, u=np.ones((2, 3, 2))))


# --------------------------------------------------------------------------- optional packages (the cfd extra)
def test_hdf5_snapshots(tmp_path):
    h5py = pytest.importorskip("h5py")
    points = np.array([[0, 0, 10], [10, 0, 10], [0, 10, 10], [10, 10, 10]], float)
    vel = np.array([[1, -5, 0], [2, -5, 0], [1, -6, 0], [2, -6, 0]], float)
    packed, flat = tmp_path / "run.h5", tmp_path / "flat.hdf5"
    with h5py.File(packed, "w") as h:
        h["mesh/cell_centres"], h["fields/UMean"], h["fields/p"] = points, vel, np.zeros(4)
    with h5py.File(flat, "w") as h:
        h["points"], h["U"] = points, vel
    for path in (packed, flat):
        (snap,) = read_cfd_snapshot(path)
        assert np.allclose(snap.x, points[:, 0]) and np.allclose(snap.z, 10.0)
        assert np.allclose(snap.u, vel[:, 0]) and np.allclose(snap.v, vel[:, 1])
    with h5py.File(tmp_path / "no_velocity.h5", "w") as h:
        h["mesh/cell_centres"], h["fields/p"] = points, np.zeros(4)
    with pytest.raises(ValueError, match="no velocity field"):
        read_cfd_snapshot(tmp_path / "no_velocity.h5")


def test_scattered_points_are_interpolated_linearly():
    pytest.importorskip("scipy")
    x, y = np.random.default_rng(0).uniform(-100.0, 100.0, (2, 300))
    x, y = np.append(x, [-100, 100, -100, 100]), np.append(y, [-100, -100, 100, 100])
    snap = VelocitySnapshot(x=x, y=y, u=2.0 + 0.01 * x, v=-5.0 + 0.02 * y)
    gx, gy, u, v = resample_to_grid(snap, nx=9, ny=7, method="linear")
    assert np.allclose(u, 2.0 + 0.01 * gx[None, :]) and np.allclose(v, -5.0 + 0.02 * gy[:, None])


def test_the_example_scene_is_a_wind(tmp_path):
    from seastate.cfd_wind import generate_example_cfd_npz

    path = tmp_path / "example.npz"
    generate_example_cfd_npz(path, nx=20, ny=22, duration=20.0)
    info = validate_grid_wind_npz(path)
    assert (info["nx"], info["ny"], info["nt"]) == (20, 22, 3)
    g = GridWind(path=str(path), random_start=False)
    assert g.base_speed == pytest.approx(6.2, rel=0.1) and np.degrees(g.base_direction) == pytest.approx(90.0, abs=5.0)
    g.reset(np.random.default_rng(0))
    s = g.speed(np.linspace(-250, 250, 30), np.linspace(-100, 400, 30))
    assert s.std() > 0.2 and s.min() > 0.0
