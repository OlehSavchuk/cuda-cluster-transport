#!/usr/bin/env python3
"""
Zero-copy Columnar Binary I/O (`CTRP` v1 & `HCGF` v1) for CUDA Cluster Transport,
streamlined for Polars, Pandas, NumPy, HDF5, and hydrodynamic Eckart velocity streamlines.

Quick start:
    import sys; sys.path.insert(0, "python")
    import cluster_transport_io as ctio

    run = ctio.load_run("runs/auau_1200_qmd")          # auto-uses polars if installed, else pandas
    df  = run.particles()                              # zero-copy memmap -> DataFrame + y0, ut0, v1, v2
    print(run.yield_summary())
"""

from __future__ import annotations

import glob
import json
import math
import os
import struct
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

CTRP_MAGIC = 0x50525443  # b"CTRP"
HCGF_MAGIC = 0x46474348  # b"HCGF"
CHYD_MAGIC = 0x44594843  # b"CHYD"
CFSF_MAGIC = 0x46534643  # b"CFSF"
MASS_NUCLEON_AVG = 0.93891875434

SPECIES_NAMES: Tuple[str, ...] = (
    "p", "n", "d", "nn*(0+)", "d*(0+)", "pp*(0+)", "t", "3He", "4He",
    "4He*(20.21)", "4He*(21.01)", "4He*(21.84)", "4He*(23.33)", "4He*(23.64)",
    "4He*(24.25)", "4He*(25.28)", "4He*(25.95)", "4He*(26.40)", "4He*(27.42)",
    "4He*(27.97)", "4He*(28.31)", "4He*(28.37)", "4He*(28.39)", "4He*(28.64)",
    "4He*(28.67)", "4He*(29.89)", "4H*(2-)", "4Li*(2-)",
    "pi-", "pi0", "pi+", "Delta-", "Delta0", "Delta+", "Delta++",
    "4H*(1-_1)", "4H*(0-)", "4H*(1-_2)", "4Li*(1-_1)", "4Li*(0-)", "4Li*(1-_2)",
    "5H(1/2+)", "5He(3/2-)", "5He*(1/2-)", "5He*(16.84)",
    "5Li(3/2-)", "5Li*(1/2-)", "5Li*(16.87)",
    "6H(2-)", "6He", "6He*(2+)", "6Li", "6Li*(3+)", "6Li*(2+_0)", "6Li*(2+_1)", "6Li*(1+)",
    "6Be(0+)", "6Be*(2+)",
)

SPECIES_PDG: Dict[int, int] = {
    0: 2212, 1: 2112, 2: 1000010020, 6: 1000010030, 7: 1000020030, 8: 1000020040,
    28: -211, 29: 111, 30: 211, 31: 1114, 32: 2114, 33: 2214, 34: 2224,
    49: 1000020060, 51: 1000030060,
}

SPECIES_A_Z_POLE: Dict[int, Tuple[int, int, float]] = {
    0: (1, 1, 0.938272088), 1: (1, 0, 0.939565421), 2: (2, 1, 1.875612943),
    6: (3, 1, 2.808921133), 7: (3, 2, 2.808391607), 8: (4, 2, 3.727379407),
    28: (0, -1, 0.13957039), 29: (0, 0, 0.1349768), 30: (0, 1, 0.13957039),
    31: (1, -1, 1.232), 32: (1, 0, 1.232), 33: (1, 1, 1.232), 34: (1, 2, 1.232),
    49: (6, 2, 5.605535), 51: (6, 3, 5.601518),
}

NAME_TO_SPECIES: Dict[str, int] = {name: idx for idx, name in enumerate(SPECIES_NAMES)}
NAME_TO_SPECIES.update({"alpha": 8, "He4": 8, "He3": 7, "helion": 7, "triton": 6, "3H": 6, "deuteron": 2, "2H": 2})

CTRP_HEADER_FMT = "<IiQiiii8d32x"
CTRP_HEADER_SIZE = 128
CTRP_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("event_id", "<i4"),
    ("pdg_id", "<i4"),
    ("species_id", "<i2"),
    ("A", "<i1"),
    ("Z", "<i1"),
    ("origin", "<i1"),
    ("weight", "<f4"),
    ("t", "<f4"),
    ("x", "<f4"),
    ("y", "<f4"),
    ("z", "<f4"),
    ("E", "<f4"),
    ("px", "<f4"),
    ("py", "<f4"),
    ("pz", "<f4"),
    ("mass", "<f4"),
)

HCGF_HEADER_FMT = "<I7i7d"
HCGF_HEADER_SIZE = 88
HCGF_FIELD_NAMES: Tuple[str, ...] = (
    "T00", "T0x", "T0y", "T0z", "Txx", "Txy", "Txz", "Tyy", "Tyz", "Tzz",
    "JB0", "JBx", "JBy", "JBz", "JQ0", "JQx", "JQy", "JQz",
    "eps_E", "P_E", "nB_E", "vx_E", "vy_E", "vz_E",
)


def _align64(n_bytes: int) -> int:
    return (n_bytes + 63) & ~63


def resolve_backend(backend: str = "auto") -> str:
    b = backend.lower()
    if b == "auto":
        try:
            import polars  # noqa: F401
            return "polars"
        except ImportError:
            try:
                import pandas  # noqa: F401
                return "pandas"
            except ImportError:
                return "numpy"
    if b in ("polars", "pl"):
        return "polars"
    if b in ("pandas", "pd"):
        return "pandas"
    if b in ("numpy", "np", "dict"):
        return "numpy"
    raise ValueError(f"Unknown dataframe backend '{backend}' (expected 'auto', 'polars', 'pandas', or 'numpy')")


def read_ctrp_header(path: str) -> Dict[str, Any]:
    with open(path, "rb") as f:
        raw = f.read(CTRP_HEADER_SIZE)
    if len(raw) < CTRP_HEADER_SIZE:
        raise ValueError(f"{path}: truncated CTRP header ({len(raw)} < {CTRP_HEADER_SIZE} bytes)")
    (
        magic, version, n_rows, n_events, oversample, step, flags,
        t_fm, elab_amev, impact_b_fm, y_cm_beam, E_kin_gev, E_pot_gev, box_L_fm, n_fr_fm3,
    ) = struct.unpack(CTRP_HEADER_FMT, raw)
    if magic != CTRP_MAGIC:
        raise ValueError(f"{path}: invalid CTRP magic 0x{magic:08X} (expected 0x{CTRP_MAGIC:08X})")
    if version != 1:
        raise ValueError(f"{path}: unsupported CTRP version {version}")
    return {
        "n_rows": int(n_rows),
        "n_events": int(n_events),
        "oversample": int(oversample),
        "step": int(step),
        "decayed_to_stable": bool(flags & 1),
        "periodic_box": bool(flags & 2),
        "qmd_engine": bool(flags & 4),
        "t_fm": float(t_fm),
        "elab_amev": float(elab_amev),
        "impact_b_fm": float(impact_b_fm),
        "y_cm_beam": float(y_cm_beam),
        "E_kin_gev": float(E_kin_gev),
        "E_pot_gev": float(E_pot_gev),
        "H_tot_gev": float(E_kin_gev + E_pot_gev),
        "box_L_fm": float(box_L_fm),
        "n_fr_fm3": float(n_fr_fm3),
    }


def load_particles(
    path: str,
    backend: str = "auto",
    kinematics: bool = True,
    species_names: bool = True,
    memmap: bool = True,
) -> Any:
    """
    Zero-copy load a 64-byte-aligned `.ctrp` binary particle table into a Polars DataFrame,
    Pandas DataFrame, or dict of NumPy arrays.
    """
    hdr = read_ctrp_header(path)
    n_rows = hdr["n_rows"]
    mode_be = resolve_backend(backend)

    cols: Dict[str, np.ndarray] = {}
    offset = CTRP_HEADER_SIZE
    if n_rows == 0:
        for cname, dt_str in CTRP_COLUMNS:
            cols[cname] = np.empty(0, dtype=np.dtype(dt_str))
    elif memmap:
        for cname, dt_str in CTRP_COLUMNS:
            dt = np.dtype(dt_str)
            cols[cname] = np.memmap(path, dtype=dt, mode="r", offset=offset, shape=(n_rows,))
            offset += _align64(n_rows * dt.itemsize)
    else:
        with open(path, "rb") as f:
            buf = f.read()
        for cname, dt_str in CTRP_COLUMNS:
            dt = np.dtype(dt_str)
            cols[cname] = np.frombuffer(buf, dtype=dt, count=n_rows, offset=offset).copy()
            offset += _align64(n_rows * dt.itemsize)

    if species_names:
        lut = np.asarray(SPECIES_NAMES, dtype=object)
        sp_idx = np.clip(cols["species_id"], 0, len(SPECIES_NAMES) - 1)
        cols["species"] = lut[sp_idx]

    if kinematics:
        px = cols["px"].astype(np.float64, copy=False)
        py = cols["py"].astype(np.float64, copy=False)
        pz = cols["pz"].astype(np.float64, copy=False)
        E = cols["E"].astype(np.float64, copy=False)
        m = cols["mass"].astype(np.float64, copy=False)
        pt2 = px * px + py * py
        pt = np.sqrt(pt2)
        cols["pt"] = pt.astype(np.float32)
        cols["p_mag"] = np.sqrt(pt2 + pz * pz).astype(np.float32)
        cols["ek_gev"] = (E - m).astype(np.float32)
        cols["phi"] = np.arctan2(py, px).astype(np.float32)
        num = np.maximum(1.0e-12, E + pz)
        den = np.maximum(1.0e-12, E - pz)
        y_cm = 0.5 * np.log(num / den)
        cols["y_cm"] = y_cm.astype(np.float32)
        y_beam = hdr["y_cm_beam"]
        if y_beam > 1.0e-6:
            cols["y0"] = (y_cm / y_beam).astype(np.float32)
            cols["ut0"] = (pt / (np.maximum(1.0e-6, m) * math.sinh(y_beam))).astype(np.float32)
        safe_pt = np.where(pt > 1.0e-6, pt, 1.0)
        cols["v1"] = np.where(pt > 1.0e-6, px / safe_pt, 0.0).astype(np.float32)
        cols["v2"] = np.where(pt > 1.0e-6, (px * px - py * py) / (safe_pt * safe_pt), 0.0).astype(np.float32)

    if mode_be == "polars":
        import polars as pl
        pl_cols = {}
        for k, v in cols.items():
            pl_cols[k] = np.asarray(v, dtype=str) if v.dtype == object else np.asarray(v)
        return pl.DataFrame(pl_cols)
    if mode_be == "pandas":
        import pandas as pd
        df = pd.DataFrame(cols, copy=False)
        if species_names and n_rows > 0:
            df["species"] = pd.Categorical.from_codes(
                np.clip(cols["species_id"], 0, len(SPECIES_NAMES) - 1), categories=list(SPECIES_NAMES)
            )
        df.attrs.update(hdr)
        return df
    cols["_header"] = hdr  # type: ignore[assignment]
    return cols


def write_particles(
    path: str,
    data: Any,
    n_events: Optional[int] = None,
    oversample: int = 1,
    t_fm: float = 0.0,
    elab_amev: float = 0.0,
    impact_b_fm: float = 0.0,
    y_cm_beam: float = 0.0,
    box_L_fm: float = 20.0,
    periodic_box: bool = False,
) -> str:
    """
    Write a Polars DataFrame, Pandas DataFrame, or column dict to a 64-byte-aligned `.ctrp` binary file
    (ready to load directly as `--init-particles <path.ctrp>` in `cluster_transport`).
    """
    if hasattr(data, "to_dict") and type(data).__module__.startswith("polars"):
        cols_in = {k: data[k].to_numpy() for k in data.columns}
    elif hasattr(data, "columns"):
        cols_in = {k: data[k].to_numpy() for k in data.columns}
    elif isinstance(data, dict):
        cols_in = {k: np.asarray(v) for k, v in data.items()}
    else:
        raise TypeError("Expected Polars DataFrame, Pandas DataFrame, or dict of columns")

    for req in ("x", "y", "z", "px", "py", "pz"):
        if req not in cols_in:
            raise KeyError(f"Missing required phase-space column '{req}'")
    n_rows = len(cols_in["x"])

    if "species_id" in cols_in:
        sp_id = np.asarray(cols_in["species_id"], dtype=np.int16)
    elif "species" in cols_in:
        sp_id = np.array([NAME_TO_SPECIES[str(s)] for s in cols_in["species"]], dtype=np.int16)
    else:
        raise KeyError("Expected either 'species_id' (int) or 'species' (str) column")

    ev_id = np.asarray(cols_in.get("event_id", np.zeros(n_rows, dtype=np.int32)), dtype=np.int32)
    if n_events is None:
        n_events = int(ev_id.max()) + 1 if n_rows > 0 else 1

    a_arr = np.empty(n_rows, dtype=np.int8)
    z_arr = np.empty(n_rows, dtype=np.int8)
    m_def = np.empty(n_rows, dtype=np.float32)
    pdg_def = np.empty(n_rows, dtype=np.int32)
    for i, sid in enumerate(sp_id):
        s = int(sid)
        a_v, z_v, m_v = SPECIES_A_Z_POLE.get(s, (1, 1, 0.938272088))
        a_arr[i], z_arr[i], m_def[i] = a_v, z_v, m_v
        pdg_def[i] = SPECIES_PDG.get(s, 1000000000 + z_v * 10000 + a_v * 10)

    mass = np.asarray(cols_in.get("mass", m_def), dtype=np.float32)
    px = np.asarray(cols_in["px"], dtype=np.float32)
    py = np.asarray(cols_in["py"], dtype=np.float32)
    pz = np.asarray(cols_in["pz"], dtype=np.float32)
    E = np.asarray(cols_in.get("E", np.sqrt(mass.astype(np.float64) ** 2 + px.astype(np.float64) ** 2 +
                                            py.astype(np.float64) ** 2 + pz.astype(np.float64) ** 2)), dtype=np.float32)

    out_arrays = {
        "event_id": ev_id,
        "pdg_id": np.asarray(cols_in.get("pdg_id", pdg_def), dtype=np.int32),
        "species_id": sp_id,
        "A": np.asarray(cols_in.get("A", a_arr), dtype=np.int8),
        "Z": np.asarray(cols_in.get("Z", z_arr), dtype=np.int8),
        "origin": np.asarray(cols_in.get("origin", np.zeros(n_rows, dtype=np.int8)), dtype=np.int8),
        "weight": np.asarray(cols_in.get("weight", np.ones(n_rows, dtype=np.float32)), dtype=np.float32),
        "t": np.asarray(cols_in.get("t", np.full(n_rows, t_fm, dtype=np.float32)), dtype=np.float32),
        "x": np.asarray(cols_in["x"], dtype=np.float32),
        "y": np.asarray(cols_in["y"], dtype=np.float32),
        "z": np.asarray(cols_in["z"], dtype=np.float32),
        "E": E,
        "px": px,
        "py": py,
        "pz": pz,
        "mass": mass,
    }

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    flags = 2 if periodic_box else 0
    hdr = struct.pack(
        CTRP_HEADER_FMT,
        CTRP_MAGIC, 1, n_rows, int(n_events), int(oversample), 0, flags,
        float(t_fm), float(elab_amev), float(impact_b_fm), float(y_cm_beam),
        float(E.astype(np.float64).sum()), 0.0, float(box_L_fm), 0.04,
    )
    with open(path, "wb") as f:
        f.write(hdr)
        for cname, dt_str in CTRP_COLUMNS:
            arr = np.ascontiguousarray(out_arrays[cname], dtype=np.dtype(dt_str))
            raw = arr.tobytes()
            f.write(raw)
            pad = _align64(len(raw)) - len(raw)
            if pad > 0:
                f.write(b"\x00" * pad)
    return path


def load_tmunu(path: str, backend: str = "auto", active_only: bool = False, min_nB: float = 1.0e-5) -> Any:
    """
    Load a binary 24-field `HCGF` stress-energy & Eckart velocity grid into a Polars/Pandas DataFrame
    (or structured 3D NumPy dict when `backend='numpy'`).
    """
    with open(path, "rb") as f:
        hdr_raw = f.read(HCGF_HEADER_SIZE)
        magic, version, step, nx, ny, nz, n_fields, _ = struct.unpack_from("<I7i", hdr_raw, 0)
        t_fm, xmin, xmax, ymin, ymax, zmin, zmax = struct.unpack_from("<7d", hdr_raw, 32)
        if magic != HCGF_MAGIC:
            raise ValueError(f"{path}: invalid HCGF magic 0x{magic:08X}")
        nc = nx * ny * nz
        payload = np.frombuffer(f.read(n_fields * nc * 4), dtype="<f4").reshape((n_fields, nz, ny, nx))

    dx, dy, dz = (xmax - xmin) / nx, (ymax - ymin) / ny, (zmax - zmin) / nz
    xs = xmin + (np.arange(nx) + 0.5) * dx
    ys = ymin + (np.arange(ny) + 0.5) * dy
    zs = zmin + (np.arange(nz) + 0.5) * dz

    mode_be = resolve_backend(backend)
    if mode_be == "numpy":
        out: Dict[str, Any] = {
            "step": step, "t_fm": t_fm, "nx": nx, "ny": ny, "nz": nz,
            "x": xs, "y": ys, "z": zs,
        }
        for i, fname in enumerate(HCGF_FIELD_NAMES[:n_fields]):
            out[fname] = payload[i]  # indexed [iz, iy, ix]
        return out

    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    cols: Dict[str, np.ndarray] = {
        "x": xx.ravel().astype(np.float32),
        "y": yy.ravel().astype(np.float32),
        "z": zz.ravel().astype(np.float32),
    }
    for i, fname in enumerate(HCGF_FIELD_NAMES[:n_fields]):
        cols[fname] = payload[i].ravel()

    if active_only and "nB_E" in cols:
        mask = cols["nB_E"] >= min_nB
        cols = {k: v[mask] for k, v in cols.items()}

    if mode_be == "polars":
        import polars as pl
        return pl.DataFrame(cols)
    import pandas as pd
    df = pd.DataFrame(cols, copy=False)
    df.attrs.update({"step": step, "t_fm": t_fm, "nx": nx, "ny": ny, "nz": nz})
    return df


def trace_flow_streamlines(
    tmunu_path: str,
    backend: str = "auto",
    n_seeds_x: int = 7,
    n_seeds_z: int = 7,
    y_slab_half_fm: float = 1.5,
    ds_fm: float = 0.35,
    max_steps: int = 80,
    min_nB_fm3: float = 0.008,
    min_v: float = 0.015,
) -> Any:
    """
    Integrate reaction-plane (x-z, |y| <= y_slab_half_fm) hydrodynamic Eckart velocity streamlines
    from an `HCGF` 24-field binary snapshot and return a tidy Polars or Pandas DataFrame with columns:
      [stream_id, step_idx, s_fm, x_fm, z_fm, vx, vz, v_mag, nB_fm3, eps_gev_fm3]
    """
    grid = load_tmunu(tmunu_path, backend="numpy")
    xs, ys, zs = grid["x"], grid["y"], grid["z"]
    ymask = np.abs(ys) <= max(y_slab_half_fm, float(ys[1] - ys[0]) if len(ys) > 1 else 1.0)
    if not np.any(ymask):
        ymask = np.ones_like(ys, dtype=bool)

    nb_xz = grid["nB_E"][:, ymask, :].mean(axis=1)   # [iz, ix]
    ep_xz = grid["eps_E"][:, ymask, :].mean(axis=1)
    vx_xz = grid["vx_E"][:, ymask, :].mean(axis=1)
    vz_xz = grid["vz_E"][:, ymask, :].mean(axis=1)

    xmin, xmax = float(xs[0]), float(xs[-1])
    zmin, zmax = float(zs[0]), float(zs[-1])
    dx = float(xs[1] - xs[0]) if len(xs) > 1 else 1.0
    dz = float(zs[1] - zs[0]) if len(zs) > 1 else 1.0

    def sample_bilinear(arr: np.ndarray, xq: float, zq: float) -> float:
        fx = (xq - xmin) / dx
        fz = (zq - zmin) / dz
        if fx < 0.0 or fx > len(xs) - 1 or fz < 0.0 or fz > len(zs) - 1:
            return 0.0
        i0 = min(int(fx), len(xs) - 2) if len(xs) > 1 else 0
        k0 = min(int(fz), len(zs) - 2) if len(zs) > 1 else 0
        tx, tz = fx - i0, fz - k0
        i1 = min(i0 + 1, len(xs) - 1)
        k1 = min(k0 + 1, len(zs) - 1)
        return float(
            (1.0 - tz) * ((1.0 - tx) * arr[k0, i0] + tx * arr[k0, i1])
            + tz * ((1.0 - tx) * arr[k1, i0] + tx * arr[k1, i1])
        )

    active_pts = np.argwhere((nb_xz >= min_nB_fm3) & (np.hypot(vx_xz, vz_xz) >= min_v))
    rows: List[Tuple[int, int, float, float, float, float, float, float, float, float]] = []
    if len(active_pts) > 0:
        x_act_lo, x_act_hi = float(xs[active_pts[:, 1].min()]), float(xs[active_pts[:, 1].max()])
        z_act_lo, z_act_hi = float(zs[active_pts[:, 0].min()]), float(zs[active_pts[:, 0].max()])
        seed_xs = np.linspace(x_act_lo, x_act_hi, n_seeds_x)
        seed_zs = np.linspace(z_act_lo, z_act_hi, n_seeds_z)
        sid = 0
        for sx0 in seed_xs:
            for sz0 in seed_zs:
                if sample_bilinear(nb_xz, float(sx0), float(sz0)) < min_nB_fm3:
                    continue
                xq, zq, s_acc = float(sx0), float(sz0), 0.0
                pts_cur = []
                for st in range(max_steps):
                    nb_v = sample_bilinear(nb_xz, xq, zq)
                    vx_v = sample_bilinear(vx_xz, xq, zq)
                    vz_v = sample_bilinear(vz_xz, xq, zq)
                    vm = math.hypot(vx_v, vz_v)
                    if nb_v < 0.5 * min_nB_fm3 or vm < min_v:
                        break
                    ep_v = sample_bilinear(ep_xz, xq, zq)
                    pts_cur.append((sid, st, s_acc, xq, zq, vx_v, vz_v, vm, nb_v, ep_v))
                    # Midpoint RK2 step along unit tangent (vx, vz) / |v|
                    xm = xq + 0.5 * ds_fm * (vx_v / vm)
                    zm = zq + 0.5 * ds_fm * (vz_v / vm)
                    vxm = sample_bilinear(vx_xz, xm, zm)
                    vzm = sample_bilinear(vz_xz, xm, zm)
                    vmm = math.hypot(vxm, vzm)
                    if vmm < min_v:
                        break
                    xq += ds_fm * (vxm / vmm)
                    zq += ds_fm * (vzm / vmm)
                    s_acc += ds_fm
                if len(pts_cur) >= 3:
                    rows.extend(pts_cur)
                    sid += 1

    col_names = ["stream_id", "step_idx", "s_fm", "x_fm", "z_fm", "vx", "vz", "v_mag", "nB_fm3", "eps_gev_fm3"]
    cols_out = {
        c: np.array([r[i] for r in rows], dtype=(np.int32 if i < 2 else np.float32))
        for i, c in enumerate(col_names)
    }
    mode_be = resolve_backend(backend)
    if mode_be == "polars":
        import polars as pl
        return pl.DataFrame(cols_out)
    if mode_be == "pandas":
        import pandas as pd
        return pd.DataFrame(cols_out)
    return cols_out


class TransportRun:
    """Self-describing wrapper around a `--out <dir>` simulation output directory."""

    def __init__(self, run_dir: str, backend: str = "auto"):
        self.run_dir = os.path.abspath(run_dir)
        self.backend = resolve_backend(backend)
        manifest_path = os.path.join(self.run_dir, "run_manifest.json")
        if os.path.isfile(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as f:
                self.manifest: Dict[str, Any] = json.load(f)
        else:
            self.manifest = {}

    @property
    def n_events(self) -> int:
        return int(self.manifest.get("n_events", 1))

    def particles(self, kinematics: bool = True, memmap: bool = True) -> Any:
        fname = self.manifest.get("files", {}).get("particles_final", "particles_final.ctrp")
        return load_particles(os.path.join(self.run_dir, fname), backend=self.backend,
                              kinematics=kinematics, memmap=memmap)

    def particles_iso(self, kinematics: bool = True, memmap: bool = True) -> Any:
        """Load paired Anisotropy=OFF (`--out-particles-iso`) CTRP table when present."""
        fname = self.manifest.get("files", {}).get("particles_final_iso", "particles_final_iso.ctrp")
        p = os.path.join(self.run_dir, fname)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"No paired isotropic CTRP file found in {self.run_dir}")
        return load_particles(p, backend=self.backend, kinematics=kinematics, memmap=memmap)

    def timeseries(self) -> Any:
        fname = self.manifest.get("files", {}).get("timeseries_csv", "timeseries.csv")
        p = os.path.join(self.run_dir, fname)
        if self.backend == "polars":
            import polars as pl
            return pl.read_csv(p)
        import pandas as pd
        return pd.read_csv(p)

    def flow(self) -> Any:
        fname = self.manifest.get("files", {}).get("flow_fopi_csv", "flow_fopi.csv")
        p = os.path.join(self.run_dir, fname)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"No FOPI flow CSV found in {self.run_dir}")
        if self.backend == "polars":
            import polars as pl
            return pl.read_csv(p)
        import pandas as pd
        return pd.read_csv(p)

    def list_frames(self) -> List[str]:
        return sorted(glob.glob(os.path.join(self.run_dir, "frames", "frame_*.ctrp")))

    def frame(self, idx: int = 0, kinematics: bool = True) -> Any:
        frames = self.list_frames()
        return load_particles(frames[idx], backend=self.backend, kinematics=kinematics)

    def list_tmunu(self) -> List[str]:
        return sorted(glob.glob(os.path.join(self.run_dir, "tmunu", "tmunu_*.bin")))

    def tmunu(self, idx: int = -1, active_only: bool = False) -> Any:
        files = self.list_tmunu()
        return load_tmunu(files[idx], backend=self.backend, active_only=active_only)

    def streamlines(self, idx: int = -1, **kwargs: Any) -> Any:
        files = self.list_tmunu()
        return trace_flow_streamlines(files[idx], backend=self.backend, **kwargs)

    def yield_summary(self) -> Any:
        """Per-species physical yield per event, <pT>, mid-rapidity <v2>, and <E_kin>."""
        p_path = os.path.join(self.run_dir, self.manifest.get("files", {}).get("particles_final", "particles_final.ctrp"))
        hdr = read_ctrp_header(p_path)
        n_ev = max(1, hdr["n_events"])
        if self.backend == "polars":
            import polars as pl
            df = load_particles(p_path, backend="polars", kinematics=True)
            return (
                df.group_by(["species_id", "species", "A", "Z"])
                .agg([
                    (pl.col("weight").sum() / n_ev).alias("mult_per_event"),
                    ((pl.col("pt") * pl.col("weight")).sum() / pl.col("weight").sum()).alias("mean_pt_gev"),
                    ((pl.col("ek_gev") * pl.col("weight")).sum() / pl.col("weight").sum()).alias("mean_ek_gev"),
                    ((pl.col("v2") * pl.col("weight")).filter(pl.col("y_cm").abs() < 0.25).sum()
                     / pl.col("weight").filter(pl.col("y_cm").abs() < 0.25).sum()).alias("v2_mid"),
                ])
                .sort("species_id")
            )
        import pandas as pd
        df = load_particles(p_path, backend="pandas", kinematics=True)
        rows = []
        for sid, g in df.groupby("species_id", observed=True):
            w = g["weight"].to_numpy(dtype=np.float64)
            w_raw = float(w.sum())
            mid = np.abs(g["y_cm"].to_numpy()) < 0.25
            w_mid = float(w[mid].sum())
            rows.append({
                "species_id": int(sid),
                "species": SPECIES_NAMES[int(sid)],
                "A": int(g["A"].iloc[0]),
                "Z": int(g["Z"].iloc[0]),
                "mult_per_event": w_raw / n_ev,
                "mean_pt_gev": float((g["pt"].to_numpy() * w).sum() / w_raw) if abs(w_raw) > 1.0e-12 else 0.0,
                "mean_ek_gev": float((g["ek_gev"].to_numpy() * w).sum() / w_raw) if abs(w_raw) > 1.0e-12 else 0.0,
                "v2_mid": float((g["v2"].to_numpy()[mid] * w[mid]).sum() / w_mid) if abs(w_mid) > 1.0e-12 else 0.0,
            })
        return pd.DataFrame(rows).sort_values("species_id").reset_index(drop=True)

    def conservation_summary(self) -> Dict[str, float]:
        """Compute exact per-event conserved quantities (B, Q, E, Px, Py, Pz) from signed CTRP particle weights."""
        p_path = os.path.join(self.run_dir, self.manifest.get("files", {}).get("particles_final", "particles_final.ctrp"))
        cols = load_particles(p_path, backend="numpy", kinematics=False, species_names=False)
        hdr = cols["_header"]
        n_ev = float(max(1, hdr["n_events"]))
        w = cols["weight"].astype(np.float64) / n_ev
        a = cols["A"].astype(np.float64)
        z = cols["Z"].astype(np.float64)
        b_pos = float(np.sum(np.where(w > 0.0, w * a, 0.0)))
        b_neg = float(np.sum(np.where(w < 0.0, (-w) * a, 0.0)))
        return {
            "B_per_event": float(np.sum(w * a)),
            "Q_per_event": float(np.sum(w * z)),
            "E_gev_per_event": float(np.sum(w * cols["E"].astype(np.float64))),
            "Px_gev_per_event": float(np.sum(w * cols["px"].astype(np.float64))),
            "Py_gev_per_event": float(np.sum(w * cols["py"].astype(np.float64))),
            "Pz_gev_per_event": float(np.sum(w * cols["pz"].astype(np.float64))),
            "neg_flux_baryon_frac": (b_neg / b_pos) if b_pos > 1.0e-12 else 0.0,
        }

    def to_hdf5(self, out_h5_path: str) -> str:
        """Export final CTRP columns + metadata into an HDF5 file (`h5py`)."""
        import h5py
        p_path = os.path.join(self.run_dir, self.manifest.get("files", {}).get("particles_final", "particles_final.ctrp"))
        cols = load_particles(p_path, backend="numpy", kinematics=True, species_names=False)
        hdr = cols.pop("_header")
        with h5py.File(out_h5_path, "w") as h5:
            for k, v in hdr.items():
                h5.attrs[k] = v
            grp = h5.create_group("particles")
            for k, arr in cols.items():
                grp.create_dataset(k, data=np.asarray(arr), compression="gzip", compression_opts=4)
        return out_h5_path

    def to_parquet(self, out_parquet_path: str) -> str:
        """Export final CTRP table to Apache Parquet (via Polars or Pandas+PyArrow)."""
        df = self.particles(kinematics=True)
        if hasattr(df, "write_parquet"):
            df.write_parquet(out_parquet_path)
        else:
            df.to_parquet(out_parquet_path, index=False)
        return out_parquet_path


def load_run(run_dir: str, backend: str = "auto") -> TransportRun:
    return TransportRun(run_dir, backend=backend)


def eval_periodic_slater_occupation(
    cols_or_path: Union[str, Dict[str, np.ndarray]],
    box_L_fm: float,
    L_wp_fm2: float = 2.15,
    max_events: int = 8,
    n_half_modes: int = 7,
) -> Dict[str, np.ndarray]:
    """
    Evaluate the exact periodic-torus Bloch Slater-determinant one-body occupation
    P_{n,n} = [C (C^H C + eps I)^{-1} C^H]_{n,n} in [0, 1] (with exact trace sum_n P_{n,n} == N_f)
    and the incoherent Hartree occupation sum_m |<p_n | phi_m>|^2 from a CTRP table.
    """
    cols = load_particles(cols_or_path, backend="numpy", kinematics=False, species_names=False) if isinstance(cols_or_path, str) else cols_or_path
    hbarc = 0.1973269804
    dp_m = 2.0 * math.pi * hbarc / float(box_L_fm)
    ns = np.arange(-n_half_modes, n_half_modes + 1)
    gx, gy, gz = np.meshgrid(ns, ns, ns, indexing="ij")
    p_modes = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1) * dp_m
    pmag_m = np.linalg.norm(p_modes, axis=1)

    f_as_m = np.zeros(len(p_modes), dtype=np.float64)
    f_ht_m = np.zeros(len(p_modes), dtype=np.float64)
    ev_ids = np.asarray(cols["event_id"])
    sps = np.asarray(cols["species_id"])
    nsec = 0
    for e in range(max_events):
        for sp_id in (0, 1):
            idx = np.where((ev_ids == e) & (sps == sp_id))[0]
            if len(idx) == 0:
                continue
            for sm in (0, 1):
                sel = idx[sm::2]
                if len(sel) == 0:
                    continue
                nsec += 1
                r = np.stack([cols["x"][sel], cols["y"][sel], cols["z"][sel]], axis=1).astype(np.float64)
                p = np.stack([cols["px"][sel], cols["py"][sel], cols["pz"][sel]], axis=1).astype(np.float64)
                dpq = p_modes[:, None, :] - p[None, :, :]
                amp = np.exp(-(L_wp_fm2 / (hbarc ** 2)) * np.sum(dpq ** 2, axis=-1))
                amp /= np.sqrt(np.maximum(1.0e-15, np.sum(amp ** 2, axis=0, keepdims=True)))
                ph = -(1.0 / hbarc) * (p_modes @ r.T)
                C = amp * (np.cos(ph) + 1j * np.sin(ph))
                B = (C.conj().T @ C) + 1.0e-6 * np.eye(len(sel))
                Y = np.linalg.solve(np.linalg.cholesky(B), C.conj().T)
                f_as_m += np.sum(np.abs(Y) ** 2, axis=0)
                f_ht_m += np.sum(amp ** 2, axis=1)

    if nsec > 0:
        f_as_m /= nsec
        f_ht_m /= nsec
    p_grid = np.linspace(0.015, 0.45, 24)
    sig = 0.55 * dp_m
    w = np.exp(-0.5 * ((pmag_m[None, :] - p_grid[:, None]) / sig) ** 2)
    w_sum = np.maximum(1.0e-15, np.sum(w, axis=1))
    return {
        "p_gev": p_grid,
        "f_slater": (w @ f_as_m) / w_sum,
        "f_hartree": (w @ f_ht_m) / w_sum,
        "trace_per_sector": float(np.sum(f_as_m)),
    }


CFSF_HEADER_FMT = "<IIQ4i8d"
CFSF_HEADER_SIZE = 96
CFSF_RECORD_DTYPE = np.dtype([
    ("step", "<i4"), ("cell_id", "<i4"), ("flags", "<i4"),
    ("t_fm", "<f4"), ("x_fm", "<f4"), ("y_fm", "<f4"), ("z_fm", "<f4"),
    ("dSigma0", "<f4"), ("dSigmax", "<f4"), ("dSigmay", "<f4"), ("dSigmaz", "<f4"),
    ("dSigma0_star", "<f4"),
    ("vx_e", "<f4"), ("vy_e", "<f4"), ("vz_e", "<f4"),
    ("nB_fm3", "<f4"), ("Yp", "<f4"), ("e_th_mev", "<f4"),
    ("T_mev", "<f4"), ("muB_mev", "<f4"), ("muQ_mev", "<f4"),
    ("mu_pi_mev", "<f4"), ("mu_qpi_mev", "<f4"),
    ("dB_hydro", "<f4"), ("dQ_hydro", "<f4"), ("dE_hydro_gev", "<f4"),
    ("Pxx_star", "<f4"), ("Pxy_star", "<f4"), ("Pxz_star", "<f4"),
    ("Pyy_star", "<f4"), ("Pyz_star", "<f4"), ("Pzz_star", "<f4"),
])


def read_cfsf_header(path: str) -> Dict[str, Any]:
    with open(path, "rb") as f:
        raw = f.read(CFSF_HEADER_SIZE)
    if len(raw) < CFSF_HEADER_SIZE:
        raise ValueError(f"{path}: truncated CFSF header ({len(raw)} < {CFSF_HEADER_SIZE} bytes)")
    (
        magic, version, n_elements, n_events, nx, ny, nz,
        box_L_fm, n_fr_fm3, elab_amev, impact_b_fm, mean_T_mev, total_B_flux, total_Q_flux, neg_flux_frac,
    ) = struct.unpack(CFSF_HEADER_FMT, raw)
    if magic != CFSF_MAGIC:
        raise ValueError(f"{path}: invalid CFSF magic 0x{magic:08X} (expected 0x{CFSF_MAGIC:08X})")
    if version != 1:
        raise ValueError(f"{path}: unsupported CFSF version {version}")
    return {
        "n_elements": int(n_elements),
        "n_events": int(n_events),
        "grid_shape": (int(nx), int(ny), int(nz)),
        "box_L_fm": float(box_L_fm),
        "n_fr_fm3": float(n_fr_fm3),
        "elab_amev": float(elab_amev),
        "impact_b_fm": float(impact_b_fm),
        "mean_T_mev": float(mean_T_mev),
        "total_B_flux": float(total_B_flux),
        "total_Q_flux": float(total_Q_flux),
        "neg_flux_frac": float(neg_flux_frac),
    }


def load_freezeout_surface(path: str, backend: str = "auto", memmap: bool = True) -> Any:
    hdr = read_cfsf_header(path)
    n_el = hdr["n_elements"]
    mode_be = resolve_backend(backend)
    if n_el == 0:
        arr = np.empty(0, dtype=CFSF_RECORD_DTYPE)
    elif memmap:
        arr = np.memmap(path, dtype=CFSF_RECORD_DTYPE, mode="r", offset=CFSF_HEADER_SIZE, shape=(n_el,))
    else:
        with open(path, "rb") as f:
            f.seek(CFSF_HEADER_SIZE)
            arr = np.frombuffer(f.read(n_el * CFSF_RECORD_DTYPE.itemsize), dtype=CFSF_RECORD_DTYPE).copy()
    cols: Dict[str, Any] = {name: arr[name] for name in CFSF_RECORD_DTYPE.names}
    cols["is_cap"] = (arr["flags"] & 1).astype(bool)
    cols["is_box_wall"] = ((arr["flags"] >> 1) & 1).astype(bool)
    if mode_be == "polars":
        import polars as pl
        return pl.DataFrame({k: np.asarray(v) for k, v in cols.items()})
    if mode_be == "pandas":
        import pandas as pd
        df = pd.DataFrame({k: np.asarray(v) for k, v in cols.items()}, copy=False)
        df.attrs.update(hdr)
        return df
    cols["_header"] = hdr
    return cols


def _cli() -> int:
    if len(sys.argv) < 2:
        print("Usage: python3 python/cluster_transport_io.py <run_dir_or_file.ctrp>")
        return 1
    target = sys.argv[1]
    if os.path.isdir(target):
        run = load_run(target)
        print(f"=== Run Summary: {run.run_dir} (backend={run.backend}) ===")
        print(json.dumps(run.manifest, indent=2))
        print("\n=== 5-Invariant Conservation Audit (from CTRP signed weights) ===")
        print(json.dumps(run.conservation_summary(), indent=2))
        print("\n=== Final Particle Yields & Flow Summary ===")
        print(run.yield_summary().to_string() if hasattr(run.yield_summary(), "to_string") else run.yield_summary())
    else:
        hdr = read_ctrp_header(target)
        df = load_particles(target)
        print(f"=== CTRP Binary Table: {target} (rows={hdr['n_rows']}, events={hdr['n_events']}) ===")
        print(df.head(12))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
