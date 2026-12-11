"""Export the frame at the end of the calcium influx for the comparison with electron microscopy (qtft-EMcomparison:
3D FIB-SEM and virtual 2D SEM sections).

Frame, checks and clusters come from export.py: the last traj.dump frame at or before Params.influx_end_step
(or at or before time_s, a chosen time since the production start), clusters from the bond graph numbered by size within a replica, every replica checked before anything is written.

Only encapsulins (Qt) are exported (ferritin is below EM resolution), but ferritin defines the cluster
connectivity (Qt-Ft-Qt bridges): the clusters are the true 3D clusters, connected components of the bond graph
incl. ferritin. A Qt in a component with more than one particle is clustered (a Qt-Ft dimer already counts).

Every Qt has two positions:
- x_nm, y_nm, z_nm: its centre in the simulation box. Periodic box: wrapped into [0, L) along every axis; a
  cluster crossing a periodic face appears split at opposite faces. Walls (boundary "reflect" or "harmonic"): the
  box frame as dumped (walls at 0 and L). Nothing is shifted, so the clusters keep their arrangement relative to
  each other (virtual sections, distance-based grouping across the periodic box).
- x_unwrapped_nm, ...: the centre with its cluster unwrapped along the bonds (minimum image along a spanning tree,
  structure.unwrap_clusters), in the frame of the box (not shifted); equal to the box position with walls. A
  cluster that spans the box (periodic: wraps around it; walls: touches both opposite walls) is `percolating`
  and has no defined unwrapped shape.
Positions are rounded to POSITION_DECIMALS (1e-6 nm); the box positions are wrapped after rounding, so no value
reads back as L.

Every replica must pass the checks of export.py (counts, fragments, bond lengths, unwrap); in addition the box in
traj.dump must equal Params.box with its origin at 0, and every box position must lie in the box. em_export_run
additionally needs every replica finished and all at the same frame. Otherwise ExportError is raised and nothing
is written.

Output: qt_positions.csv, metadata.json and check_projections.png (plot=True) in every <run>/rep_XX/em_export/;
all replicas pooled in <run>/em_export/ (CSV and metadata). Read the CSV with keep_default_na=False (empty
`spans`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .export import ExportError, check_replica, check_run, counts, frame_text, pool, target_step
from .params import Params
from .structure import WALL_TOUCH

CSV_NAME = "qt_positions.csv"
JSON_NAME = "metadata.json"
PLOT_NAME = "check_projections.png"
OUT_SUBDIR = "em_export"
BOX_TOLERANCE_NM = 1e-6       # traj.dump box bounds vs Params.box
POSITION_DECIMALS = 6         # positions rounded to 1e-6 nm (box positions before the final wrap)
UNWRAPPED = ["x_unwrapped_nm", "y_unwrapped_nm", "z_unwrapped_nm"]
REPLICA_COLUMNS = ["label", "particle_id", "x_nm", "y_nm", "z_nm", *UNWRAPPED, "radius_nm", "cluster",
                   "cluster_size_qt", "cluster_size_particles", "is_clustered", "spans", "percolating",
                   "touches_wall", "wall_gap_nm"]
POOLED_COLUMNS = ["label", "replica", "label_in_replica", "particle_id", "x_nm", "y_nm", "z_nm", *UNWRAPPED,
                  "radius_nm", "cluster", "cluster_in_replica", "cluster_size_qt", "cluster_size_particles",
                  "is_clustered", "spans", "percolating", "touches_wall", "wall_gap_nm"]

__all__ = ["ExportError", "em_export", "em_export_run"]


def _column_doc(periodic: bool, pooled: bool) -> dict:
    """Meaning of the CSV columns (for the metadata), worded for a periodic box or for walls."""
    if periodic:
        xyz = "centre in the simulation box, wrapped into [0, L) along every axis (periodic box)"
        unwrapped = ("centre with its cluster unwrapped along the bonds (minimum image), in the box frame, not "
                     "shifted; undefined shape for percolating clusters")
        spans = "axes along which the cluster wraps around the periodic box ('' = none)"
        perc = "cluster wraps around the periodic box along at least one axis"
    else:
        xyz = "centre in the box frame, walls at 0 and L (as dumped, not shifted)"
        unwrapped = "equal to x_nm, y_nm, z_nm (no periodic images with walls)"
        spans = f"axes along which the cluster touches both opposite walls (within {WALL_TOUCH} nm; '' = none)"
        perc = "cluster touches both opposite walls along at least one axis"
    doc = {
        "label": "running number of the encapsulin (1..n)" + (" in the run" if pooled else " in the replica"),
        "particle_id": "LAMMPS atom ID",
        "x_nm, y_nm, z_nm": xyz + f", rounded to 1e-{POSITION_DECIMALS} nm",
        "x_unwrapped_nm, y_unwrapped_nm, z_unwrapped_nm": unwrapped + f", rounded to 1e-{POSITION_DECIMALS} nm",
        "radius_nm": "effective Qt radius of the simulation (Params.radius_qt)",
        "cluster": ("run-wide ID of the true 3D cluster (bond graph incl. ferritin)" if pooled else
                    "ID of the true 3D cluster (bond graph incl. ferritin), numbered by size (1 = largest)"),
        "cluster_size_qt": "number of Qt in the cluster",
        "cluster_size_particles": "number of particles in the cluster incl. ferritin",
        "is_clustered": "cluster has more than one particle (a Qt-Ft dimer counts)",
        "spans": spans,
        "percolating": perc,
        "touches_wall": (f"a particle surface (Qt or Ft) of the cluster is within {WALL_TOUCH} nm of a wall "
                         "(always False in a periodic box)"),
        "wall_gap_nm": "smallest surface-wall gap over all particles of the cluster (empty in a periodic box)",
    }
    if pooled:
        doc |= {"replica": "replica folder (rep_01, ...)",
                "label_in_replica": f"label in the replica's own export (rep_XX/{OUT_SUBDIR}/)",
                "cluster_in_replica": "cluster ID within the replica, numbered by size (1 = largest)"}
    return doc


# ------------------------------------------------------------------------------------------------ one replica
def _dump_box(path: Path) -> np.ndarray:
    """Box bounds of the first frame of traj.dump: array (3, 2) of lo, hi for x, y, z."""
    with open(path) as f:
        for line in f:
            if line.startswith("ITEM: BOX BOUNDS"):
                return np.array([[float(v) for v in next(f).split()[:2]] for _ in range(3)])
    raise ExportError(f"{path}: no 'ITEM: BOX BOUNDS' header")


def _box_positions(raw: np.ndarray, box: np.ndarray, periodic: bool) -> np.ndarray:
    """Centres in the box: rounded to POSITION_DECIMALS, wrapped into [0, L) (periodic) or as dumped (walls).
    Rounding comes before the final wrap, so a centre a hair below L ends at 0, never at L."""
    pos = np.round(np.mod(raw, box) if periodic else raw, POSITION_DECIMALS)
    if periodic:
        at_l = pos >= box
        pos[at_l] -= box[np.nonzero(at_l)[1]]
    return pos + 0.0                                                # -0.0 -> 0.0


def _replica(rep_dir: Path, checked: dict, p: Params) -> dict:
    """Table of one replica from export.check_replica (box and unwrapped positions), with the box check, the
    wrap summary and (walls) the wall leaks. Raises ExportError if the dump box differs from Params.box or a
    centre is outside."""
    name = checked["name"]
    box = np.array(p.box, dtype=float)
    bounds = _dump_box(rep_dir / "traj.dump")
    if np.abs(bounds[:, 0]).max() > BOX_TOLERANCE_NM or np.abs(bounds[:, 1] - box).max() > BOX_TOLERANCE_NM:
        raise ExportError(f"{name}: traj.dump box {bounds.tolist()} differs from Params.box {box.tolist()} "
                          "with origin 0")

    q = checked["qt"]
    raw = q[["x", "y", "z"]].to_numpy(dtype=float)
    pos = _box_positions(raw, box, p.periodic)
    inside = (pos >= 0) & ((pos < box) if p.periodic else (pos <= box))
    if not inside.all():
        raise ExportError(f"{name}: {int((~inside.all(axis=1)).sum())} encapsulin centres outside the box")
    outside = (raw < 0) | (raw >= box)
    wrap = {"n_wrapped": int(outside.any(axis=1).sum()),
            "max_outside_nm": float(max(0.0, (-raw).max(), (raw - box).max())) if len(raw) else 0.0}
    unwrapped = np.round(q[["xu", "yu", "zu"]].to_numpy(dtype=float), POSITION_DECIMALS) + 0.0

    leaks = None
    if not p.periodic:
        depth = p.radius_qt - np.minimum(raw, box - raw).min(axis=1)        # sphere beyond a face
        leaks = {"n_encapsulins_beyond_wall": int((depth > 0).sum()),
                 "max_depth_nm": float(max(depth.max(), 0.0)) if len(depth) else 0.0}

    n_qt_cluster = q.groupby("cluster").size()
    table = pd.DataFrame({
        "label": np.arange(1, len(q) + 1),
        "particle_id": q["particle_id"].to_numpy(),
        "x_nm": pos[:, 0], "y_nm": pos[:, 1], "z_nm": pos[:, 2],
        **dict(zip(UNWRAPPED, unwrapped.T)),
        "radius_nm": p.radius_qt,
        "cluster": q["cluster"].to_numpy(),
        "cluster_size_qt": q["cluster"].map(n_qt_cluster).to_numpy(),
        **{c: q[c].to_numpy() for c in ("cluster_size_particles", "is_clustered", "spans", "percolating",
                                        "touches_wall", "wall_gap_nm")},
    })[REPLICA_COLUMNS]
    return {**{k: checked[k] for k in ("name", "step", "bond_check", "unwrap_check", "fragment_check", "source")},
            "table": table, "wrap": wrap, "leaks": leaks}


# ------------------------------------------------------------------------------------------------ metadata
def _metadata(p: Params, reps: list[dict], table: pd.DataFrame, run_dir: Path, time_s: float | None) -> dict:
    """Metadata of one replica (reps of length 1, table of the replica) or of the pooled run."""
    pooled = "replica" in table.columns
    box = [float(v) for v in p.box]
    volume_um3 = math.prod(box) * 1e-9
    step = reps[0]["step"]
    if p.periodic:
        coordinates = ("x_nm, y_nm, z_nm: Qt centres in the simulation box, wrapped into [0, L) along every axis, "
                       "not shifted (clusters crossing a periodic face appear split at opposite faces); "
                       "x/y/z_unwrapped_nm: clusters unwrapped along the bonds, box frame, not shifted")
        leaks = None
    else:
        wall = {"reflect": "reflecting walls (fix wall/reflect)", "harmonic": "soft harmonic walls (fix wall/harmonic)"}
        coordinates = (f"Qt centres in the box frame (walls at 0 and L), as dumped, not shifted; box with "
                       f"{wall[p.boundary]} on all faces, acting on the particle surface; unwrapped = box positions")
        leaks = {"n_encapsulins_beyond_wall": sum(r["leaks"]["n_encapsulins_beyond_wall"] for r in reps),
                 "max_depth_nm": max(r["leaks"]["max_depth_nm"] for r in reps)}
    return {
        "source_run": f"{run_dir.parent.name}/{run_dir.name}",
        "run_name": run_dir.name,
        "n_replicas": len(reps),
        "replicas": [r["name"] for r in reps],
        "source_trajectories": [r["source"] for r in reps],
        "frame": frame_text(p, time_s),
        "requested_time_s": time_s,                                  # None: end of the influx
        "step": step, "time_s": step * p.timestep * 1e-9,           # production step and time since its start
        "influx_end_step": int(p.influx_end_step),
        "influx_end_time_s": p.influx_end_step * p.timestep * 1e-9,
        "frame_gap_steps": int(target_step(p, time_s) - step),      # to the end of the influx or time_s
        "frame_gap_s": (target_step(p, time_s) - step) * p.timestep * 1e-9,
        "boundary": p.boundary,
        "periodic": p.periodic,
        "wall_touch_nm": None if p.periodic else WALL_TOUCH,
        "wall_stiffness": ({"Qt": p.wall_k_qt, "Ft": p.wall_k_ft, "unit": "zJ/nm^2",
                            "energy": "k (r - d)^2, d = centre-face distance < r"}
                           if p.boundary == "harmonic" else None),
        "wall_leaks": leaks,
        "box_size_xyz_nm": box,
        "box_origin_xyz_nm": [0.0, 0.0, 0.0],
        "box_volume_um3": volume_um3,
        "coordinates": coordinates,
        "unwrap_method": "structure.unwrap_clusters: bond graph (traj.dump id <-> bonds.dump atom IDs), "
                         "minimum image along a breadth-first spanning tree",
        "position_resolution_nm": 10.0 ** -POSITION_DECIMALS,
        "qt_radius_nm": p.radius_qt,
        "qt_diameter_nm": 2 * p.radius_qt,
        "n_qt_per_replica": int(p.n_qt),
        "qt_per_um3": p.n_qt / volume_um3,
        **counts(table),
        "columns": _column_doc(p.periodic, pooled),
        "checks": {
            "export_checks": "counts, fragment, bond and unwrap checks of export.check_replica passed",
            "box": "traj.dump box bounds equal Params.box with origin 0",
            "wrap": {r["name"]: r["wrap"] for r in reps},
            "bond_check": {r["name"]: r["bond_check"] for r in reps},
            "unwrap_check": {r["name"]: r["unwrap_check"] for r in reps},
            "fragment_check": {r["name"]: r["fragment_check"] for r in reps},
        },
        "per_replica": ({r["name"]: {**counts(table[table["replica"] == r["name"]]), "wall_leaks": r["leaks"]}
                         for r in reps} if pooled
                        else {reps[0]["name"]: {**counts(table), "wall_leaks": reps[0]["leaks"]}}),
        "parameters": p.to_dict(),
    }


# ------------------------------------------------------------------------------------------------ writing
def _write(out: Path, table: pd.DataFrame, meta: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / CSV_NAME, index=False)
    (out / JSON_NAME).write_text(json.dumps(meta, indent=2))


def _check_plot(table: pd.DataFrame, box, out: Path, name: str, periodic: bool) -> None:
    """x-y, x-z and y-z projections of one replica in the box (free Qt grey, clusters coloured, percolating
    black), box or walls outlined."""
    free = ~table["is_clustered"]
    perc = table["percolating"]
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained")
    for ax, (a, b) in zip(axs, (("x", "y"), ("x", "z"), ("y", "z"))):
        ax.scatter(table.loc[free, f"{a}_nm"], table.loc[free, f"{b}_nm"], s=1, c="0.75", lw=0)
        c = table[~free & ~perc]
        ax.scatter(c[f"{a}_nm"], c[f"{b}_nm"], s=2, c=c["cluster"] % 20, cmap="tab20", lw=0)
        if perc.any():
            ax.scatter(table.loc[perc, f"{a}_nm"], table.loc[perc, f"{b}_nm"], s=2, c="k", lw=0, label="percolating")
        la, lb = box["xyz".index(a)], box["xyz".index(b)]
        ax.add_patch(plt.Rectangle((0, 0), la, lb, fill=False, lw=0.8, ls="--", color="k"))
        ax.set_aspect("equal")
        ax.set_xlabel(f"{a} (nm)")
        ax.set_ylabel(f"{b} (nm)")
    if perc.any():
        axs[0].legend(loc="upper right", fontsize=7, frameon=False)
    frame = "wrapped into the periodic box" if periodic else "box frame, dashed = walls"
    fig.suptitle(f"{name}: Qt in the box ({frame}; full projections; grey = free)", fontsize=9)
    fig.savefig(out / PLOT_NAME, dpi=200)
    plt.close(fig)


def _write_replica(rep_dir: Path, rep: dict, p: Params, plot: bool, time_s: float | None) -> Path:
    out = rep_dir / OUT_SUBDIR
    _write(out, rep["table"], _metadata(p, [rep], rep["table"], rep_dir.parent, time_s))
    if plot:
        _check_plot(rep["table"], [float(v) for v in p.box], out, rep["name"], p.periodic)
    return out


# ------------------------------------------------------------------------------------------------ public
def em_export(rep_dir: str | Path, plot: bool = True, time_s: float | None = None) -> Path:
    """Export one replica to <rep>/em_export/ (qt_positions.csv, metadata.json, check_projections.png). For
    checking a single replica; does not require it to be finished. The comparison uses the pooled run export
    (em_export_run). time_s: as there."""
    rep_dir = Path(rep_dir).expanduser()
    p = Params.load(rep_dir.parent / "params.json")
    rep = _replica(rep_dir, check_replica(rep_dir, p, time_s), p)
    return _write_replica(rep_dir, rep, p, plot, time_s)


def em_export_run(run_dir: str | Path, plot: bool = True, time_s: float | None = None) -> Path:
    """Export every replica of a run (<rep>/em_export/) and pool them in <run>/em_export/: the Qt table with a
    `replica` column, `label_in_replica`, `cluster_in_replica` and run-wide `cluster` / `label` IDs, and the run
    metadata (pooled counts and checks, per-replica summaries). Returns <run>/em_export/.

    All replicas must be finished and pass all checks; otherwise ExportError is raised and nothing is written.
    Works with a single replica. time_s: the frame at or before this time [s since the production start] instead
    of the end of the influx (None); recorded as requested_time_s in the metadata."""
    run_dir = Path(run_dir).expanduser()
    p, rep_dirs, checked = check_run(run_dir, time_s)                     # all checks before anything is written
    reps = [_replica(rep_dir, c, p) for rep_dir, c in zip(rep_dirs, checked)]
    pooled = pool([(r["name"], r["table"].rename(columns={"label": "label_in_replica"})) for r in reps])
    pooled = pooled[POOLED_COLUMNS]

    for rep_dir, r in zip(rep_dirs, reps):
        _write_replica(rep_dir, r, p, plot, time_s)
    out = run_dir / OUT_SUBDIR
    _write(out, pooled, _metadata(p, reps, pooled, run_dir, time_s))
    return out
