"""Simulation data for the manuscript figures of a run, written to <run>/manuscript_figures/simulation_data/.

The figures themselves are drawn by qtft-EMcomparison, which reads these files and <run>/em_export/ (it never imports
qtft). Everything that needs the trajectory or the parameters of the run is prepared here:

- snapshots.csv: all particles (Qt and Ft) of the first replica at a few times, positions in the box (periodic:
  wrapped into [0, L)) and the number of bonds. Default times: end of the baseline, SNAPSHOT_INFLUX_S into the influx
  and end of the influx, each the last frame at or before that time.
- coordination.csv: particles per number of bonds at the end of the influx, per replica and species.
time_s chooses another export time instead of the end of the influx (as em_export_run; both must use the same):
coordination.csv is then at that time and the default snapshots end there.
- calcium.csv: calcium and calmodulin loading over the production.
- metadata.json: frames, the values of the model panel (sizes, r0, rates, wobble), all parameters and the qtft commits (run built, exported).

All replicas must be finished and pass the checks of export.py (counts, fragments, bond lengths, unwrap, same frame),
otherwise ExportError is raised and nothing is written. No matplotlib here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .build import git_info
from .export import ExportError, check_run, frame_text, target_step
from .params import Params
from .read import dump_steps, read_bonds, read_dump

OUT_SUBDIR = Path("manuscript_figures") / "simulation_data"
SNAPSHOT_INFLUX_S = 5.0       # default second snapshot: this long after the influx start [s]
POSITION_DECIMALS = 3         # snapshot positions rounded to 1e-3 nm (drawing only)
CALCIUM_POINTS = 1001         # points of calcium.csv
SPECIES = {1: "Qt", 2: "Ft"}

__all__ = ["manuscript_export"]


def _default_times(p: Params, time_s: float | None = None) -> list[float]:
    """End of the baseline, SNAPSHOT_INFLUX_S into the influx (at most the middle up to the end), end of the influx
    or time_s [s]."""
    end = target_step(p, time_s) * p.timestep * 1e-9
    if p.t_influx_s <= 0 or end <= p.t_on_s:
        return [0.0, end] if end > 0 else [0.0]
    return [p.t_on_s, p.t_on_s + min(SNAPSHOT_INFLUX_S, (min(end, p.t_off_s) - p.t_on_s) / 2), end]


def _snapshot_steps(rep_dir: Path, p: Params, times_s) -> list[int]:
    """Last traj.dump step at or before every time, in increasing order without repeats."""
    available = np.array(sorted(dump_steps(rep_dir / "traj.dump")))
    steps = []
    for t in times_s:
        if not 0 <= t <= p.prod_steps * p.timestep * 1e-9 * (1 + 1e-9):
            raise ValueError(f"snapshot time {t:g} s is outside the production (0 to "
                             f"{p.prod_steps * p.timestep * 1e-9:g} s)")
        before = available[available <= round(t * 1e9 / p.timestep)]
        if not len(before):
            raise ExportError(f"{rep_dir.name}: no traj.dump frame at or before {t:g} s")
        steps.append(int(before[-1]))
    return sorted(set(steps))


def _degree(ids: np.ndarray, bonds: np.ndarray) -> np.ndarray:
    """Number of bonds of every particle, in the order of ids."""
    if not np.isin(bonds, ids).all():
        raise ExportError("bonds.dump refers to atom IDs that are not in traj.dump")
    return np.bincount(bonds.ravel(), minlength=ids.max() + 1)[ids]


def _frame(rep_dir: Path, step: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Atoms and bonds per particle of one frame."""
    out = []
    for name, reader in (("traj.dump", read_dump), ("bonds.dump", read_bonds)):
        found, data = next(reader(rep_dir / name, start=step), (None, None))
        if found != step:
            raise ExportError(f"{rep_dir.name}: step {step} missing in {name}")
        out.append(data)
    atoms, bonds = out
    return atoms, _degree(atoms["id"].to_numpy(), bonds)


def _snapshot(rep_dir: Path, p: Params, step: int) -> pd.DataFrame:
    atoms, degree = _frame(rep_dir, step)
    if len(atoms) != p.n_qt + p.n_ft or atoms["id"].nunique() != len(atoms):
        raise ExportError(f"{rep_dir.name}: step {step} has {len(atoms)} particles, expected {p.n_qt + p.n_ft}")
    pos, box = atoms[["x", "y", "z"]].to_numpy(float), np.array(p.box)
    pos = np.round(np.mod(pos, box) if p.periodic else pos, POSITION_DECIMALS)
    if p.periodic:
        pos = np.where(pos >= box, 0.0, pos)              # rounded up to L: the same place as 0
    return pd.DataFrame({
        "time_s": round(step * p.timestep * 1e-9, 9), "step": step, "particle_id": atoms["id"].to_numpy(),
        "species": atoms["type"].map(SPECIES).to_numpy(), "x_nm": pos[:, 0], "y_nm": pos[:, 1], "z_nm": pos[:, 2],
        "n_bonds": degree,
    }).sort_values("particle_id", ignore_index=True)


def _coordination(rep_dir: Path, step: int) -> pd.DataFrame:
    """Particles per number of bonds (0, 1, ...) of both species in one frame."""
    atoms, degree = _frame(rep_dir, step)
    types = atoms["type"].to_numpy()
    parts = []
    for t, species in SPECIES.items():
        n = np.bincount(degree[types == t])
        parts.append(pd.DataFrame({"replica": rep_dir.name, "species": species, "n_bonds": np.arange(len(n)),
                                   "n_particles": n}))
    return pd.concat(parts, ignore_index=True)


def _calcium(p: Params) -> pd.DataFrame:
    t = np.linspace(0.0, p.prod_steps * p.timestep * 1e-9, CALCIUM_POINTS)
    ca = p.calcium(t)
    return pd.DataFrame({"time_s": t, "calcium_uM": ca, "loading": p.loading(ca)})


def _metadata(p: Params, run_dir: Path, rep_dirs: list[Path], steps: list[int], end_step: int,
              checked: list[dict], time_s: float | None) -> dict:
    built = json.loads((run_dir / "params.json").read_text()).get("git")
    return {
        "source_run": f"{run_dir.parent.name}/{run_dir.name}",
        "run_name": run_dir.name,
        "replicas": [r.name for r in rep_dirs],
        "snapshots": {"replica": rep_dirs[0].name, "steps": steps,
                      "times_s": [round(s * p.timestep * 1e-9, 9) for s in steps]},
        "requested_time_s": time_s,                         # None: end of the influx
        "coordination": {"frame": frame_text(p, time_s), "step": end_step, "time_s": end_step * p.timestep * 1e-9},
        "boundary": p.boundary,
        "periodic": p.periodic,
        "box_size_xyz_nm": [float(v) for v in p.box],
        "model": {
            "qt_radius_nm": p.radius_qt, "ft_radius_nm": p.radius_ft,
            "bond_r0_nm": p.r0, "bind_radius_nm": p.r_bind,
            "bond_geometry": p.bond_geometry,
            "anchor_wobble_nm": p.anchor_wobble_nm if p.anchored else None,
            "k_on_per_s": p.k_on_per_s, "k_off_ca_per_s": p.k_off_ca_per_s, "k_off_free_per_s": p.k_off_free_per_s,
            "qt_per_um3": p.qt_per_um3, "ft_per_um3": p.ft_per_um3, "n_qt": p.n_qt, "n_ft": p.n_ft,
            "t_influx_start_s": p.t_on_s, "t_influx_end_s": p.t_off_s,
        },
        "columns": {
            "snapshots.csv": {"x_nm, y_nm, z_nm": "centre in the box" + (", wrapped into [0, L)" if p.periodic else ""),
                              "n_bonds": "bonds of the particle (0 = free)",
                              "species": "Qt or Ft", "time_s": "time since the start of the production"},
            "coordination.csv": {"n_bonds": "bonds per particle (0 = free)", "n_particles": "particles of the replica"},
            "calcium.csv": {"loading": "calmodulin loading f (0 to 1)"},
        },
        "checks": {r["name"]: {k: r[k] for k in ("bond_check", "unwrap_check", "fragment_check")} for r in checked},
        "qtft_commits": {"run_built": built, "exported": git_info()},
        "parameters": p.to_dict(),
    }


def manuscript_export(run_dir: str | Path, times_s=None, time_s: float | None = None) -> Path:
    """Write the simulation data of the manuscript figures to <run>/manuscript_figures/simulation_data/ and return
    that folder. times_s: times of the snapshots [s] (None: end of the baseline, 5 s into the influx, end of the
    influx or time_s); every time takes the last saved frame at or before it. time_s: export time [s since the
    production start] of coordination.csv, the same as for em_export_run (None: end of the influx)."""
    run_dir = Path(run_dir).expanduser().resolve()
    p, rep_dirs, checked = check_run(run_dir, time_s)            # all checks before anything is written
    end_step = checked[0]["step"]
    steps = _snapshot_steps(rep_dirs[0], p, _default_times(p, time_s) if times_s is None else list(times_s))
    snapshots = pd.concat([_snapshot(rep_dirs[0], p, s) for s in steps], ignore_index=True)
    coordination = pd.concat([_coordination(r, end_step) for r in rep_dirs], ignore_index=True)
    meta = _metadata(p, run_dir, rep_dirs, steps, end_step, checked, time_s)

    out = run_dir / OUT_SUBDIR
    out.mkdir(parents=True, exist_ok=True)
    for name, table in (("snapshots", snapshots), ("coordination", coordination), ("calcium", _calcium(p))):
        table.to_csv(out / f"{name}.csv", index=False)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    return out
