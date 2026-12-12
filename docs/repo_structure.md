# Repository structure and files

This page lists the folders of the repository and every file a run creates: the simulation input, the
simulation output, the analysis data and the figures. For the Python modules in `qtft/`, see the table in the
[README](../README.md#repository-layout).

Contents:

1. [Repository](#1-repository)
2. [Data folder `runs/`](#2-data-folder-runs)
3. [Simulation input](#3-simulation-input)
4. [Simulation output](#4-simulation-output)
5. [Analysis data](#5-analysis-data)
6. [Figures](#6-figures)
7. [Other outputs](#7-other-outputs)

"Written by" names the function that writes a file, or LAMMPS. The notebook sections refer to
`01_simulate_hek.ipynb` (simulation; `02_simulate_neurons.ipynb` has the same sections) and the analysis notebook
of a run, `<run>/notebooks/analysis.ipynb` (analysis); comparisons of several runs are in `03_compare_runs.ipynb`.

---

## 1. Repository

```
qtft-lammps/
├── 01_simulate_hek.ipynb     set parameters, build, run, monitor, sweeps, benchmark (HEK293T optoCRAC cycle)
├── 01_simulate_hek_new_parameters.ipynb   the same with a newer parameter set
├── 02_simulate_neurons.ipynb the same for one spontaneous calcium event in neurons
├── 03_compare_runs.ipynb     index of all runs, comparison of runs, EM comparison of several runs, notebooks of old runs
├── qtft/                     the Python package (all code; modules: see the README)
│   └── notebook_templates/   the notebooks of every run and sweep (analysis, animation, em_comparison, sweep_analysis)
├── pyproject.toml            the qtft package, installed editable (pip install -e .)
├── template.lmp              LAMMPS input template: model structure with {{placeholders}}, no numbers
├── job_template.slurm        Slurm job script template for runs on LRZ
├── lammps_plugins/
│   └── qtft_styles/          LAMMPS plugin qtftstyles.so with the project's own styles (source, build.sh; the .so is not committed)
├── tests/                    pytest tests (slow ones run short LAMMPS simulations)   gitignored
├── docs/
│   ├── install.md            installation on this PC and on LRZ
│   ├── physical_model_and_parameters.md   the physical model and the parameters of the current runs
│   ├── references.md         references for a materials and methods section
│   └── repo_structure.md     this page
├── environment.yml           conda environment "lammps"
├── pytest.ini                pytest settings   gitignored
├── README.md
├── lrz_local.json            personal LRZ settings (email for Slurm)   gitignored
└── runs/                     all simulation output (section 2)          gitignored
```

---

## 2. Data folder `runs/`

All simulation output goes to `runs/` inside the repository. It is gitignored and never committed. Everything
in `analysis/` can be regenerated from the replica files at any time.

```
runs/
├── index.csv                        one line per single, ensemble and sweep run
├── single/                          runs with n_replicas = 1
│   └── <run name>/                  same structure as below, with rep_01/ only
├── ensemble/                        runs with n_replicas > 1
│   └── <run name>/
│       ├── params.json              the record of the run
│       ├── launcher.log, launcher.pid
│       ├── job.slurm, replicas.txt, slurm_job.json, slurm-*.out    only with executor = "lrz"
│       ├── notebooks/               analysis.ipynb, animation.ipynb, em_comparison.ipynb of this run (build_run)
│       ├── rep_01/ … rep_NN/        one folder per replica
│       │   ├── in.lammps, status, pid, lammps.out
│       │   ├── log.lammps, traj.dump, bonds.dump, rdf.dat, coord_qt.hist, coord_ft.hist, final.data
│       │   ├── em_export/           only after the EM export
│       │   └── animation/           only after animate()
│       ├── em_export/               only after em_export_run(): all replicas pooled
│       ├── em_comparison/           only after the comparison with EM data (notebooks/em_comparison, qtft-EMcomparison)
│       ├── manuscript_figures/
│       │   ├── simulation_data/     only after manuscript_export(): data for the manuscript figures
│       │   └── Figure_LAMMPS-Simulation_*/    the manuscript figures (notebooks/em_comparison, qtft-EMcomparison)
│       └── analysis/                only after the analysis
│           ├── *.csv, *.json, ensemble_series.npz, summary_table.tex, report.pdf
│           └── figures/
│               └── <figure>/        <figure>.pdf/.svg/.png, every panel alone (45 × 40 mm), <panel>.pdf/.svg/.png, legends
├── comparisons/                     comparisons of several runs (the folder the notebooks pass as out_dir)
│   └── <name>/                      compare_report() output; em_comparison/ of several runs (03_compare_runs)
├── sweeps/                          only after build_sweep()
│   └── <sweep name>/
│       ├── sweep.json, launcher.log, launcher.pid, sweep_results.csv
│       ├── notebooks/               sweep_analysis.ipynb (build_sweep)
│       ├── job.slurm, replicas.txt, slurm_job.json    only with executor = "lrz" (one job array for the whole sweep)
│       ├── analysis/                only after sweep_report(): as for a comparison, plus figures/sweep_<result>/
│       └── <label>/                 one run folder per combination (with its own notebooks/)
├── benchmark/                       only after benchmark()
└── tuning/                          only after alpha_sweep()
```

`build_run()` creates `runs/` and its `single/` and `ensemble/` subfolders when needed. The subfolder follows
from `n_replicas`; the `group` parameter overrides it.

### Run names

The run folder is named by `Params.auto_name()`, unless `run_name` is set:

```
Qt20_Ft80_L4000_kon1860_koff0.008-0.2_anch5nm_Ca0.1-1uM_K0.5_rise5tau30_t10-30-150s_dt500ns_periodic
```

| Part | Meaning |
|---|---|
| `Qt20_Ft80` | Qt and Ft per µm³ in the full box after rounding the particle numbers (3 significant digits) |
| `L4000` | box edge in nm (`2000x3000x4000` for a rectangular box) |
| `kon1860` | k_on in 1/s at full calmodulin loading |
| `koff0.008-0.2` | k_off with Ca-loaded and with Ca-free calmodulin, in 1/s |
| `anch5nm` | only with `bond_geometry="anchored"` (the default): wobble δ of the attachment points in nm, `-q0.3` added if the share of the Qt end is not 0.5 (`anch5nm-q0.3`); free runs have no such part |
| `Ca0.1-1uM_K0.5` | resting and peak calcium, and the half-loading K, in µM |
| `rise5tau30` | rise time and pump-out time constant, in s |
| `t10-30-150s` | durations of baseline, influx and pump-out |
| `dt500ns` | time step |
| `periodic` | boundary (`periodic`, `reflect` or `harmonic`) |

The force constants, the bond constant and the Hill coefficient are not part of the name. Runs that differ only
in those, or only in execution settings and seeds, need their own `run_name`. `build_run(p, overwrite=True)`
replaces an existing folder only if it holds the same physical parameters (execution settings such as
`n_replicas` or the seed may differ) and none of its replicas is queued or running; otherwise delete the folder
by hand.

### `index.csv`

One line per single, ensemble and sweep run: group (`single`, `ensemble` or `sweeps/<name>`), name, date,
status counts, key parameters, `executor` (`local` or `lrz`), the parameters that differ from the defaults, and
the git commit. Written by `build_run()`, whenever a replica finishes, and by `fetch()`.

---

## 3. Simulation input

Written by `build_run()` (simulation, section 2) before LAMMPS starts.

| File | Content | Written by |
|---|---|---|
| `params.json` | **The record of the run**: all parameters (the particle amounts as densities `qt_per_um3`, `ft_per_um3`), derived values (particle numbers, k_BT, γ, α, p, …), check results, seeds of every replica, git commit, creation time | `build_run()` |
| `rep_XX/in.lammps` | the LAMMPS input of this replica, all numbers filled in from `template.lmp`; can be run by hand with `lmp -in in.lammps`. Anchored runs: oriented particles, `fix brownian/asphere`, `bond_style harmonic/anchor`; the plugin is loaded when the run uses one of its styles | `build_run()` |
| `job.slurm` | only with `executor = "lrz"`: Slurm job script, one array task per replica (cluster, partition, QOS, `mpi_procs` tasks, `slurm_mem`, `slurm_time`, email from `lrz_local.json`) | `build_run()`, `build_sweep()`, from `job_template.slurm` |
| `replicas.txt` | only with `executor = "lrz"`: the replica folders, one per line; array task i runs line i | `build_run()`, `build_sweep()` |

---

## 4. Simulation output

### LAMMPS files in `rep_XX/`

Everything in these files is computed by LAMMPS during the run; no Python or OVITO code runs during a
simulation. All files except `log.lammps` are written at the `traj.dump` steps (every `traj_every` steps).

| File | Content | Written by |
|---|---|---|
| `log.lammps` | full log: input commands, setup, timing, and the **thermo table** every `output_every` steps (YAML; columns below). Main source of all time series | LAMMPS |
| `traj.dump` | trajectory: `id type x y z ix iy iz radius cluster nbonds`. **Open in OVITO** | `template.lmp`: `dump custom` |
| `bonds.dump` | all bonds (`atom1 atom2`); anchored runs also `theta_qt theta_ft`, the angles (rad) between the bond and the anchor of each end (`compute bond/local b1 b2` from `bond_style harmonic/anchor`) | `template.lmp`: `dump local` |
| `rdf.dat` | Qt–Ft g(r) and coordination number (200 bins up to 118.5 nm by default); snapshots, not time averages | `template.lmp`: `compute rdf` |
| `coord_qt.hist`, `coord_ft.hist` | histogram of bonds per Qt (0 … `maxbond_qt`) and per Ft (0 … `maxbond_ft`) | `template.lmp`: `fix ave/histo` |
| `final.data` | final state: box, positions, type labels (1 Qt, 2 Ft), all bonds, coefficients; anchored runs also the orientations (`Ellipsoids` section; the anchors of the bonds are not stored and are set again from the current geometry by `read_data`). Opens in OVITO with bonds; can continue a run with `read_data` | `template.lmp`: `write_data` |
| `log.cite` | references for the LAMMPS features used (only some LAMMPS versions) | LAMMPS |

Columns of `traj.dump`:
- `type`: the type label `Qt` or `Ft`, shown as named types in OVITO.
- `ix iy iz`: periodic image flags; always 0 with walls, where `BOX BOUNDS` reads `ff ff ff`.
- `cluster`: ID of the bond-connected cluster; `nbonds`: bonds of the particle.

`rdf.dat` is a convenience: the g(r) can also be recomputed from `traj.dump` (OVITO coordination analysis,
LAMMPS `rerun`, or Python).

<details>
<summary>Thermo table in <code>log.lammps</code></summary>

One YAML block for the equilibration and one per production segment (`rate_update_every` steps). The step
counter restarts at 0 for the production, and every segment repeats the last step of the previous one.
`qtft.load_thermo(rep_dir)` joins the production blocks and drops the repeated steps.

| Column | Meaning |
|---|---|
| `Step` | time step (production: time = Step × Δt) |
| `PotEng`, `E_vdwl`, `E_bond` | potential energy: total, pair repulsion, bonds (zJ) |
| `c_pvir` | virial pressure from pair and bond forces only (no kinetic term, no wall forces; 1 unit = 1 MPa) |
| `Bonds` | number of bonds |
| `v_n_qt_bound`, `v_n_ft_bound` | Qt and Ft with at least one bond |
| `v_frac_bound` | fraction of all particles that are bound |
| `v_n_clusters` | number of clusters, free particles included |
| `v_mean_size`, `v_largest` | mean and largest cluster size (particles) |
| `v_mean_size_qt`, `v_mean_size_ft` | Qt (Ft) per cluster: number of Qt (Ft) / number of clusters with at least one Qt (Ft); a free particle is a cluster of 1 |
| `v_largest_qt`, `v_largest_ft` | most Qt (Ft) in one cluster (not necessarily the overall largest cluster) |
| `v_ca`, `v_f` | calcium (µM) and calmodulin loading f (production only) |
| `v_k_on_s`, `v_k_off_s` | binding rate per Qt–Ft pair in contact and unbinding rate per bond (1/s; production only) |
| `v_n_broken` | bonds broken since the production start (production only) |
| `v_f_mono` … `v_f_vlarge` | fraction of particles in monomers, small, medium, large and very large clusters |
| `v_deg_qt_mean`, `v_deg_ft_mean`, `v_deg_qt_max`, `v_deg_ft_max` | mean (over bound particles) and maximum bonds per Qt and Ft |
| `v_bond_mean`, `v_bond_max` | mean and maximum bond length (nm) |
| `v_ebond_per_bond` | bond energy per bond (zJ); free bonds: stretching only, anchored bonds: stretching and bending of both ends; relaxed bonds at Δt = 500 ns ≈ 0.8 k_BT free, ≈ 2.8 k_BT anchored (k_BT/2 per degree of freedom, widened by the finite time step) |
| `S/CPU`, `CPULeft` | steps per second, and the time left of the current production segment (s) |

Kinetic energy and temperature are not logged: they have no meaning in overdamped Brownian dynamics.

</details>

### Run control

| File | Content | Written by |
|---|---|---|
| `rep_XX/status` | one word: `built` → `queued` → `running` → `done`, `failed` or `stopped`; its last change is the end time of the replica | `build_run()`, the launcher; on LRZ `job.slurm` |
| `rep_XX/pid` | process ID of LAMMPS, used by `stop()` (LRZ: the Slurm job ID of the array task); its time is the start time | the launcher; on LRZ `job.slurm` |
| `rep_XX/lammps.out` | terminal output of LAMMPS and MPI; usually almost empty. **Look here first when a run fails** | the launcher |
| `launcher.log` | log of the background launcher: start and end of every replica, a summary every minute (done, running, queued, estimated end) and a line per running replica; follow it with `tail -f launcher.log` | `start()` (simulation, section 3) |
| `launcher.pid` | process ID of the launcher, used by `stop()` | `start()` |
| `slurm_job.json` | only with `executor = "lrz"`: Slurm job ID, cluster, folder on LRZ, submission time; used by `progress`, `watch`, `stop`, `fetch` | `start()` |
| `slurm-<job>_<task>.out` | only with `executor = "lrz"`: output of the job script of one array task | Slurm on LRZ |

On LRZ, a task that left Slurm without an end status (time limit, node failure) is set to `failed`, and a
cancelled one to `stopped`. `stop()` fetches the status files first and never overwrites a `done` status.

`start()` runs only the replicas that are not `done` (built, failed or stopped; on LRZ only their array tasks).
For an LRZ run it first checks `job.slurm` and the connection, so a failing submission changes nothing. Then it
removes their old outputs (logs, dumps, `rdf.dat`, histograms, `final.data`, `pid`, `em_export/`,
`animation/`; on LRZ as well), the files in the run's `analysis/` folder, the pooled `<run>/em_export/` and
the EM comparison `<run>/em_comparison/` and `<run>/manuscript_figures/simulation_data/`, which were computed from
them; `analysis/figures/` stays until the next `make_report()`, the rest of `manuscript_figures/` stays as well.
To repeat a whole run, build it again with `build_run(p, overwrite=True)`.

---

## 5. Analysis data

Everything here lives in `<run>/analysis/`. It is written by `ensemble_stats()` (analysis, section 1) or
`make_report()` (analysis, section 2). Files marked "cached" are reused while they are newer than every
`traj.dump` and match the requested settings.

### Ensemble statistics

| File | Content | Written by |
|---|---|---|
| `ensemble_stats.json` | replicas, the per-replica values (half-times, percolation, final values) and the final state; the quantities of `ensemble_series.npz` by name | `ensemble_stats()` |
| `ensemble_series.npz` | the time series on a common time grid: `time_ms`, and mean, SD (ddof = 1) and per-replica traces of all thermo quantities as float32 (numpy, read with `load_stats()`; traces read only when a figure draws them) | `ensemble_stats()` |
| `ensemble_timeseries.csv` | the same time series as a table (`<quantity>_mean`, `<quantity>_sd`) | `ensemble_stats()` |
| `final_state.csv` | final value of every quantity (end of the calcium protocol): mean, SD, number of replicas; also the peaks and deagglomeration half-times | `ensemble_stats()` |
| `percolation_rep_XX.csv` | per `traj.dump` frame: `Step, time_ms, axes` (the axes along which one cluster spans the box, `""` for none); written once the replica is done (delete it to recompute) | `ensemble_stats()` |

- `percolated` in `ensemble_stats.json`: a cluster spans the box in the last frame. `t_percolation_ms`: the first
  frame with a spanning cluster. In `final_state.csv`, row `percolated` holds the fraction of percolated replicas.
- Binding half-times `t_half_bonds_ms`, `t_half_qt_ms`, `t_half_ft_ms`: time from the influx start (the
  production start without an influx) until the bonds, the fraction of Qt bound or of Ft bound first reach half
  of their peak value.
- Extra rows of `final_state.csv`: `bonds_peak`, `t_bonds_peak_ms`, `largest_peak`, `t_largest_peak_ms`,
  `t_half_unbind_bonds_ms`, `t_half_unbind_largest_ms` (half-times of the deagglomeration after the influx).

### Agglomerates and structure

| File | Content | Written by |
|---|---|---|
| `agglomerates_above_size.csv` | number of agglomerates with ≥ n particles over time, for several n (cached) | `make_report()`, `compare_report()`, `sweep_report()` |
| `agglomerates_above_size_qt.csv`, `_ft.csv` | the same with the size counted in Qt or in Ft only (cached) | `make_report()`, `compare_report()`, `sweep_report()` |
| `cluster_sizes.csv` | per `traj.dump` frame, mean and SD over replicas and the value of every replica (`<replica>:<measure>`): mean size over the bound particles (clusters of ≥ 2), weight average with the free particles, weight average over the bound particles, each for all particles, Qt and Ft (cached; read in the same pass as the agglomerate counts) | `make_report()`, `compare_report()`, `sweep_report()` |
| `anchor_wobble.csv` | anchored runs only, per `bonds.dump` frame, in the form of `cluster_sizes.csv`: rms displacement of the attachment points of the Qt end (r_Qt θ_qt) and the Ft end (r_Ft θ_ft) over all bonds and δ = √(u_qt² + u_ft²), nm (cached) | `make_report()`, `compare_report()`, `sweep_report()`, `anchor_wobble()` |
| `qt_contacts.csv` | per `traj.dump` frame, in the form of `cluster_sizes.csv`: Qt in contact per Qt (other Qt with a centre distance < 2 r_Qt + 2 nm, mean over all Qt) (cached; read in the same pass) | `make_report()`, `compare_report()`, `sweep_report()`, `qt_contacts()` |
| `agglomerates_influx_end.csv` | every agglomerate of ≥ 3 particles at the end of the influx, with size, composition and volume | `make_report()`; `compare_report()`, `sweep_report()` if missing |
| `structure_timeseries.csv` | per analysed frame, mean and SD over replicas: Rg, Rg/Rg_ideal, nearest-neighbour distances between and within clusters, Qt fraction per cluster | `make_report()` (OVITO); `compare_report()`, `sweep_report()` if missing |
| `structure_per_replica.csv` | the same per replica | `make_report()` (OVITO) |
| `clusters_final.csv` | every cluster of the last frame: size, Qt and Ft count, bonds, Rg, ideal Rg (sphere of the particle volumes at packing 0.64), centre | `make_report()` (OVITO) |

- `agglomerates_above_size*.csv`: one row per `traj.dump` frame and threshold, with columns `step, time_s,
  n_min, replicas, count_mean, count_sd` (in the box), `per_1000um3_mean, per_1000um3_sd` (count · 1000 / V_box
  in µm³), and `count_<replica>`. A free particle is a cluster of 1. New thresholds are added to the file.
  Default thresholds: 5, 20, 60, 80, 100, 150 particles (and Ft); 5, 10, 20, 50, 70 Qt; set with
  `make_report(…, n_min, n_min_qt, n_min_ft, n_qt_ft)`. The `_qt` and `_ft` files also hold the pair `n_qt_ft`.
- `agglomerates_influx_end.csv`: the last `traj.dump` frame at or before the influx end (the run end without
  an influx). Columns `replica, step, time_s, agglomerate` (1 = largest), `size, n_qt, n_ft, n_bonds, spans`
  (axes the agglomerate spans the box along), `v_solid_um3` (union of the particle spheres), `v_envelope_um3`
  (closing with the ellipsoidal probe), `probe_xy_nm, probe_z_nm, voxel_nm`. The volumes are NaN for an
  agglomerate that wraps around the periodic box.

### Rates

| File | Content | Written by |
|---|---|---|
| `bond_rates.csv` | bonds formed and broken per second, and the apparent association rate constant k_a = formed per second · V / (N_Qt N_Ft) in 1/(M s), over time; mean and SD over replicas | `make_report()`, `compare_report()`, `sweep_report()`, `bond_rates()` |
| `binding_rate.csv` | k_a measured from the start of the bond curve, and predicted by Collins–Kimball from the Qt–Ft contact pairs at the influx start; only with a calcium step (`ca_rise_s = 0`) | `make_report()`, `binding_rate()` |

- `bond_rates.csv`: columns `time_ms` (bin centre), `formed_per_s`, `broken_per_s`, `k_a_per_M_s`, each as
  `_mean` and `_sd`; one row per calcium segment (`rate_update_every`) or per `bin_s`.
- `binding_rate.csv`: columns `value, unit, 1/(M s)`; rows `k_a measured` and `SD` (frames up to 10 % more
  bound), `k_a predicted` and `SD`, `kappa`, `k_D`, `k_a continuum estimate` (analytical; too high when the
  time step is comparable to the overlap layer), `contact volume counted` and `contact volume continuum` (nm³).

### Overlap

| File | Content | Written by |
|---|---|---|
| `overlap_timeseries.csv` | interpenetration statistics per pair family and frame, pooled over replicas; with walls also `Qt-wall` and `Ft-wall` (spheres beyond a box face) | `make_report()`, `overlap_run()`; `compare_report()`, `sweep_report()` if missing |
| `overlap_final.csv` | the same, pooled over the last frames | `make_report()`, `overlap_run()`; `compare_report()`, `sweep_report()` if missing |

The depth columns describe the overlapping pairs only: `mean depth overlapping [nm]` is the mean over all
overlapping pairs of the pooled frames (weighted by their number), `p95 depth [nm]` the mean of the per-frame
95th percentiles and `max depth [nm]` the largest depth, each over the frames with an overlap; NaN where no
pair overlaps. Counts and fractions are plain means over frames.

### FIB-SEM comparison (Qt only)

Computed for the first `traj.dump` frame and the frame at the end of the influx (the same frame as
`agglomerates_influx_end.csv`) of every replica. Distances use the minimum image in a periodic box. All four
files are cached.

| File | Content | Written by |
|---|---|---|
| `qt_nn_distances.csv` | nearest-neighbour distances: `replica, frame, step, time_s, set, distance_nm` | `make_report()`, `compare_report()`, `sweep_report()`, `qt_spatial_run()` |
| `qt_pair_correlation.csv` | Qt–Qt g(r) of all Qt at the end of the influx: `r_nm, g_<replica>, g_mean` | `make_report()`, `compare_report()`, `sweep_report()`, `qt_spatial_run()` |
| `qt_clark_evans.csv` | Clark–Evans index of all Qt per replica and frame: `replica, frame, step, time_s, n_qt, density_per_um3, mean_nn_nm, expected_nn_nm, R` | `make_report()`, `compare_report()`, `sweep_report()`, `qt_spatial_run()` |
| `qt_ripley_l.csv` | Ripley's L(r) − r of all Qt per replica and frame: `replica, frame, r_nm, L_minus_r` | `make_report()`, `compare_report()`, `sweep_report()`, `qt_spatial_run()` |

- `frame`: `first` or `influx_end`. `set` in `qt_nn_distances.csv`: `all` (every Qt to the nearest other Qt,
  both frames) or `intra` (every Qt in an agglomerate with ≥ 2 Qt to the nearest Qt of the same agglomerate,
  end of the influx only).
- g(r): 5 nm bins up to min(L/2, 1000 nm), normalised to the Qt density in the full box; with walls no edge
  correction.
- Clark–Evans: R = mean nearest-neighbour distance / its value for random points of the same density,
  0.554 ρ^(−1/3). R = 1 random, R < 1 clustered.
- Ripley: L = (3K/(4π))^(1/3), K = V/(N − 1) · mean number of other Qt within r (V = full box), 5 nm steps up to
  min(L/2, 1000 nm). L − r = 0 random, > 0 clustered at scale r, < 0 more regular. With walls only Qt at least
  r from every wall are centres (border correction).

### Report

| File | Content | Written by |
|---|---|---|
| `summary_table.csv`, `.tex` | final-state table (`final_table`, the same rows in every report): bonds, fraction bound (all, Qt, Ft), clusters, mean and largest size, peak bonds, largest and cluster sizes, half-times of binding and of deagglomeration, percolation, Qt in contact per Qt at the end of the influx, Rg, Rg / Rg,ideal and Qt fraction of the last analysed frame; columns `mean`, `sd` over replicas, NaN where a value is missing | `make_report()` |
| `bonds_timeseries.csv` | bonds over time: step, time (µs, ms), mean, SD | `make_report()` |
| `report.json` | settings of the report (`every`, replicas) | `make_report()` |
| `report.pdf` | cover pages and every figure of section 6, one per page (see below) | `make_report()` |

`report.pdf` is rewritten on every `make_report()`. Its cover pages hold the run name and folder, the creation
date and git commit (from `params.json`), the replicas, the report date and `every`, the final-state table, all
simulation parameters, the derived values and the parameter checks. The figures follow as vector pages in the
order of section 6.

---

## 6. Figures

`make_report()` writes every figure to `<run>/analysis/figures/<figure>/`; `compare_report()` and
`sweep_report()` write the same figures, in the same order and with the same panels, for several runs (see
*Comparison of runs* below):

- the whole figure as `<figure>.pdf`, `.svg` (editable text) and `.png` (300 dpi), with panel titles and the
  runs in a legend below (the report version, in `report.pdf`);
- every panel alone as a publication panel, `<panel>.pdf/.svg/.png`: 45 × 40 mm (four in a row of a double
  column, 183 mm), the axes box always at the same place (margins left 9.5 mm, bottom 8 mm, top and right 2 mm,
  right 9.5 mm with a second y axis, top 8 mm with a second x axis; plot area 33.5 × 30 mm), so panels line up when put side by side; no title
  and no legend. Named after the panel title in lower case, mathtext markup left out, every run of other
  characters than letters and digits as one `_` and ≥ as `ge` (for example `mean_size_n.pdf`, `apparent_k_a.pdf`,
  `mean_r_g.pdf`); a figure of one panel (`overlap`, `binding_rate`, `sweep_<result>`,
  `agglomerates_above_size_total`) as `panel.pdf/.svg/.png`;
- the legends of the panels in their own files, cropped to their size: the runs of a comparison in
  `legend.pdf/.svg/.png`, the line styles or curves of a panel in `<panel>_legend.pdf/.svg/.png`. The thresholds
  of the agglomerate counts stay in their panels (a compact legend, or the one threshold as text top left).
  A label too long for the fixed margins is reported as a warning (`<panel>: sticks out of the 45 x 40 mm panel
  by … mm left`).

Common to all figures: Nature style: Arial (also for sub- and superscripts, matplotlib mathtext: variables
italic: k, T, N, r, f, R, δ; units, numbers and descriptive subscripts such as the B of k_B T upright), all text 6 pt, 0.5 pt axes, inward
major and minor ticks on all sides, no grid; scale factors in the axis label (×10³, ×10⁻²; numbers below 10⁻² or
from 10⁴ on; in the panels at most 4 tick intervals, steps 1, 2, 5), log axes from decade to decade; mean over replicas as a line with a ±1 SD band; the calcium influx
shaded light grey (`#D3D3D3`, alpha 0.5) in every time panel; time axes in ms, in s for runs of 10 s or longer.
Arial and the mathtext font are set globally when `qtft.figures` is imported (also for the notebook display and
`report.pdf`; Arial must be installed, `docs/install.md`). "End of the influx" means the last `traj.dump` frame at
or before it (the run end for a run without an influx).

The figures appear in this order in `report.pdf`.

### `calcium` (3 × 2)

The calcium protocol and the binding it drives, for one run or several (comparison, sweep: one colour per run,
legend below; the two quantities of a panel as solid and dashed lines, their legend in the panel). Shown in
analysis section 2.

1. **calcium and loading**: calcium (µM) and calmodulin loading f (second axis).
2. **rate constants**: k_on per Qt–Ft contact pair and k_off per bond (1/s, log scale).
3. **binding and unbinding rates**: bonds formed and broken per second (from `bond_rates.csv`).
4. **apparent k_a**: formed per second · V / (N_Qt N_Ft), in 1/(M s), log scale.
5. **bonds and broken bonds**: number of bonds, and bonds broken since the production start.
6. **fraction bound**: fraction of Qt and of Ft with at least one bond.

### `overview` (4 × 3)

The thermo and structure quantities, the same panels in the same places for one run and for several (comparison,
sweep: one colour per run, legend below). Bonds and fraction bound are in `calcium`, the mean cluster size in
`cluster_sizes`. Shown in analysis section 2.

1. **potential energy** (zJ).
2. **pressure**: virial pressure (Pa).
3. **particle counts**: free and bound Qt and Ft (several runs: one line style each, legend below the axes).
4. **agglomerates + free**: number of clusters, free particles included.
5. **largest agglomerate**: all particles, Qt only and Ft only (several runs: all particles).
6. **largest / N**.
7. **size categories**: fraction of particles in monomers, small, medium, large and very large clusters
   (stacked; bounds from the particle number). One run only: with several runs the slot stays empty.
8. **coordination**: mean bonds per bound Qt and per bound Ft (several runs: Qt solid, Ft dashed).
9. **coordination at end of influx**: histogram of bonds per Qt and per Ft (from `coord_*.hist`; several runs
   as steps, Qt solid, Ft dashed).
10. **mean Rg** (nm), from the structure analysis.
11. **Rg / Rg,ideal**, from the structure analysis.
12. **Qt fraction**: Qt fraction per agglomerate, from the structure analysis; dashed line at 0.5.

### `overlap` (1 panel)

Number of overlapping pairs per pair family (Qt–Qt, Ft–Ft, Qt–Ft; with walls also Qt–wall and Ft–wall) over
time, log scale (from `overlap_timeseries.csv`). Several runs: one colour per run (legend below), one line
style per family (legend in the panel). Not shown in the notebook; in `report.pdf`.

### `cluster_sizes` (4 × 2, 120 mm wide)

Four cluster-size measures (rows), absolute (left) and divided by the particle number (right), each panel with
all particles, Qt and Ft. /N divides by N for all particles, by N_Qt for Qt and by N_Ft for Ft. Not shown in the
notebook; in `report.pdf`.

1. **mean size**: particles / clusters, a free particle counts as a cluster of 1 (thermo `mean_size`; Qt: Qt per
   cluster with Qt).
2. **mean size (bound particles)**: bound particles (at least one bond) / the clusters they form, i.e. the clusters
   of ≥ 2 particles (the agglomerates of the other figures are ≥ 3); gaps where nothing is bound.
3. **weight-average size**: Σs² / Σs over all clusters, free particles included; the size of the cluster a
   randomly chosen particle belongs to (Qt: Σ n_Qt² / N_Qt).
4. **weight-average size (bound particles)**: the same over the bound particles only, independent of
   how many particles are free.

With several runs two figures, `cluster_sizes` and `cluster_sizes_n` (/ N), each 4 × 3 (183 mm): the four
measures as rows, columns all particles, Qt and Ft, one colour per run.

### `bond_geometry` (3 × 2, 120 mm wide)

The free and the anchored bond geometry compared, one colour per run (legend below). Row 1 for all runs, rows 2
and 3 (the wobble of the anchored bonds, from `anchor_wobble.csv` and `bonds.dump`) for the anchored runs only;
without an anchored run only row 1 (1 × 2). In `report.pdf`, and in `03_compare_runs.ipynb`, section 2 (cell free vs anchored).

1. **Qt in contact per Qt**: other Qt within 2 r_Qt + 2 nm, mean over all Qt (from `qt_contacts.csv`).
2. **bond energy per bond** (k_BT; relaxed bonds at Δt = 500 ns: ≈ 0.8 free, ≈ 2.8 anchored).
3. **Qt end at end of influx** and 4. **Ft end at end of influx**: distribution of the displacement of the
   attachment point (r θ, nm) of every bond, all replicas pooled (probability density; one run filled, several as
   outlines), with the expected distribution of the target, p(u) = u / s² exp(−u² / 2s²), ⟨u²⟩ = target²
   (dotted). Top axis: the tilt angle of the bond against the anchor of that end, θ = u / r in degrees (r_Qt or
   r_Ft; left out if the compared runs have different radii for that end).
5. **attachment points**: rms displacement of the Qt end (solid) and the Ft end (dashed) over time, targets
   δ √share and δ √(1 − share) dotted.
6. **both ends (δ)**: δ = √(u_qt² + u_ft²) over time, target `anchor_wobble_nm` dotted.

### `agglomerates_above_size` (4 × 2, 120 mm wide)

Number of agglomerates above a size threshold over time, one line per threshold. Left column: in the box
(`number`); right column: per 1000 µm³ (`density`). From `agglomerates_above_size*.csv`. Shown in analysis
section 2.

1. **all particles, number** and 2. **all particles, density**: agglomerates with ≥ n particles.
3. **Qt, number** and 4. **Qt, density**: agglomerates with ≥ n Qt.
5. **Ft, number** and 6. **Ft, density**: agglomerates with ≥ n Ft.
7. **≥ 15 Qt and ≥ 20 Ft, number** and 8. **density**: one Qt threshold (green) and one Ft threshold (red)
   together; the pair is set with `n_qt_ft`.

With several runs (comparison, sweep) the same panels: one colour per run (legend below the figure), one line
style per threshold (at most 6 per species, style legend in each panel), and in row 4 Qt solid and Ft dashed.

### `agglomerate_distributions` (1 × 3)

Distributions at the end of the influx, agglomerates of ≥ 3 particles, log bins, counts per replica (from
`agglomerates_influx_end.csv`). Shown in analysis section 2.

1. **agglomerate size at end of influx**: particles per agglomerate.
2. **solid volume at end of influx**: union of the particle spheres (µm³).
3. **envelope volume at end of influx**: closing with the ellipsoidal probe (µm³), comparable to confocal
   volumes.

With several runs the same panels as outlines on common bins, one colour per run (legend below the figure),
counted per 1000 µm³ of box volume instead of per replica, so runs with different boxes compare.

### `fibsem_comparison` (2 × 2, Qt only)

Metrics that FIB-SEM can measure, since it resolves the Qt but not the ferritin (from the `qt_*.csv` files).
Shown in analysis section 3.

1. **Qt nearest neighbour in agglomerates**: distance from every Qt in an agglomerate with ≥ 2 Qt to the nearest
   Qt of the same agglomerate, at the end of the influx; histogram (1 nm bins), kernel density estimate and its
   peak "r = … nm".
2. **Qt pair correlation**: g(r) of all Qt at the end of the influx up to 500 nm, log scale, with
   its peak beyond the Qt contact distance 2 r_Qt (the highest value of g there).
3. **Qt clustering (Clark–Evans)**: cumulative fraction of Qt against the nearest-neighbour distance (the
   fraction of Qt with another Qt within that distance), in the first frame and at the end of the influx, with the
   curve for random points and the Clark–Evans R and the mean distance in the legend.
4. **Qt clustering scale (Ripley's L)**: L(r) − r of all Qt in the first frame and at the end of the influx, up
   to 500 nm, with the maximum and its position in the legend.

With several runs (`fig_fibsem_comparison(runs)`) the same panels with one line per run (one colour each, legend
below the figure), at the end of the influx only: panel 1 shows the density estimate without histogram, the
peaks of panels 1 and 2 are dotted lines in the run colour, panel 3 lists R and the mean distance of every run in its colour
(random-point curves dashed), panel 4 has no maximum in the legend.

### `binding_rate` (1 panel)

One run only, with an influx and a calcium step (`ca_rise_s = 0`). Bonds formed since the influx start, with the
fitted k_a and the Collins–Kimball prediction from the counted contact pairs (from `binding_rate.csv`). Shown in
analysis section 2.

### Figures drawn on request

Not saved by `make_report()`; draw them in the notebook (see the note in analysis section 2):

- `fig_agglomerates_above_size_total(runs, …)`: the total panel of `agglomerates_above_size` alone (in the box or,
  with `density=True`, per 1000 µm³), also for several runs.
- `fig_bond_rates(run, rates=…)`: the two rate panels alone (also for a list of runs), for example with coarser bins
  (`rates=bond_rates(run_dir, bin_s=…)`).
- `quicklook(run_dir)` (simulation, section 5): a quick overview of a running or finished run, not saved; among the
  panels the bond energy per bond in k_BT (relaxed bonds at Δt = 500 ns: ≈ 0.8 free, ≈ 2.8 anchored).

### Comparison of runs: `compare_report(runs, out_dir)`

`03_compare_runs.ipynb`, section 2. Writes to the chosen `out_dir`:

| File | Content |
|---|---|
| `figures/<figure>/` | the figures of one run (section 6) in the same order and with the same panels, one colour per run (legend below), every panel also alone: `calcium`, `overview` (the size-categories slot empty), `overlap`, `cluster_sizes` and `cluster_sizes_n` (4 × 3 each, see `cluster_sizes`), `bond_geometry` (wobble panels for the anchored runs only), `agglomerates_above_size`, `agglomerate_distributions` (per 1000 µm³), `fibsem_comparison`; no `binding_rate` |
| `comparison_table.csv`, `.tex` | the final-state table of `summary_table` (same rows) for every run, side by side: CSV with the columns `<run> mean` and `<run> sd`, LaTeX as mean ± SD; a label used by several runs gets (1), (2), … |
| `report.pdf` | cover pages (every run with number, label, folder, creation date and git commit; the comparison table; all simulation parameters, one column per run), then the figures above in the order of section 6 |

The legends name each run by the parameters that differ, in short form (`Qt 1280, Ft 5120, L 4000`; the short
names are in `SHORT_NAMES` in `qtft/ensemble.py`), or by the given `labels`; a label used by several runs gets (1),
(2), … as in the table. `comparison_table.*` uses the full form (`qt_per_um3=20.0, …`).
The influx is shaded only if all runs have the same phase times. Every run first gets the analyses it is
missing, saved in its own `analysis/`: the structure analysis (`structure_run`) and the overlap analysis
(`overlap_run`), each every `every`-th frame (default 10) and only without `structure_timeseries.csv` or
`overlap_timeseries.csv` (`structure_analysis=False` or `overlap_analysis=False` skips it, the panels then stay
empty), the agglomerates at the end of the influx (`agglomerates_influx_end.csv`), the bond rates
(`bond_rates.csv`) and the Qt spatial statistics (`qt_*.csv`, cached). `traces` and the size thresholds
(`n_min`, `n_min_qt`, `n_min_ft`, `n_qt_ft`) work as in `make_report()`; `sweep_report()` takes the same options.

---

## 7. Other outputs

### Manuscript figure data `manuscript_figures/simulation_data/`

Only after `manuscript_export(run_dir)`: what the manuscript figures (drawn by qtft-EMcomparison) need from the
trajectory, besides `em_export/`. All replicas must be `done` and pass the checks of the EM export (below), otherwise
`ExportError` is raised and nothing is written.

| File | Content |
|---|---|
| `snapshots.csv` | all particles of the first replica at the snapshot times: `time_s, step, particle_id, species` (Qt, Ft)`, x_nm, y_nm, z_nm` (in the box, wrapped if periodic, rounded to 1e-3 nm)`, n_bonds` (0 = free). Default times: end of the baseline, 5 s into the influx (at most halfway to the export time), end of the influx or `time_s`; `times_s=[...]` sets others. Each is the last saved frame at or before that time |
| `coordination.csv` | particles per number of bonds at the end of the influx (or at `time_s`, the same frame as the EM export): `replica, species, n_bonds, n_particles` |
| `calcium.csv` | `time_s, calcium_uM, loading` over the production |
| `metadata.json` | source run, snapshot steps and times, `requested_time_s` (`time_s`; null = end of the influx), frame of the coordination, box, `model` (radii, r0, rates, wobble, densities, influx times), meaning of the columns, checks per replica, all parameters, `qtft_commits` (qtft version when the run was built and when it was exported) |

The figures themselves are made by section 4 of `notebooks/em_comparison.ipynb`
(`qtft_em.manuscript.manuscript_figures`) in `manuscript_figures/Figure_LAMMPS-Simulation_HEK-FIB-SEM/`,
`Figure_LAMMPS-Simulation_Neuron-FIB-SEM/` and `Figure_LAMMPS-Simulation_Neuron-SEM/` (files: `docs/repo_structure.md` of
qtft-EMcomparison).

### EM export `em_export/`

Only after `em_export_run(run_dir)` (analysis, section 4): the frame at the end of the influx (the last `traj.dump`
frame at or before it, the run end without an influx; the same frame as for `fibsem_comparison`), or with
`time_s=...` the last frame at or before that time since the production start (`TIME_S` in `em_comparison.ipynb`;
the folder holds one export, of the time last chosen), for the comparison
with electron microscopy in the package qtft-EMcomparison (3D FIB-SEM and virtual 2D SEM sections). Every replica
is exported to `rep_XX/em_export/`, and all replicas pooled to `<run>/em_export/`. `em_export(rep_dir)` exports a
single replica, also an unfinished one, for checking.

Frame, checks and clusters come from `qtft/export.py`. Only encapsulins are exported (ferritin is below EM
resolution) but ferritin still connects the clusters: clusters are the connected components of the bond graph,
numbered by size within a replica (1 = largest). Positions are read with `qtft.read` and unwrapped with
`structure.unwrap_clusters` (minimum image along a spanning tree of the bonds; the image flags of `traj.dump` are
not used). A cluster that spans the box (periodic: wraps around it; walls: touches both opposite walls) is
`percolating`; its unwrapped shape is not defined.

Every Qt has two positions, both rounded to 1e-6 nm:
- **in the box** (`x_nm, y_nm, z_nm`): periodic box: wrapped into [0, L) along every axis (rounded before the
  final wrap, so no value reads back as L); walls: as dumped (walls at 0 and L). Nothing is shifted, so the
  clusters keep their arrangement relative to each other (virtual sections, distance-based grouping); a cluster
  crossing a periodic face appears split at opposite faces.
- **unwrapped** (`x_unwrapped_nm, y_unwrapped_nm, z_unwrapped_nm`): the cluster in one piece along its bonds, in
  the box frame, not shifted; it differs from the box position by whole box lengths. With walls equal to the box
  position.

Before anything is written, every replica must be `done` and pass all checks, otherwise `ExportError` is raised
and no file is written:
- `traj.dump` has the columns of `template.lmp`, the particle counts are `n_qt` / `n_ft` with unique IDs;
- fragment check: the bond-graph clusters equal the LAMMPS fragments (`cluster` column), 1 : 1;
- bond check: minimum-image bond length ≤ 1.5 × (r_i + r_j) for all but 5 % of the bonds;
- unwrap check: in non-percolating clusters every unwrapped bond vector equals its minimum image;
- the box in `traj.dump` equals `Params.box` with its origin at 0, and every box position lies in the box;
- all replicas at the same step.

| File | Content | Written by |
|---|---|---|
| `qt_positions.csv` | one row per encapsulin: `label, particle_id, x_nm, y_nm, z_nm, x_unwrapped_nm, y_unwrapped_nm, z_unwrapped_nm, radius_nm, cluster` (by size, 1 = largest)`, cluster_size_qt, cluster_size_particles` (incl. Ft)`, is_clustered, spans` (axes, empty = none)`, percolating, touches_wall, wall_gap_nm` (empty in a periodic box); pooled additionally `replica, label_in_replica, cluster_in_replica`, with `label` and `cluster` run-wide | `em_export_run()`, `em_export()` |
| `metadata.json` | source run and `source_trajectories` (relative to `runs/`), frame (`frame` in words, `requested_time_s` (null = end of the influx), `step`, `time_s` since the production start, `influx_end_step`, `frame_gap_*` to the end of the influx or the requested time), `boundary`, `periodic`, `wall_touch_nm`, `wall_stiffness`, `wall_leaks`, box size, origin and volume, `coordinates` (how the positions are given), `unwrap_method`, `position_resolution_nm`, Qt radius and diameter, Qt per replica and per µm³, counts (encapsulins, clustered, free, clusters, percolating, touching a wall, largest cluster with and without Ft, size histogram), `columns` (meaning of every CSV column, worded for a periodic box or walls), `checks` (per replica: wrap — centres wrapped back into the box and how far they were outside —, bond, unwrap and fragment checks), `per_replica` counts and wall leaks, all parameters | `em_export_run()`, `em_export()` |
| `check_projections.png` | x–y, x–z and y–z projections of the encapsulins in the box (free grey, clusters coloured, percolating black), box or walls dashed; per replica only | `em_export_run()`, `em_export()` |

With walls, `touches_wall` means a particle surface (Qt or Ft) of the cluster within 5 nm of a face (`wall_gap_nm`:
the smallest gap). `wall_stiffness` holds k of Qt and Ft for harmonic walls; `wall_leaks` the spheres sticking out
of the box and the largest depth (null in a periodic box).

`spans` is empty for a cluster that does not span the box, and `wall_gap_nm` in a periodic box. pandas reads
these empty fields as NaN; read the CSV with `pd.read_csv(path, keep_default_na=False)` to keep `spans` as
strings (`wall_gap_nm` then too: convert it with `pd.to_numeric`), or use `fillna("")` on `spans`.

### EM comparison `em_comparison/`

Only after `notebooks/em_comparison.ipynb` of the run (`qtft_em.compare`): the comparison of the run with every
electron microscopy dataset, written by the separate package qtft-EMcomparison (its `docs/repo_structure.md` lists
every file). Several runs compared in the same plots (`03_compare_runs.ipynb`) go to
`runs/comparisons/<name>/em_comparison/`.

| Path | Content |
|---|---|
| `hek_fibsem/`, `neuron_fibsem/`, `neuron_sem/` | the comparison with one EM dataset: figures, `report_<dataset>.pdf` (e.g. `report_neuron_sem.pdf`), `methods_<dataset>.pdf` (how the run is treated like the experiment), tables of the run processed like the experiment, `comparison.json` (reference version, export md5, settings) |
| `summary.csv`, `summary.pdf`, `summary_pages/` | key numbers and figures across the EM datasets (`summary_pages/`: the pages as PNG, shown in notebook 05) |
| `comparison.json` | which EM datasets were used, those left out with the reason (SEM sections need a periodic box > 4.1 µm), references used |

### Animation `rep_XX/animation/`

Only after `animate(run)` (`notebooks/animation.ipynb` of the run).

| File | Content | Written by |
|---|---|---|
| `animation.mp4` | video, 1920 × 1080 × `scale` (default 2: 3840 × 2160), H.264, one frame per `traj.dump` frame (every `every`-th) at `fps` | `animate()` (needs ffmpeg) |
| `still_<t>s.png` | optional: the frame nearest to production time t (s), for every t in `stills`; `video=False` writes only these | `animate()` |

The video shows a header (title, calcium phase, time, calcium), the whole box in 3D and from the front with the
magnified region outlined, a fixed central magnification, calcium and calmodulin loading f over time, the mean
cluster size (all, Qt, Ft), statistics of the frame (bonds, most Qt in one cluster, % of Qt in clusters with
≥ 2 Qt) and the protocol timeline. It is written as `animation.partial.mp4` and renamed when complete.


<details>
<summary>Design of the video</summary>

Black background, Arial regular (taken from Windows and copied to matplotlib's cache folder: read from `/mnt/c`,
text draws ~10× slower).

- **Resolution:** the layout is defined at 1920 × 1080; `scale` (default 2) multiplies it (2 = 3840 × 2160, 4K):
  text and lines scale, and the spheres are rendered at the full resolution, which they need: at 1080p an Ft
  sphere is only ~3 px wide in the whole-box views (4K: ~7 px; magnification ~20 px). H.264 with CRF 14 and
  `yuv420p` (plays everywhere; 4:2:0 halves the colour resolution, which 4K makes up for). The frame size must be
  even (scale 1, 1.5, 2, 3, ...).
- **Frames:** one video frame per `traj.dump` frame, no interpolation (it would invent Brownian motion and bond
  states). The speed follows from `traj_every` and `fps`: 0.1 s per frame at 30 fps runs 3× faster than real
  time (3 µm run: 1300 frames, 43 s of video); `animate` prints the factor. Rendering takes ≈0.25 s per frame at scale 1
  and ≈0.3 s at scale 2 (3375 particles, without the encoding).
- **Particles:** shaded spheres at physical size (Lambert shading, highlight at the top left), coloured by type
  and bonded (`nbonds > 0`): Qt green / blue, Ft orange / red; painted back to front, the farthest 35 % darker.
  A small numpy renderer pastes one pre-shaded sprite per colour and pixel radius (matplotlib cannot shade
  spheres; OVITO's renderers are slow or need a display).
- **Views:** 3D perspective from a fixed camera (elevation 20°, azimuth 30°, 2.5 box diagonals away), 12 box
  edges (the three at the farthest corner behind the particles); front view orthographic along y (x right, z up)
  over the full depth; magnification of a **central box of a third of every edge**, chosen instead of the full
  depth behind the outlined region, which would stack many particles: particles whose centre lies inside it in
  depth and whose sphere reaches into it in x and z. Periodic runs show wrapped positions (an agglomerate across
  a face appears on both sides).
- **Graph:** the average cluster size of the analysis figures (thermo `mean_size`, row 1 of `cluster_sizes`): all particles / clusters, Qt per
  cluster with Qt, Ft per cluster with Ft, free particles counted as clusters of 1; from the thermo table
  (`output_every`), so finer than the frames. Right of the magnification: calcium and calmodulin loading f over
  time (`Params.calcium`, `Params.loading`: the formulas of `template.lmp`), which shows why the agglomerates
  dissolve only slowly after the influx (calcium decays with `ca_tau_s`). Both graphs shade the influx period
  and mark the current time.
- **Statistics** of the shown frame: bonds = Σ nbonds / 2; Qt in the cluster with the most Qt; % of the Qt in
  clusters with ≥ 2 Qt.
- **Header and timeline:** phases and their times from `params.json` (calcium off / on / off at the baseline,
  influx and pump-out); the calcium readout is `Params.calcium(t)`, the formula of `template.lmp`, so it shows
  the rise over `ca_rise_s` and the decay with `ca_tau_s`.

</details>

### Parameter sweep `runs/sweeps/<sweep name>/`

Only after `build_sweep()` (simulation, section 4). One run folder per combination of the listed values, named
after the swept values only (for example `temperature300_k_on2e-06/`), with the structure of a run folder; the
launcher files belong to the whole sweep.

| File | Content | Written by |
|---|---|---|
| `sweep.json` | **The record of the sweep**: name, mode (`grid`), the values per parameter, base parameters, label and values of every run, git commit, creation time | `build_sweep()` |
| `launcher.log`, `launcher.pid` | as for a run, for all replicas of the sweep (one queue; replicas named `<label>/rep_XX`) | `start(sweep)` |
| `sweep_results.csv` | one row per run: swept parameters, finished replicas, mean and SD of final fraction bound, bonds, largest cluster fraction, mean cluster size, half-times (bonds, Qt, Ft; ms), percolation time, peak bonds and largest cluster, deagglomeration half-times (bonds, largest cluster; ms), peak cluster sizes of all particles from `cluster_sizes` (mean size over the bound particles, weight average with the free particles, weight average over the bound particles, weight average with the free particles / N; peak per replica, then mean and SD), and percolated replicas | `sweep_results()` (`notebooks/sweep_analysis.ipynb` of the sweep) |
| `analysis/` | the comparison of all runs with a finished replica (files as for `compare_report`, above), plus `figures/sweep_<result>/` (one result against the first swept parameter) and `report.pdf`: cover pages with the sweep results, the runs, the comparison table and the parameters, then the sweep plots and the comparison figures | `sweep_report(sweep)` (`notebooks/sweep_analysis.ipynb` of the sweep) |

`sweep_report(sweep, ys=…)` plots the results in `ys` (default: peak bonds, peak largest cluster, half-times of
binding and of deagglomeration, peak weight-average size (bound particles), peak weight-average size / N; "final"
values are those after the pump-out). Like `compare_report`, it first runs the analyses every run is missing
(with the same options: `structure_analysis`, `overlap_analysis`, `every`, `traces`, size thresholds).
`fig_sweep(results, y, out_dir=…)` draws one such plot alone and saves it to `<out_dir>/sweep_<y>/`.

### Benchmark `runs/benchmark/`

Only after `benchmark()` (simulation, section 6). One folder per measurement, named after the number of hardware
threads filled (`16cores/`, `8cores/`), each with one short run folder per tested setting, `<variant>_np<procs>`
(for example `default_np4`, or `free_np4` and `anchored_np4` with `variants`), and `results.csv` (speed, timing
breakdown, projected run times). Benchmark runs are not listed in `index.csv`.

### Force-constant sweep `runs/tuning/`

Only after `alpha_sweep()` (simulation, section 7). One folder per sweep (default `sweep/`) with `sweep.json`,
`launcher.log` and `launcher.pid` as for a parameter sweep, and one run folder per setting, `alpha<α>_dt<Δt>ns/`
(including `analysis/` after the evaluation). `sweep_table()` writes `sweep_summary.csv`: one row per run and
pair family with α, force constant, predicted and measured overlap depth (mean, 95th percentile, max; nm),
fraction of pairs overlapping, final fraction bound and half-time of bonds. Tuning runs are not listed in
`index.csv`.
