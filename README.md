# qtft-lammps

Coarse-grained Brownian dynamics simulation of the agglomeration of **Qt encapsulin**
(a large protein cage) and **ferritin** (Ft) in LAMMPS, triggered by calcium.
Qt and Ft diffuse in implicit solvent, repel each other softly, and form Qt–Ft bonds stochastically
when they touch, at a rate that follows the calcium; by default each bond end stays anchored where it formed.
Clusters grow into Qt–Ft–Qt networks.
The full model with its equations and the parameters of the current runs:
[docs/physical_model_and_parameters.md](docs/physical_model_and_parameters.md).

## Model in short

| Component | LAMMPS implementation |
|---|---|
| Units | `units nano` (nm, ns, energy in zJ, force in pN) |
| Particles | spheres with effective radii (`radius_qt`, `radius_ft`), set as number densities per µm³ of the box (`qt_per_um3`, `ft_per_um3`); the particle numbers follow as round(density × box volume), at least one Qt and one Ft, so a larger box keeps the density and holds more particles |
| Box | cubic (`box_length`: one edge in nm) or rectangular (`box_length=[Lx, Ly, Lz]`); periodic (`boundary="periodic"`, default) or with walls on all faces: reflecting (`"reflect"`, `fix wall/reflect`) or soft (`"harmonic"`, `fix wall/harmonic`) |
| Dynamics | overdamped Brownian dynamics, `fix brownian`, γ = k_BT/D per species; with anchored bonds `fix brownian/asphere`, which also rotates every particle (γ_rot = k_BT/D_rot, D_rot = 3D/(4r²)) |
| Repulsion | `pair_style harmonic/cut`, E = k (r_c − r)², r_c = r_i + r_j |
| Bonds | `bond_geometry="anchored"` (default): oriented particles and `bond_style harmonic/anchor` (own plugin), E = K (r − r₀)² + K_qt (1 − cos θ_qt) + K_ft (1 − cos θ_ft), r₀ = r_Qt + r_Ft, each bond end anchored where the bond formed, so a bound Ft only wobbles; K_qt, K_ft follow from the wobble δ of the attachment points (`anchor_wobble_nm`) and the share of the Qt end in it (`anchor_wobble_share_qt`); run names get the wobble after k_off (e.g. `_anch5nm`). `"free"`: point particles and `bond_style harmonic`, E = K (r − r₀)², a bound Ft slides over the Qt surface; no `_anch` part in the run name |
| Binding | `fix bond/create`, Qt–Ft only, at contact (R_bind = r_Qt + r_Ft), probability 1 − exp(−k_on f Δt · `bind_every`) per attempt (every `bind_every` steps): a Collins–Kimball contact reaction; report the association rate k_a in M⁻¹ s⁻¹ |
| Unbinding | `fix bond/break/random` (own plugin in `lammps_plugins/`): every bond breaks independently with probability 1 − exp(−k_off Δt · `break_every`) per attempt (every `break_every` steps), k_off following the calcium at every attempt (`bond_break="random"`, default); `bond_break="longest"`: the built-in `fix bond/break` (only the longest bond of both atoms can break) |
| Calcium control | every production follows a calcium protocol (baseline → influx with an exponential rise to the plateau → exponential pump-out, each phase optional); calmodulin loading f = Caⁿ/(K_Caⁿ + Caⁿ) sets k_on f and k_off = f k_off,Ca + (1 − f) k_off,free; computed inside LAMMPS (k_on per segment, k_off at every unbinding attempt) |
| Start | overlap-free random insertion, short equilibration without binding |

Values and derivations: [docs/physical_model_and_parameters.md](docs/physical_model_and_parameters.md); defaults
and checks: `Params` in `qtft/params.py`.

## Usage

1. Install everything as described in [docs/install.md](docs/install.md), including the LAMMPS plugin
   (`lammps_plugins/qtft_styles/build.sh`; again after every LAMMPS update) and the `qtft` package itself
   (`pip install -e .`).
2. `conda activate lammps`, open the repo in VS Code.
3. Open `01_simulate_hek.ipynb` (HEK293T cells; `02_simulate_neurons.ipynb` for neurons): set the parameters
   (Qt and Ft as densities per µm³; `bond_geometry` "anchored" (default) or "free", see "Model in short"), check the
   derived values (they start with the resulting particle numbers), build and run. `build_run` also writes the
   notebooks of the run to `<run>/notebooks/` (steps 4 and 5), so no run name is typed anywhere. For a parameter
   study, list
   values per parameter in section 4 (`build_sweep`): one run per combination. Runs go to this PC
   (`executor="local"`) or to the LRZ Linux cluster (`executor="lrz"`; download the results with `fetch`).
4. Analyse a finished run in its `notebooks/analysis.ipynb`: `make_report` writes all tables and figures to
   `<run>/analysis/`, including `report.pdf` with every figure for a review at a glance; the notebook also shows
   the Qt spatial statistics for 3D FIB-SEM and exports the end of the influx for the comparison with electron
   microscopy (EM export). Render a video in `notebooks/animation.ipynb` (needs ffmpeg). A parameter sweep has
   `<sweep>/notebooks/sweep_analysis.ipynb`: `sweep_report` gives the results against the swept parameter and the
   comparison of its runs. Several runs are compared in `03_compare_runs.ipynb` (`compare_report`, written to
   `runs/comparisons/<name>/`).
5. Compare a finished run with the electron microscopy data in its `notebooks/em_comparison.ipynb` (needs the separate
   package qtft-EMcomparison, [docs/install.md](docs/install.md)): it exports the run (EM export) and compares it with
   every EM dataset (3D FIB-SEM of a HEK293T cell and of a neuron, 2D SEM sections of neurons), processed like the
   experiment, to `<run>/em_comparison/`; several runs in the same plots in `03_compare_runs.ipynb`, to
   `runs/comparisons/<name>/em_comparison/`. The last section of `em_comparison.ipynb` makes the manuscript figures
   (`<run>/manuscript_figures/`). Both use the frame at the end of the influx, or another time with `TIME_S` in the
   settings (e.g. 30 s into a longer influx).

The notebooks of a run are made from the templates in `qtft/notebook_templates/`, the one place to change their
design. A run keeps its notebooks (also when rebuilt with `overwrite=True`); `make_notebooks(run, overwrite=True)`
gives it the current templates (an edited notebook is kept as `<name>.old.ipynb`), and `03_compare_runs.ipynb`,
section 4, makes them for runs built before.

Simulation output is written to `runs/` inside the repository (gitignored, never committed):
`runs/single/` for runs with one replica, `runs/ensemble/` for runs with several,
`runs/sweeps/` for parameter sweeps, `runs/comparisons/` for comparisons of runs, `runs/benchmark/` for
performance measurements, `runs/tuning/` for force-constant sweeps, and `runs/index.csv` listing all single,
ensemble and sweep runs. `data_dir` sets another output folder, `group` another subfolder than single / ensemble.

## Repository layout

| Path | Purpose |
|---|---|
| `01_simulate_hek.ipynb` | HEK293T cells (optoCRAC cycle): set all parameters, build the LAMMPS input, run (locally or on LRZ), monitor; parameter sweeps, quick look, performance measurement, force-constant sweep |
| `01_simulate_hek_new_parameters.ipynb` | `01_simulate_hek.ipynb` with a newer parameter set (diffusion, force constants, binding rates, 1:10 Qt:Ft) |
| `02_simulate_neurons.ipynb` | the same for neurons: one spontaneous calcium event instead of the HEK293T optoCRAC cycle |
| `03_compare_runs.ipynb` | the work across runs: index of all runs, comparison of runs (`compare_report`, free vs anchored), EM comparison of several runs, notebooks for runs built before |
| `qtft/notebook_templates/` | the notebooks of every run, written to `<run>/notebooks/` by `build_run`: `analysis.ipynb` (ensemble statistics, full report, Qt spatial statistics, EM export), `animation.ipynb` (video, `rep_XX/animation/`), `em_comparison.ipynb` (all EM datasets, summary); `sweep_analysis.ipynb` for a sweep |
| `qtft/notebooks.py` | `make_notebooks`, `make_sweep_notebook`: fill the templates with the run folder, keep existing notebooks |
| `pyproject.toml` | the `qtft` package, installed editable (`pip install -e .`) so that the notebooks of the runs import it |
| `docs/install.md` | installation: WSL, Ubuntu, conda, LAMMPS, VS Code on this PC; SSH and LAMMPS on LRZ |
| `docs/repo_structure.md` | folder structure, every input and output file of a run, and every figure with its panels |
| `docs/physical_model_and_parameters.md` | the physical model (dynamics, interactions, anchored bonds, binding, unbinding, calcium control) with its equations, and the parameters of the current runs |
| `docs/references.md` | references for a materials and methods section |
| `environment.yml` | the conda environment `lammps` (compilers, MPI, Python packages, OVITO, ffmpeg, pytest, nbstripout) |
| `template.lmp` | the LAMMPS input template (model structure, `{{placeholders}}`, no numbers) |
| `lammps_plugins/qtft_styles/` | LAMMPS plugin `qtftstyles.so` with the project's own styles: `fix bond/break/random`, `bond_style harmonic/anchor` (C++ source, `build.sh`; the built `.so` is not committed) |
| `qtft/params.py` | all parameters with defaults, derived values (particle numbers from the densities, γ = k_BT/D, α, p, …) and checks |
| `qtft/build.py` | fills the template → `rep_XX/in.lammps`, writes `params.json`, derives seeds |
| `qtft/run.py`, `qtft/launcher.py` | start runs or whole sweeps in the background (one queue, at most `max_parallel` replicas at once), live progress (`watch`, `launcher.log`), stop |
| `qtft/remote.py`, `job_template.slurm` | runs on the LRZ Linux cluster (`Params(executor="lrz")`): LRZ settings (host, folders, Slurm partition, modules; email from the gitignored `lrz_local.json`), the Slurm job script (one array task per replica), and submit / sync / cancel / `fetch` over SSH, used by `start`, `watch`, `stop` (setup: `docs/install.md`, part B) |
| `qtft/read.py` | readers for `log.lammps` (YAML thermo), dumps (with the bond angles of anchored runs in `bonds.dump`, `read_bond_angles`), `rdf.dat`, histograms |
| `qtft/quicklook.py` | quick overview plot of a run: thermo time series, bond energy per bond, potential energy, virial pressure, mean overlap per pair family |
| `qtft/ensemble.py` | mean ± SD over replicas on a common time grid, half-times, percolation, final-state table (`final_table`, the same rows for one run, a comparison and a sweep), association rate k_a (`binding_rate`, measured and Collins–Kimball; needs a calcium step), bond formation and breaking rates and apparent k_a over time (`bond_rates`, any protocol), number of agglomerates ≥ n over time for several n, in the box or per 1000 µm³, with the size counted in all particles, Qt or Ft (`agglomerates_above_size`, from `traj.dump`), cluster sizes over time (mean size over the bound particles, weight averages with and without the free particles; `cluster_sizes`, from `traj.dump`), Qt in contact per Qt over time (`qt_contacts`, from `traj.dump`; compares the free and the anchored bond geometry), wobble of the anchored bonds (rms displacement of the attachment points of both ends and δ over time against the target; `anchor_wobble`, from the bond angles in `bonds.dump`), `index.csv` of all runs, comparison of runs |
| `qtft/structure.py` | cluster geometry with OVITO (clusters from bonds, unwrapped across the periodic box; not needed with walls): Rg, compactness, centres, nearest-neighbour distances, composition; unwrapping and percolation (a cluster spanning the box; `unwrap_clusters`, numpy/scipy, also used by the EM export); solid and envelope volume of every agglomerate at the end of the influx (for confocal volumes; numpy/scipy) |
| `qtft/overlap.py` | interpenetration diagnostics per pair family (with walls also particle–wall) |
| `qtft/figures.py` | Nature-style figures (calcium, bond rates, binding rate, overview, agglomerate size and volume distributions, agglomerates above size thresholds (count or per 1000 µm³, size counted in all particles, Qt or Ft, 4 × 2 figure, last row one Qt and one Ft threshold together), cluster sizes (mean and weight average, with and without the free particles, absolute and / N), bond geometry (Qt contacts, bond energy per bond, wobble of the anchored bonds with the tilt angle in degrees as a second axis), overlap, FIB-SEM comparison; calcium, overview, cluster sizes, agglomerates above size, agglomerate distributions and FIB-SEM comparison for one or several runs with the same panels, the same figures in the same order in all three reports; every figure in its own folder, every panel also as a 45 × 40 mm publication panel with fixed margins and its legend in its own file; Arial with mathtext sub- and superscripts, 6 pt, minor ticks, no grid, the calcium influx shaded), final-state table (CSV + LaTeX), `report.pdf` with cover pages (run, parameters, final state) and all figures, `make_report`, `compare_report`, `sweep_report` (sweep results against the swept parameter and the comparison of the runs) |
| `qtft/export.py` | core of the EM export (no matplotlib): the frame at the end of the influx, the checks of every replica before anything is written (finished, counts, fragments, bond lengths, unwrap, same frame), clusters from bonds numbered by size, counts, pooling of the replicas |
| `qtft/em_export.py` | EM export of the frame at the end of the influx (or at `time_s`) for qtft-EMcomparison, per replica and all replicas pooled: Qt positions in the box (wrapped into the periodic box or in the wall frame, not shifted) and with their clusters unwrapped along the bonds, true 3D cluster IDs (bond graph incl. Ft), percolating clusters and wall contact flagged; built on `export.py` |
| `qtft/manuscript_export.py` | simulation data for the manuscript figures (`manuscript_export(run)` → `<run>/manuscript_figures/simulation_data/`): all particles of three snapshots, particles per number of bonds at the end of the influx (or at `time_s`, as the EM export), calcium and loading, the model values; the figures are drawn by qtft-EMcomparison |
| `qtft/spatial.py` | Qt spatial statistics for the comparison with 3D FIB-SEM (Qt only; numpy/scipy): nearest Qt in the same agglomerate, Qt–Qt g(r), Clark–Evans index and Ripley's L(r) − r of the first frame and the end of the influx (`qt_spatial_run`) |
| `qtft/animation.py` | video of one replica (H.264 via ffmpeg, 1920 × 1080 × `scale`, default 2 = 4K): whole box in 3D and from the front, fixed central magnification, calcium and calmodulin loading and average cluster size over time, statistics, calcium protocol; shaded spheres by a small numpy renderer, layout with matplotlib |
| `qtft/sweep.py` | parameter sweeps: one run per combination of listed values (grid), same seeds for all variants, results table per variant |
| `qtft/tuning.py` | force-constant sweep: constants for a target α, predicted vs measured overlap per pair family, binding kinetics |
| `qtft/benchmark.py` | performance measurement (MPI processes per replica, replicas in parallel) and sizing of `extra_special` |
| `tests/` | checks (`pytest`; kept locally, not in the repository); the tests marked `slow` run short LAMMPS simulations, `pytest -m "not slow"` skips them |

## Output

Simulation output goes to `runs/<single|ensemble>/<run name>/` (inside the repository,
gitignored). Every output file,
its content and what creates it is listed in [docs/repo_structure.md](docs/repo_structure.md).

In OVITO, `radius`, `cluster` and `nbonds` are read as particle properties; colour by
`cluster` with the *Color coding* modifier.
