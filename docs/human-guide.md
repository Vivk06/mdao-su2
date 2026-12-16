# Using and extending mdao-su2

A practical guide to mdao-su2 v0.2.0: install it, inspect a case, run it, read what the run wrote, and find the code
behind each behavior. The [reference manual](manuals/reference_manual.md) lists every configuration key, command flag
and run file. The [code manual](manuals/code_manual.md) gives module contracts. The
[validation study](validation-study.md) holds the ADODG benchmark results and their limits.

## Contents

1. [Start here](#1-start-here)
2. [Install and activate](#2-install-and-activate)
3. [Check the checkout](#3-check-the-checkout)
4. [Read the effective configuration](#4-read-the-effective-configuration)
5. [Run a model evaluation](#5-run-a-model-evaluation)
6. [Read the run directory](#6-read-the-run-directory)
7. [Watch a run and make figures](#7-watch-a-run-and-make-figures)
8. [Prepare geometry and meshes](#8-prepare-geometry-and-meshes)
9. [SU2-native tutorials](#9-su2-native-tutorials)
10. [Find the code for each behavior](#10-find-the-code-for-each-behavior)
11. [Extend the package](#11-extend-the-package)
12. [Moving from v0.1.0](#12-moving-from-v010)

## 1. Start here

Every run starts from one TOML file. `run/task.py` resolves it, builds an OpenMDAO model, calls SU2 for the flow and the
discrete adjoint, and writes a run directory. The terminal shows progress and errors, and the run directory keeps the
same record on disk.

```text
case TOML + overrides -> config/ (load, validate) -> workflows/ (model, task) -> solver/ + geometry/ (SU2, shape) -> records/ (run directory)
```

The usual order is: activate the environment, print the resolved configuration of a shipped case, run it, and then
read its run directory. The commands below run from the checkout root.

## 2. Install and activate

The package needs Python 3.14, SU2 v8.5 with its Python wrappers, Open MPI and an MDO Python stack (OpenMDAO, MPhys,
pyGeo, pyOptSparse). A plain `pip install` does not provision that stack: `setup.sh` builds and installs it.

```bash
git clone https://github.com/Vivk06/mdao-su2.git
cd mdao-su2
bash setup.sh --help
bash setup.sh --all --dry-run
bash setup.sh --all
source activate.sh
```

- `--dry-run` prints every check, download and build command without changing anything. Use it first.
- `--all` installs Open MPI, the Python environment and SU2. IPOPT is opt-in: add `--with-ipopt`.
- The installation root defaults to the checkout's parent directory; `--root DIR` chooses another. The installer writes
  the chosen paths to `.env_local` (git-ignored), which `activate.sh` reads in each new shell.
- Builds are serial by default. `--jobs N` runs N parallel compile jobs for Open MPI, SU2 and IPOPT; the installer warns
  and uses 1 for a non-positive value and caps N at the number of cores.
- The installer pins SU2 `v8.5.0`, Open MPI `5.0.10`, the Python packages and the three helper packages `airfoilmesh`,
  `su2live` and `su2plot` by immutable commit; `bash setup.sh --all --dry-run` lists every pin it installs.

Activate every new shell with `source activate.sh`. With `MDAO_SU2_VERBOSE=1` it also prints the paths it selected.

## 3. Check the checkout

```bash
source activate.sh
bash verify.sh --lane fast
```

The fast lane needs no solver or MPI. It checks the environment, lint and formatting, the layer rule of the package,
the fast tests, and that every shipped TOML resolves. The `parallel` lane (`bash verify.sh 4 --lane parallel`) checks
MPI wiring at the given rank count, and the `solver` lane (`bash verify.sh 4 --lane solver`) runs real SU2 solves on the
RAE 2822 test fixture; both launch `mpirun`.

## 4. Read the effective configuration

A case keeps its configuration in `cases/<case>/input/configs/`: `parent.toml` holds the case tables and shared settings,
and each task file (`run_*`, `opt_*`, `fd_*`) starts with `include = "parent.toml"` and states what differs. Tables
merge recursively; arrays such as `[[points]]` replace the parent's wholesale; the task file wins, and command-line
overrides win over both.

Print the resolved configuration before running anything. This parses and validates the TOML in one process; it runs
no SU2 solve and launches no MPI ranks (importing the package initializes `mpi4py` in that process).

```bash
source activate.sh
CFG=cases/rae2822_rans_sa_hh/input/configs/run_sp.toml
python run/task.py --config "$CFG" --print-config > /tmp/mdao-su2-config.json
python -c "import json; d = json.load(open('/tmp/mdao-su2-config.json')); print(d['execution'], d['case']['mesh'], [p['id'] for p in d['points']])"
```

Read `execution.task`, `case.mesh`, `case.boundaries`, `points`, `geometry`, `dv`, `solver`, `restart` and `output`
before running. The loader rejects unknown keys, retired keys (naming the replacement) and inconsistent combinations,
and an enabled block must state every value it uses. Two flags change one command without editing the file:

```bash
python run/task.py --config "$CFG" --task trim --print-config > /dev/null
python run/task.py --config "$CFG" --set solver.primal.iter=2000 --print-config > /dev/null
```

`--print-config` does not check that input files exist; a run does. The
[reference manual](manuals/reference_manual.md) lists every table, key and default.

## 5. Run a model evaluation

The RAE 2822 `run_sp.toml` evaluates one operating point (`execution.task = "run_model"`): one primal solve. Give the
run its own ID. Runs write under `cases/<case>/output/<run_id>/` by default; `--set output.root=DIR` writes under
another directory.

```bash
source activate.sh
CFG=cases/rae2822_rans_sa_hh/input/configs/run_sp.toml
$(bash tools/bind_cores.sh 4) python run/task.py --config "$CFG" --run-id rae2822_sp_np4 --set output.root=/tmp/mdao-su2-runs
# output: /tmp/mdao-su2-runs/rae2822_sp_np4/
```

`tools/bind_cores.sh 4` prints an `mpirun -np 4` prefix pinned to free physical cores. `python run/task.py --help`
lists the tasks:

| Task | Does |
| --- | --- |
| `run_model` | one primal solve per point |
| `trim` | match each point's lift target by adjusting the angle of attack |
| `compute_totals` | analytic total derivatives through the discrete adjoint |
| `check_totals` | compare the adjoint totals with cold-start finite differences, judged by the bands the TOML states |
| `run_driver` | optimization with the configured pyOptSparse driver |
| `polar` | a lift curve over the configured angles |

`--on-exists {fail,resume,overwrite}` decides what happens when the run directory already exists; the default is to
fail. A solve or optimization is real CFD work: choose the rank count, the output path and the wall time before
starting it.

## 6. Read the run directory

```text
/tmp/mdao-su2-runs/rae2822_sp_np4/
  STATUS                  RUNNING, DONE, FAILED:<error> or STOPPED:<signal>
  run.toml                the effective input, expanded
  resolved_config.json    how the loader interpreted it, with provenance
  results_run_model.json  the task result (results_<task>.json)
  logs/progress.log       the terminal progress, kept on disk
  logs/solver.log.gz      SU2 output of each solve (tail of a successful solve, all of a failed one); plain
                          logs/solver.log while the run is going
  final/                  the final solver artifacts of each point
  su2_workdir/            SU2's working files; removed when the run ends DONE
```

Check `STATUS`, then the convergence values in the result and the histories, before using a coefficient or a gradient.
An optimization also writes `optimization_summary.json` and `evaluations/` with `baseline/`, `calls/call_NNNN/`,
`iterations/iter_NNN/` and `final/`; each folder has `geometry/`, `primal/` and one `adjoint_<functional>/` stage per
adjoint the call ran. The [reference manual](manuals/reference_manual.md#3-run-output-layout) lists every file.

## 7. Watch a run and make figures

The helper packages read recorded files; none of them starts a solve.

```bash
su2live follow /tmp/mdao-su2-runs/rae2822_sp_np4            # live primal and adjoint histories
su2live status /tmp/mdao-su2-runs/rae2822_sp_np4            # one summary of each history
su2plot --help                                              # VTU fields, shapes and numeric CSV columns
python run/plot.py dv-map --config cases/adodg1_naca0012_euler/input/configs/opt_hh_even.toml -o /tmp/mdao-su2-plots/dv_map
# output: /tmp/mdao-su2-plots/dv_map/dv_map.png
```

`run/plot.py` draws the package-specific figures: design-variable maps from a TOML alone (`dv-map`), optimizer
histories from a pyOptSparse `.hst` file (`optimizer`), objective and linear-constraint margins (`iterations`) and span
loads of a wing (`span-load`). Each subcommand's `--help` gives its inputs.

## 8. Prepare geometry and meshes

Meshes are made before a run and admitted by inspection; a run never remeshes. A generated mesh has a recipe
(`cases/<case>/input/mesh/<airfoil>_<family>_mesh_recipe.toml`) that states its source and the settings that generate
it; an imported mesh without a recipe (ADODG Case 2, ONERA M6) states its source in the case's `parent.toml`. Mesh files are named `<airfoil>_<topology>_w<wall nodes>_n<total nodes>k.su2`.

```bash
source activate.sh
airfoilmesh generate --recipe cases/val_e387_rans_sa_bcm/input/mesh/e387_unstr_mesh_recipe.toml --level w566 --output-dir /tmp/e387_w566_mesh
airfoilmesh inspect --help
airfoilmesh convert cases/adodg1_naca0012_euler/input/mesh/naca0012_unstr_w129_n13k_half.su2 --output /tmp/mdao-su2-mesh.vtu
```

`generate` writes the mesh and its JSON and text quality reports. Gmsh can return a different mesh for the same input,
so inspect the report, the markers, the orientation and the hash of every generated file before you place it in a
case. `convert` writes a VTU for viewing; it does not judge whether a mesh suits a solve.

FFD lattices are TOML tables (`[geometry.ffd_box.<name>]`: eight corners, counts and optional stations); only
hand-built lattices are Plot3D files under `input/ffd/`. `run/geometry.py` builds, imports and checks them:

```bash
python run/geometry.py build --recipe cases/adodg3_naca0012_euler/input/mesh/naca0012_tet_mesh_recipe.toml --n-span 5 --name wing_n5
python run/geometry.py check cases/su2_native/oneram6_euler_ffd/mesh_ONERAM6_inv_FFD.su2 --tol 1e-6
python run/geometry.py derivatives --config cases/rae2822_rans_sa_hh/input/configs/fd_cst8.toml --out /tmp/mdao-su2-geometry_check.json
```

`derivatives` checks the parameterization's forward and reverse products against finite differences without a flow
solve.

## 9. SU2-native tutorials

`cases/su2_native/oneram6_euler_ffd/` and `cases/su2_native/rae2822_rans_sa_hh/` run SU2's own
`shape_optimization.py` on a native `opt.cfg`, as a cross-check that does not use this package's model. Each directory
holds its mesh and cfg; nothing is staged from elsewhere. After `source activate.sh`, `run.sh` takes the rank count:

```bash
source activate.sh
bash cases/su2_native/rae2822_rans_sa_hh/run.sh 4
# output: cases/su2_native/rae2822_rans_sa_hh/ (opt.log, DESIGNS/, histories; git-ignored)
```

The script writes in its own directory. Copy the directory elsewhere first if you want to keep the checkout clean.

## 10. Find the code for each behavior

The package under `src/mdao_su2/` is layered: a module imports only from its own or a lower layer, and
`tools/check_layers.py` enforces the rule in the fast lane.

| Layer | Package | What to inspect |
| --- | --- | --- |
| 0 | `base/` | repository paths, MPI helpers that keep ranks together, shared errors |
| 1 | `solver/` | SU2 cfg writing (`cfg_file.py`), the generated SU2 v8.5 option registry (`option_registry.py`, `option_inventory_v85.py`), the response catalog, the wall seam, the OpenMDAO components wrapping pysu2/pysu2ad (`aero_comp.py`, `response_comp.py`, `builder.py`), the URANS primal |
| 1 | `geometry/` | parameterizations (FFD, CST, Hicks–Henne, twist), their registry (`parameterizations.py`), FFD lattices and symmetry pins |
| 2 | `config/` | TOML loading, `include` and overrides (`toml_processor.py`), the typed settings (`*_settings.py`), load-time checks (`checks/`), the switch registry, the objective compiler (`formulation_compiler.py`), the cfg importer and the extension API |
| 3 | `records/output/` | run directory, provenance, results, solve progress and the console |
| 3 | `records/plotting/` | figures from recorded files or from a TOML alone |
| 4 | `workflows/model/` | the OpenMDAO problem for N operating points, adjoint reuse, driver setup |
| 5 | `workflows/verification/` | finite-difference verdicts, `check_totals`, geometry checks and the moment-pivot and shape-sensitivity instruments |
| 6 | `workflows/tasks/` | task dispatch (`runner.py`) and the task handlers |

The command wrappers live in `run/` (`task.py`, `geometry.py`, `plot.py`); reusable utilities in `tools/`
(`shell/` for the installer helpers, `diagnostics/standalone/` for direct pysu2 runs, `diagnostics/verification/` for
the verification instruments); tests in `tools/tests/` (`fast/`, `parallel/`, `solver/`).

### Geometry connects design variables to SU2

![CST coefficients control the upper and lower surfaces](figures/cst_2d_design_variables.png)

*Figure 1.* CST coefficients control the upper and lower surfaces of an airfoil. The diagram shows the type of motion,
not a specific run.

![FFD control points move an embedded airfoil](figures/ffd_2d_design_variables.png)

*Figure 2.* FFD control points move an embedded airfoil.

![A wing in an FFD lattice](figures/ffd_3d_design_variables.png)

*Figure 3.* A wing in an FFD lattice. The selected case TOML names the actual lattice and variables.

The parameterization selected in `[geometry]` produces wall motion; its reverse map returns a sensitivity in the same
design-variable order. SU2 deforms the interior mesh from the wall displacement. A half model pins its symmetry-plane
wall nodes (`[geometry] pin_symmetry`).

### The solver and optimizer exchange responses

```text
design variables -> geometry, wall motion -> SU2 primal (pysu2) -> responses
total derivative <- reverse geometry map  <- SU2 adjoint (pysu2ad)
```

The primal runs through `pysu2`, the discrete adjoint through `pysu2ad`, one adjoint per functional at each operating
point, reused across derivative requests at the same design. `check_totals` compares totals with cold-start finite
differences; its TOML states which rows are judged and with which bands.

## 11. Extend the package

**Add a case.** Create `cases/<case>/input/{mesh,geom,ffd,reference}/` for inputs and
`cases/<case>/input/configs/parent.toml` for the `[case]` tables (boundaries with their roles, reference values,
free stream, physics) and shared settings. Start from a shipped case with the same physics and geometry family, put each
input's source in the mesh recipe comment, then add task TOMLs that include the parent. Resolve every new file with
`--print-config`, then run `bash verify.sh --lane fast`.

**Import an SU2 cfg.** `python -m mdao_su2.config.cfg_importer --cfg <file.cfg> --out /tmp/imported.toml --case-root cases/<case>`
converts an SU2 cfg into a run TOML through the option registry; review it before placing it in a case.

**Add an SU2 option.** Options come from the generated registry, never a hand-typed list. Keys the package does not own
pass through `[solver.su2_extra]`; the reference manual lists the runtime-owned keys it refuses. After an SU2 upgrade,
regenerate the inventory from the SU2 source:

```bash
python -m mdao_su2.solver.option_registry --su2-root "$SU2_SRC" --emit-python src/mdao_su2/solver/option_inventory_v85.py --emit-matrix docs/manuals/su2_compatibility_matrix.md
```

**Add a parameterization.** Implement forward wall motion and its reverse product under `geometry/`, add its `ParamSpec` to
`REGISTRY` in `geometry/parameterizations.py` and its configuration hooks to `HOOKS` in
`config/parameterization_hooks.py`. Preserve
design-variable order, signs, bounds, scaling and symmetry behavior in both directions.

**Add a response or a run hook without touching `src/`.** User Python lives in `extensions/<name>/__init__.py` at the
repository root, and a run enables it in TOML. The shipped `span_load` extension computes the span load, span efficiency
and Trefftz efficiency of a wing after the run; ADODG Case 3 enables it:

```toml
[extensions]
modules = ["span_load"]

[extensions.span_load]
enabled = true
n_stations = 60
span_axis = "y"
lift_axis = "z"
semispan = 3.0
aspect_ratio = 6.0
```

A module defines `register(registry)`, and when it has settings, `parse_settings(raw)` and
`validate(cfg, settings) -> list[str]`. A run hook is a `RunHook(name, after_run)`; a response is a `ResponseSpec` with
an `evaluate(ctx)` that computes the value from SU2's nodal wall loads and an `adjoint_plan(ctx, state)` that returns
the flow-load seeds of its adjoint. A minimal run hook:

```python
# extensions/lift_report/__init__.py
from mdao_su2.config.extension_api import RunHook


def _after_run(ctx):
    """Runs on rank 0 after the task; the returned dict goes to the results file."""
    return {"points": [p.id for p in ctx.cfg.points]}


def register(registry):
    registry.add_hook(RunHook(name="lift_report", after_run=_after_run))
```

`span_efficiency` shows a hook that reads another extension's results, and `tools/tests/wall_force_extension.py` is a
complete test-only response with its adjoint seeds. `src/mdao_su2/config/extension_api.py` documents the contract.

**Add a task.** Add its `TaskSpec` to `TASKS` in `config/execution_settings.py`, its checks in `config/checks/task.py`,
and its handler under `workflows/tasks/`, listed in `HANDLERS` in `workflows/tasks/runner.py` (the runner asserts that
every task has exactly one handler).

## 12. Moving from v0.1.0

| v0.1.0 | v0.2.0 |
| --- | --- |
| `python run/optimize.py --config ... [--output-root DIR]` | `python run/task.py --config ... [--set output.root=DIR]` |
| `cases/<case>/case.toml` + expanded run TOMLs | `cases/<case>/input/configs/parent.toml` + task TOMLs that include it |
| `run/mesh.py` (`airfoil`, `mesh2d`, `wing3d`, `all`, `view`) | `airfoilmesh airfoil`, `airfoilmesh generate`, `airfoilmesh inspect`, `airfoilmesh convert` |
| `run/mesh.py ffd`, `ffd-from-su2`, `check-ffd`, `ffd-freeze` | `run/geometry.py build`, `import`, `check`, `freeze` |
| `run/plot.py convert` | `airfoilmesh convert` |
| `run/plot.py history`, `surface`, `field`, `shape` | `su2live status` / `follow`, `su2plot field` / `shape` / `series`; `run/plot.py span-load` |
| `run/archive.py`, `--archive` | removed; archive a run directory with your own tools |
| `task = "moment_pivot_check"` | `compute_totals` plus `tools/diagnostics/verification/moment_pivot.py` |
| `[mission]` | explicit `[[points]]` and `[[constraints.linear]]` |
| `[postprocess.span_load]` | `[extensions] modules = ["span_load"]` and `[extensions.span_load]` |
| `tests/regression.py` | `bash verify.sh --lane fast|parallel|solver` |
| `docs/human-guide.pdf`, `docs/llm-guides/` | this guide, `docs/manuals/` |

Case directories were renamed: `adodg1_naca0012_euler_ffd` → `adodg1_naca0012_euler`,
`adodg2_rae2822_rans_sa_ffd` → `adodg2_rae2822_rans_sa`, `adodg3_naca0012_euler_ffd` → `adodg3_naca0012_euler` and
`e387_rans_sa_bcm` → `val_e387_rans_sa_bcm`. Meshes keep their content under contract names; the
[validation study](validation-study.md) maps the meshes behind its results. The loader names the replacement of every
retired key.
