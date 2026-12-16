# Code manual

Scope: the package structure of mdao-su2 v0.2.0, its data flow, the layer rule, the geometry–solver–optimizer
contracts, derivative routing, extension points and where new files go. Status: current for v0.2.0. Source of truth:
the code under `src/mdao_su2/`, `run/`, `tools/` and `extensions/`; this manual states the contracts and points to the
owning module. The [reference manual](reference_manual.md) lists configuration keys, command flags and run files; the
[human guide](../human-guide.md) walks through the workflows.

## Package map and data flow

```text
run/task.py
  -> config/toml_processor.py::load_config        TOML + include + --set -> RunConfig (typed, validated)
  -> workflows/tasks/runner.py                    run directory, task dispatch, hooks
       -> workflows/model/problem.py              OpenMDAO problem for N >= 1 operating points
            -> geometry/                          design variables -> wall motion (forward and reverse)
            -> solver/                            per-point SU2 cfg pair, pysu2 primal, pysu2ad adjoint
       -> workflows/tasks/<task>.py               run_model, trim, compute_totals, run_driver, polar
       -> workflows/verification/check_totals.py  check_totals
  -> records/output/                              STATUS, run.toml, resolved_config.json, results, logs, final/
```

## Layer model

`tools/check_layers.py` checks every import under `src/mdao_su2/` in the fast lane. A module may import from its own
layer or a lower one; `records.output` and `records.plotting` do not import each other; `solver` does not import
`geometry`; the band `__init__` files (`base`, `records`, `workflows`) import nothing from the package.

| Layer | Package | Responsibility |
| --- | --- | --- |
| 0 | `base/` | `repository.py` (checkout root, case paths, git state), `mpi.py` (rank-0 operations whose failure every rank raises), `errors.py` |
| 1 | `solver/` | SU2 cfg I/O and per-point generation (`cfg_file.py`), the typed option registry and its generated inventory (`option_registry.py`, `option_inventory_v85.py`), response metadata (`response_catalog.py`), the wall seam (`wall_seam.py`), mesh topology and design-mesh artifacts (`mesh.py`), the components (`aero_comp.py`, `response_comp.py`, `builder.py`) and the time-domain primal (`unsteady_primal.py`) |
| 1 | `geometry/` | FFD shapes, twist and geometric constraints (`ffd.py`), lattices and mesh checks (`ffd_lattice.py`), CST (`cst.py`), Hicks–Henne (`hicks_henne.py`), the parameterization registry (`parameterizations.py`), symmetry pins and wing sections |
| 2 | `config/` | loading and overrides (`toml_processor.py`), the typed tables (`case_settings.py`, `flow_settings.py`, `dv_settings.py`, `optimization_settings.py`, `execution_settings.py`, `run_settings.py`), load-time checks (`checks/`), the switch registry (`feature_switches.py`), per-parameterization hooks, the objective compiler (`formulation_compiler.py`), recorded design starts (`design_start.py`), the cfg importer and the extension API |
| 3 | `records/output/` | run directories and provenance (`run_directory.py`), results, solve progress and console tables, the `run_driver` evaluation tree (`driver_recording.py`), geometry artifacts, output capture around the solver components (`solve_hooks.py`) |
| 3 | `records/plotting/` | figures from recorded files or from a configuration alone |
| 4 | `workflows/model/` | problem assembly (`problem.py`), one adjoint per point, functional and design (`adjoint_cache.py`), pyOptSparse driver setup |
| 5 | `workflows/verification/` | finite-difference bands and verdicts (`fd_verdict.py`), `check_totals`, the geometry derivative check and the moment-pivot and shape-sensitivity instruments |
| 6 | `workflows/tasks/` | dispatch (`runner.py`, `HANDLERS`) and the task handlers |

### Module lookup

| Question | Owner |
| --- | --- |
| How are includes, overrides and retired keys handled? | `config/toml_processor.py` (`load_config`, `resolve_dict`, the retired-key table) |
| Where are accepted fields and defaults declared? | the dataclasses of `config/*_settings.py`, composed in `config/run_settings.py::RunConfig` |
| Which combinations are refused? | `config/checks/` (one module per concern); builder selection in `config/checks/task.py::select_builder` |
| Which values must an enabled block state? | `config/feature_switches.py` (`REGISTRY`); `python tools/render_switch_table.py --markdown` prints it |
| How is the objective compiled? | `config/formulation_compiler.py` |
| Who builds and drives the OpenMDAO problem? | `workflows/model/problem.py`, `workflows/model/driver_setup.py`, `workflows/tasks/run_driver.py` |
| Who emits SU2 cfgs and owns each option? | `solver/cfg_file.py`, `solver/option_registry.py` |
| Who selects a response and couples the wall? | `solver/response_catalog.py`, `solver/wall_seam.py`, `solver/aero_comp.py`, `solver/response_comp.py`, `solver/builder.py` |
| Who owns each shape family? | `geometry/parameterizations.py::REGISTRY` and the family modules |
| Who writes the run directory and its records? | `records/output/run_directory.py`, `results.py`, `driver_recording.py`, `solve_progress.py`, `console.py` |
| Who makes meshes? | the pinned `airfoilmesh` package (`airfoilmesh generate`, `inspect`, `convert`) from each case's recipe |
| Who follows and plots SU2 output? | the pinned `su2live` and `su2plot` packages; `run/plot.py` for package-specific figures |

## Geometry, solver and optimizer contracts

- **Design vector.** The design vector orders enabled shape variables, twist variables and selected angle variables.
  Geometry computes wall motion from the undeformed reference surface; SU2 deforms the interior mesh
  (`DEFORM_MESH`, mesh deformation `su2_native`). The reverse geometry product maps SU2 surface sensitivities back to the
  design vector in the same order, with the same signs, bounds and scalers.
- **Wall seam.** The global surface is ordered by mesh-global node index; each rank translates to its local marker
  indices and skips halo vertices. A node shared by two markers contributes one sensitivity. Reference coordinates are
  read once, before any `pysu2ad` driver runs, because later coordinate accessors can be invalid.
- **Primal and adjoint.** The primal uses `pysu2`, the discrete adjoint `pysu2ad`, on the component's communicator. One
  adjoint runs per functional and point; the adjoint uses `MGLEVEL=0`. Primal and adjoint cfgs agree on the mesh,
  markers, reference values, free stream and turbulence (`solver/cfg_file.py::assert_cfg_parity`). An adjoint that ends
  above its residual floor is rejected by the multi-marker components; the 2D single-marker `SU2AeroComp` rejects
  non-finite sensitivities.
- **Angle of attack.** Alpha is in degrees end to end. SU2's `SENS_AOA` is a flow-path partial; the total adds the
  wind-axis force-projection term.
- **Hicks–Henne signs.** Upper amplitudes move outward; a positive lower amplitude moves the lower surface outward,
  opposite in y to the upper surface. A half-model basis that reaches the symmetry plane pins symmetry nodes.
- **Meshes.** Meshes are prepared before a run and admitted by inspection; a run never remeshes. Every trailing edge
  used for a run is one sharp closed point.
- **Stable interfaces.** `solver/aero_comp.py`, `solver/builder.py` and the direct solver scripts in
  `tools/diagnostics/standalone/` keep their MPI, primal and adjoint behavior; extend them through a new module.

## Derivative routing

Every model uses OpenMDAO reverse mode. `config/checks/task.py::select_builder` picks the solver component per point:

| Condition | Builder |
| --- | --- |
| 2D, one design marker, no extra responses | `solver/builder.py::SU2Builder` (`SU2AeroComp`: `C_L`, `C_D`, `C_M`) |
| 3D wall, several design markers, catalog responses or extension responses | `solver/response_comp.py::ResponseSU2Builder` |

`workflows/model/adjoint_cache.py` keeps one adjoint per (point, functional, design) across `compute_totals`,
`check_totals` and the driver. A derivative status per (response, physics profile) pair is `assumed` by default;
`unsupported` needs a cited SU2 source guard or developer answer; `fd_validated` and `fd_failed` come only from a
cold-start `fd_*.toml` gate in the owning case's `input/configs/` with stated bands. No run is gated on the status.
`check_totals` with no band reports the differences without a verdict; a stated band must cover every row kind it
judges. Mostly tangential 2D wall motion is not finite-difference verifiable; use normal-direction rows for gates.

## Extension points

| Change | Where |
| --- | --- |
| A case | `cases/<case>/input/configs/parent.toml` + task TOMLs; inputs in `input/{mesh,geom,ffd,reference}/`; sources in the mesh recipe comment |
| A shape family | forward and reverse maps under `geometry/`, a `ParamSpec` in `geometry/parameterizations.py::REGISTRY`, hooks in `config/parameterization_hooks.py::HOOKS` |
| A catalog response | `solver/response_catalog.py` (keyed from SU2's generated objective enum) |
| A response or run hook in user code | `extensions/<name>/__init__.py`, enabled by `[extensions] modules`; API in `config/extension_api.py` (`ResponseSpec`, `AdjointPlan`, `PrimalResult`, `RunHook`) |
| An SU2 option | `solver/option_registry.py`; regenerate the inventory with `python -m mdao_su2.solver.option_registry --su2-root "$SU2_SRC" --emit-python ... --emit-matrix ...`; unowned keys pass through `[solver.su2_extra]` |
| A task | `TaskSpec` in `config/execution_settings.py::TASKS`, checks in `config/checks/task.py`, handler in `workflows/tasks/` listed in `runner.py::HANDLERS` |
| A command flag | the owning script under `run/` |

Shipped extensions: `extensions/span_load` (span load, span efficiency and Trefftz efficiency of a wing after the run)
and `extensions/span_efficiency` (the zero-lift-corrected span efficiency, from the span-load record). A response
extension supplies `evaluate(ctx) -> PrimalResult` from SU2's nodal wall loads and `adjoint_plan(ctx, state) ->
AdjointPlan` with the flow-load seeds its adjoint applies; `tools/tests/wall_force_extension.py` is a complete
test-only example.

## Placement and working rules

- Case values live in TOML, never in shared Python. Case inputs are read-only during a run; runtime writes go under
  the run directory (`cases/<case>/output/<run_id>/` by default, or `[output] root`).
- Python modules use `snake_case` names under the package that owns the behavior. Figures in the guide live in
  `docs/figures/`.
- The package under `src/` is not installed: `activate.sh` and `pyproject.toml` (`pythonpath`) put `src/` on the import
  path. `pip install -e .` also exposes `mdao_su2` for other tools.
- Tests live in `tools/tests/`: `fast/` (no solver or MPI), `parallel/` (MPI wiring, marker `mpi`) and `solver/`
  (real SU2 solves, marker `solver`). `bash verify.sh --lane fast|parallel|solver|all` runs the lanes; the fast lane
  also runs ruff, the layer check and the resolution of every shipped TOML.
- `setup.sh` provisions the environment; `tools/shell/` holds its shared helpers; `tools/check_env.py` checks the
  environment the fast lane runs in.
