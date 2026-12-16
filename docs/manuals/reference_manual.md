# Reference manual

Scope: mdao-su2 v0.2.0 run configuration keys, command flags, run output files, SU2 option routing and the derivative verification policy. Status: current for v0.2.0. Source of truth: the dataclasses and checks under `src/mdao_su2/config/`, the `--help` of each command, and the writers under `src/mdao_su2/records/output/`. The [human guide](../human-guide.md) shows the workflows and the [code manual](code_manual.md) the module contracts.

This manual describes the v0.2.0 run configuration, commands, output files, SU2 option routing, and derivative verification policy. Run commands from the checkout root after `source activate.sh`. The public examples use the cases under `cases/`, including the standalone SU2 inputs under `cases/su2_native/`.

## 1. Run configuration

A case keeps its inputs under `cases/<case>/input/`. Its shared configuration is `cases/<case>/input/configs/parent.toml`. Task TOMLs in the same directory include the parent and supply the settings for a particular analysis, derivative check, or optimization. `[case].root` resolves relative to the checkout. Case input paths such as `mesh`, `dat_file`, and external FFD files resolve relative to that root.

`include` accepts a filename or an array of filenames. Relative includes resolve from the file declaring them. Includes merge in order, then the declaring file overlays the result. Tables merge recursively. Scalars and arrays replace the earlier value in full, including arrays of tables such as `[[points]]`. The loader rejects cycles and limits the include chain to eight levels. Repeated `--set KEY=VALUE` overrides use dotted paths and zero-based array indices, such as `points.0.aoa_init`. The value parses as TOML first and falls back to a literal string. Validated settings and resolved design-variable metadata are available with:

```bash
source activate.sh
python run/task.py --config cases/adodg1_naca0012_euler/input/configs/opt_hh_even.toml --print-config
```

The tables give schema defaults. **Unset** means omit the key to leave it unspecified. **Required** means the caller supplies it. When a switch requires a value, the schema default in the table is only descriptive.

### Switch registry

**An enabled block states every value it uses.** The switch registry checks for explicit values in the merged configuration, including the conditional fields below. An absent switch is off. Geometric constraints require both the geometry master switch and their own switch.

| Switch | Explicit keys required when on |
|---|---|
| `dv.shape.enabled` | Hicks–Henne requires `n_dv`, `distribution`, `bump_width`, `bound`, `scaler`, `upper_only`. CST requires `bound`, `scaler`, `geometry.n_cst`, `geometry.dat_file`. FFD requires `pattern`, `geometry.ffd`, `bound`, `scaler`, and `direction` or `directions`. `bspline` also requires `n_basis` and `degree`. `grouped_shape` requires `pattern`, `groups`, and `geometry.ffd`. |
| `dv.twist.enabled` | `n`, `lower_deg`, `upper_deg`, `scaler`, `include_root`, `axis_x_fraction`, `init_deg`, `geometry.ffd` |
| `trim.enabled` | `max_iter`, `tol`, `dcl_da_init`, `alpha_clip` |
| `polar.enabled` | `alpha`, `run_urans`. With URANS, also `cl_band`, `urans_max_angles`, `urans_min_cycles`, and `urans`. With more than one point, also `mach_floor`. |
| `constraints.geometry` | Master switch for the four geometric constraints |
| `constraints.volume.enabled` | `le_x`, `te_x`, `n_span`, `n_chord`, `lower` |
| `constraints.le_radius.enabled` | `le_x`, `n_span`, `lower`, `axis`, `chord_dir` |
| `constraints.thickness.enabled` | `axes`, `n_span`, `n_chord`, `scaled`, `te_offset`, `stations`. With `span_y`, also `probe_x` and `span_offsets`. |
| `constraints.curvature.enabled` | `start_x`, `end_x`, `n_pts`, `upper`, `scaler`, `curvature_type`, `ks_coeff` |
| `constraints.lift.enabled` | `kind`, `scaler`, and the bound or bounds selected by `kind` |
| `constraints.moment.enabled` | `kind`, `scaler`, `axis`, and the bound or bounds selected by `kind` |

### Top-level keys

| Key | Type | Default | Meaning |
|---|---|---|---|
| `schema_version` | integer | `1` | Configuration schema version |
| `name` | string | `"run"` | Run name used in the automatic run ID |
| `include` | string or string array | unset | TOMLs merged underneath this file |

### `[case]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `name` | string | required | Case name used in generated cfg names |
| `root` | path string | required | Case root |
| `ndim` | integer | `2` | Mesh dimension, `2` or `3` |
| `mesh` | path string | required | Case-relative SU2 mesh |
| `boundary` | array of tables | `[]` | Mesh marker declarations |
| `reference` | table | section defaults | Coefficient normalization and axes |
| `freestream` | table | section defaults | Shared free-stream conditions |
| `physics` | table | section defaults | Flow model |

### `[[case.boundary]]`

Declare mesh markers by their exact names. A boundary must use a compatible condition for the flow model. The configuration needs a design wall and an outer boundary. Euler uses slip walls and RANS design walls use a viscous wall condition.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `markers` | string or string array | required | One or more distinct mesh markers. `actdisk` uses an inlet/outlet pair. |
| `bc` | string | required | Boundary family from the table below |
| `roles` | string or string array | `[]` | Distinct roles from `design`, `monitor`, `plot`, `analyze`, `deform`, `deform_sym` |
| `value` | number | required by family | Wall heat flux, wall temperature, or engine inflow parameter |
| `coefficient` | number | required by `heattransfer` | Heat transfer coefficient |
| `temperature` | number | required by family | Heat transfer reference temperature or supersonic inlet temperature |
| `total_temperature` | number | required by family | Inlet or exhaust total temperature |
| `pressure` | number | required by family | Outlet or supersonic inlet static pressure |
| `total_pressure` | number | required by family | Inlet or exhaust total pressure |
| `direction` | three numbers | required by family | Inlet or Riemann direction |
| `velocity` | three numbers | required by `supersonic_inlet` | Inlet velocity vector |
| `kind` | string | required by `riemann` | A member of `Riemann_Map` in the SU2 inventory |
| `values` | number array | required by family | Two Riemann values or six actuator-disk values |

| `bc` | Additional keys |
|---|---|
| `euler`, `far`, `sym`, `internal`, `nearfield`, `supersonic_outlet` | — |
| `heatflux`, `isothermal`, `engine_inflow` | `value` |
| `heattransfer` | `coefficient`, `temperature` |
| `inlet` | `total_temperature`, `total_pressure`, `direction` |
| `supersonic_inlet` | `temperature`, `pressure`, `velocity` |
| `outlet` | `pressure` |
| `riemann` | `kind`, `values`, `direction` |
| `engine_exhaust` | `total_temperature`, `total_pressure` |
| `actdisk` | `values` |

### `[case.reference]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `origin_moment` | three numbers | `[0.25, 0.0, 0.0]` | Moment reference coordinates |
| `length` | number | `1.0` | Positive reference length |
| `area` | number | `1.0` | Positive reference area. `0.0` requests SU2 automatic area. |
| `span_axis` | string | unset | `x`, `y`, or `z`. Resolves to `z` in 2D and `y` in 3D. |
| `lift_axis` | string | unset | `x`, `y`, or `z`. Resolves to `y` in 2D and `z` in 3D. |

### `[case.freestream]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `temperature` | number | `288.15` | Positive absolute temperature in kelvin |
| `reynolds_number` | string or number | unset | Positive Reynolds number for turbulent flow. A string preserves exponent formatting. |
| `reynolds_length` | number | `1.0` | Positive Reynolds reference length |
| `pressure` | number | `0.0` | Static pressure. Zero omits the option. The inviscid case supplies positive pressure. |
| `dimensionalization` | string | `""` | Empty omits the option. Values are `DIMENSIONAL`, `FREESTREAM_PRESS_EQ_ONE`, `FREESTREAM_VEL_EQ_MACH`, `FREESTREAM_VEL_EQ_ONE`. |

### `[case.physics]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `kind` | string | `"rans_sa"` | `euler` for inviscid flow or `rans_sa` for the turbulent branch. The turbulence table selects the model. |
| `turbulence` | table | section defaults | Turbulence model and options |
| `transition` | table | section defaults | Transition model and options |
| `gas` | table | section defaults | Explicit fluid and transport overrides |
| `turbulence_intensity` | number | unset | Positive free-stream turbulence intensity |
| `turb2lam_viscosity_ratio` | number | unset | Positive turbulent to laminar viscosity ratio |

### `[case.physics.turbulence]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `model` | string | `"SA"` | `SA` or `SST` |
| `options` | string or string array | `[]` | Options from the selected `SA_Options_Map` or `SST_Options_Map` in the SU2 inventory. SA accepts `NONE`, `NEGATIVE`, `EDWARDS`, `WITHFT2`, `QCR2000`, `COMPRESSIBILITY`, `ROTATION`, `BCM`, `EXPERIMENTAL`. |

### `[case.physics.transition]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `model` | string | `"NONE"` | `NONE` or `LM`. Transition requires turbulent flow. |
| `options` | string or string array | `[]` | `LM_Options_Map` values, available with `model = "LM"` |

### `[case.physics.gas]`

Enum names in this table refer to `ENUMS` in `src/mdao_su2/solver/option_inventory_v85.py`. Unset gas properties leave the corresponding SU2 defaults implicit.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `fluid_model` | string | unset | `FluidModel_Map` |
| `gamma` | number | unset | Ratio of specific heats |
| `gas_constant` | number | unset | Specific gas constant |
| `acentric_factor` | number | unset | Fluid acentric factor |
| `specific_heat_cp` | number | unset | Specific heat at constant pressure |
| `molecular_weight` | number | unset | Molecular weight |
| `viscosity_model` | string | unset | `ViscosityModel_Map` |
| `mu_ref` | number | unset | Reference dynamic viscosity |
| `mu_t_ref` | number | unset | Viscosity reference temperature |
| `sutherland_constant` | number | unset | Sutherland constant |
| `prandtl_lam` | number | unset | Laminar Prandtl number |
| `prandtl_turb` | number | unset | Turbulent Prandtl number |
| `conductivity_model` | string | unset | `ConductivityModel_Map` |
| `turbulent_conductivity_model` | string | unset | `TurbConductivityModel_Map` |
| `init_option` | string | unset | `REYNOLDS` or `TD_CONDITIONS` |
| `freestream_option` | string | unset | `TEMPERATURE_FS` or `DENSITY_FS` |

### `[[points]]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `id` | string | required | Unique operating-point identifier used in output names |
| `mach` | number | required | Mach number |
| `weight` | number | `1.0` | Finite nonnegative relative weight. At least one point has positive weight. |
| `aoa_init` | number | `0.0` | Initial angle of attack in degrees, within the bounds |
| `aoa_lower` | number | `0.0` | Lower angle bound in degrees |
| `aoa_upper` | number | `0.0` | Upper angle bound in degrees |
| `aoa_scaler` | number | `1.0` | Optimizer scale for angle of attack |
| `freestream` | table | inherit case | Point-specific overlay |
| `target_cl` | number | unset | Point-specific lift target, finite and in `(0, 2)` |
| `start_cl` | number | unset | Finite lift target for initial trim |
| `alpha` | string | `"design"` | `design` or `fixed`. An active optimizer angle variable needs increasing bounds. |
| `responses` | string array | `[]` | Additional response names from the response catalog |

### `[points.freestream]`

Attach this table to the preceding `[[points]]` entry. Each supplied value overrides the corresponding case value.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `temperature` | number | inherit case | Positive absolute temperature in kelvin |
| `reynolds_number` | string or number | inherit case | Positive Reynolds number for turbulent flow |
| `reynolds_length` | number | inherit case | Positive Reynolds reference length |
| `pressure` | number | inherit case | Static pressure |
| `dimensionalization` | string | inherit case | Same values as `[case.freestream]` |

### `[geometry]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `parameterization` | string | `"ffd"` | `ffd`, `hicks_henne`, or `cst` |
| `ffd` | string | `""` | Selected key in `ffd_box` or `ffd_files` |
| `zspan` | number | `0.5` | Spanwise extent used by the 2D FFD construction |
| `ffd_box` | table | `{}` | Named inline lattices |
| `ffd_files` | table | `{}` | Named external lattices |
| `ffd_order` | string or integer | `"pygeo_default"` | `pygeo_default`, `bezier`, or integer `kmax >= 2` |
| `dat_file` | path string | `""` | Case-relative airfoil surface used by CST |
| `n_cst` | integer or integer pair | `8` | CST coefficient count or `[n_upper, n_lower]` |
| `pin_symmetry` | boolean | `false` | Pin symmetry-plane motion |

### `[geometry.ffd_box.<name>]`

The name uses letters, digits, underscores, or hyphens. The selected inline box is materialized as a Plot3D lattice in the run directory.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `corners` | eight coordinate triples | required | Box corners in lattice order, `i` fastest, then `j`, then `k` |
| `counts` | three integers | required | Control-point counts along `i`, `j`, and `k` |
| `stations_i` | number array | uniform | Normalized, increasing stations from `0` to `1`, one per `i` point |
| `stations_j` | number array | uniform | Corresponding `j` stations |
| `stations_k` | number array | uniform | Corresponding `k` stations |

### `[geometry.ffd_files]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `<name>` | path string | unset | Case-relative Plot3D lattice file selected by `geometry.ffd` |

### `[dv]` and `dv.start`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `shape` | table | disabled | Shape variables for the selected parameterization |
| `twist` | table | disabled | FFD twist variables |
| `alpha` | table | section defaults | Angle-variable grouping |
| `start` | string | `""` | Start from a run ID or a recorded evaluation directory under the output root. This is the scalar key `dv.start`. |

### `[dv.shape]`

Hicks–Henne uses `enabled`, `n_dv`, `distribution`, `bump_width`, `bound`, `scaler`, and `upper_only`. CST uses the shape bound and scale with its geometry inputs. FFD selects a movement basis through `pattern`. The basis determines which direction, freeze, and end-shape controls apply.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `enabled` | boolean | `false` | Enable shape variables |
| `bound` | number | `0.05` | Positive physical bound magnitude |
| `scaler` | number or string | `"auto"` | Positive optimizer scale, or `auto` for reciprocal bound |
| `n_dv` | integer | `20` | Hicks–Henne bumps per surface, at least one |
| `distribution` | string | `"even"` | Hicks–Henne station spacing, `even` or `1-cos` |
| `bump_width` | integer | `3` | Hicks–Henne exponent in `[1, 15]` |
| `upper_only` | boolean | `false` | Use upper-surface Hicks–Henne variables only |
| `pattern` | string | `"control_point_2d"` | `control_point_2d`, `bspline`, `ffd3d`, `grouped_shape`, or `thickness2d` |
| `n_basis` | integer | `0` | B-spline basis count. Zero follows the interior control-point count. |
| `degree` | integer | `3` | B-spline degree, at least one |
| `outward_only` | boolean | `false` | Restrict motion to the outward sign for a compatible FFD basis |
| `n_le` | integer | `0` | Extra leading-edge variables for a compatible basis |
| `free_te` | boolean | `false` | Add bodily trailing-edge motion for a compatible basis |
| `direction` | string or three numbers | `"y"` | `x`, `y`, `z`, or a direction vector |
| `directions` | array of directions | `[]` | Direction list that overrides `direction` |
| `bounds` | number array | `[]` | Positive bounds by direction. Empty broadcasts `bound`. |
| `link_k` | boolean | `true` | Link the `k` planes for a compatible FFD basis |
| `freeze_i` | integer array | `[]` | Frozen `i` planes |
| `freeze_j` | integer array | `[]` | Frozen `j` planes |
| `freeze_k` | integer array | `[]` | Frozen `k` planes |
| `freeze_points` | index-triple array | `[]` | Individual frozen control points |
| `groups` | array of tables | `[]` | Ordered shape functions for `grouped_shape` |

### `[[dv.shape.groups]]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `bound` | number | required | Finite positive group bound |
| `scaler` | number | required | Finite positive group scale |
| `points` | array of tables | required | Nonempty set of control-point movements for this variable |

### `[[dv.shape.groups.points]]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `index` | three integers | required | Zero-based nonnegative `[i, j, k]` |
| `vector` | three numbers | required | Finite nonzero displacement per unit group variable |

### `[dv.twist]`

Twist uses a wing FFD lattice. Positive twist is nose-up.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `enabled` | boolean | `false` | Enable twist variables |
| `n` | integer | unset | Number of reference-axis sections |
| `lower_deg` | number | unset | Lower bound in degrees |
| `upper_deg` | number | unset | Upper bound in degrees, greater than `lower_deg` |
| `scaler` | number | unset | Positive optimizer scale |
| `include_root` | boolean | unset | Give the root section a twist variable |
| `axis_x_fraction` | number | unset | Reference-axis location as a fraction of FFD box chord, in `(0, 1]` |
| `init_deg` | number | unset | Initial twist in degrees |

### `[dv.alpha]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `per_point` | boolean | `true` | Use point-specific angle design variables |

### `[objective]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `expression` | string | unset | Explicit objective expression, such as `wsum(drag)`. Tasks that assemble the objective require an expression. `wsum` uses normalized point weights. |
| `scaler` | number | unset | Objective scale, required with the expression |
| `parameters` | table | `{}` | Named constants available to the expression |

### `[objective.parameters]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `<name>` | number | unset | Numeric expression parameter |

### `[constraints]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `geometry` | boolean or table | `false` | Geometry master switch. Table form uses `enabled`. |
| `lift` | table | disabled | Lift bound |
| `moment` | table | disabled | Moment bound |
| `linear` | array of tables | `[]` | Linear combinations of point responses |
| `volume` | table | disabled | Volume rail |
| `le_radius` | table | disabled | Leading-edge radius rail |
| `thickness` | table | disabled | Thickness rails |
| `curvature` | table | disabled | Curvature rail |

### `[constraints.geometry]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `enabled` | boolean | `false` | Table form of the geometry master switch |

### `[constraints.lift]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `enabled` | boolean | `false` | Apply a lift constraint |
| `kind` | string | unset | `equals`, `min`, or `range` |
| `equals` | number | unset | Required equality value for `equals` |
| `lower` | number | unset | Required lower bound for `min` or `range` |
| `upper` | number | unset | Required upper bound for `range` |
| `scaler` | number | `1.0` | Optimizer scale |
| `points` | string array | unset | Selected point IDs. Omission applies the constraint to every point. |

### `[constraints.moment]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `enabled` | boolean | `false` | Apply a moment constraint |
| `kind` | string | `"min"` | `equals`, `min`, `max`, or `range` |
| `equals` | number | `0.0` | Explicit equality value for `equals` |
| `lower` | number | `0.0` | Explicit lower bound for `min` or `range` |
| `upper` | number | `0.0` | Explicit upper bound for `max` or `range` |
| `scaler` | number | `1.0` | Optimizer scale |
| `axis` | string | `"z"` | Moment axis, `x`, `y`, or `z` |
| `pivot` | three numbers | case moment origin | Moment reference coordinates for the constraint |
| `points` | string array | unset | Selected point IDs. Omission applies the constraint to every point. |

### `[[constraints.linear]]`

The response is `offset + sum(coeff × response)` across the stated terms. Supply an equality or one or both inequality bounds.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `name` | string | required | Unique constraint name |
| `terms` | array of tables | required | Point response terms |
| `offset` | number | `0.0` | Constant in the response |
| `equals` | number | unset | Equality target |
| `lower` | number | unset | Lower bound |
| `upper` | number | unset | Upper bound |
| `scaler` | number | required | Positive optimizer scale |

### `[[constraints.linear.terms]]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `point` | string | required | Operating-point ID |
| `response` | string | required | Response catalog name available at the point |
| `coeff` | number | required | Coefficient multiplying the response |

### `[constraints.volume]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `enabled` | boolean | `false` | Apply the volume rail |
| `le_x` | number | `0.01` | Forward chordwise sampling position |
| `te_x` | number | `0.99` | Aft chordwise sampling position |
| `n_span` | integer | `2` | Spanwise samples |
| `n_chord` | integer | `10` | Chordwise samples |
| `lower` | number | `1.0` | Lower volume bound |

### `[constraints.le_radius]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `enabled` | boolean | `false` | Apply the leading-edge radius rail |
| `le_x` | number | `0.01` | Leading-edge sampling position |
| `n_span` | integer | `2` | Spanwise samples |
| `lower` | number | `0.8` | Lower radius bound |
| `axis` | three numbers | `[0.0, 1.0, 0.0]` | Thickness direction for the radius calculation |
| `chord_dir` | three numbers | `[-1.0, 0.0, 0.0]` | Chordwise search direction |

### `[constraints.thickness]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `enabled` | boolean | `false` | Apply thickness rails |
| `kind` | string | `"min"` | `min` for lower bounds or `max` for upper bounds |
| `axes` | string | `"chord_zspan"` | `chord_zspan` uses chord fractions and thickness in `y`. `span_y` uses span stations and thickness in `z`. |
| `n_span` | integer | `2` | Spanwise samples per rail |
| `n_chord` | integer | `2` | Chordwise samples per rail |
| `scaled` | boolean | `false` | Use thickness scaled by its baseline |
| `te_offset` | number | `0.05` | Chordwise offset for the aft rail construction |
| `probe_x` | number array | `[]` | Under `span_y`, one chordwise probe position per station |
| `span_offsets` | two numbers | `[0.001, 0.006]` | Increasing outboard band offsets under `span_y` |
| `stations` | array of number pairs | `[[0.35, 0.1204], [0.96, 0.0050], [0.99, 0.0012]]` | Pairs of position and thickness bound |

### `[constraints.curvature]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `enabled` | boolean | `false` | Apply the curvature rail |
| `start_x` | number | `0.01` | Start of the chordwise sampling interval |
| `end_x` | number | `0.16` | End of the chordwise sampling interval |
| `n_pts` | integer | `17` | Samples along the interval |
| `upper` | number | `3.0` | Upper bound |
| `scaler` | number | `1.2e-3` | Positive optimizer scale |
| `curvature_type` | string | `"mean"` | `mean` or `aggregated` |
| `ks_coeff` | number | `1.0` | Aggregation coefficient |

### `[trim]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `enabled` | boolean | `false` | Enable initial secant lift trim |
| `max_iter` | integer | `6` | Trim iteration limit, at least one |
| `tol` | number | `1e-4` | Positive lift tolerance |
| `dcl_da_init` | number | `0.11` | Nonzero initial lift slope per degree |
| `alpha_clip` | two numbers | `[0.0, 5.0]` | Increasing trim angle limits in degrees |

### `[optimizer]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `name` | string | `"SLSQP"` | `SLSQP`, `IPOPT`, or `SNOPT` |
| `debug_print` | string array | `["nl_cons", "objs", "desvars"]` | OpenMDAO debug categories |
| `print_opt_prob` | boolean | `true` | Log the optimizer problem |
| `hist_file` | string | `""` | History filename. Empty selects `opt_<NAME>.hst`. |
| `SLSQP` | table | section defaults | Options forwarded to SLSQP |
| `IPOPT` | table | section defaults | Options forwarded to IPOPT |
| `SNOPT` | table | section defaults | Options forwarded to SNOPT |

The selected optimizer's table overlays the package defaults. Additional option names and values follow the installed optimizer's interface.

### `[optimizer.SLSQP]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `ACC` | number | `1e-5` | Accuracy tolerance |
| `MAXIT` | integer | `60` | Iteration limit |
| `IFILE` | string | `"opt_SLSQP.txt"` | Optimizer text output filename |

### `[optimizer.IPOPT]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `tol` | number | `1e-5` | Optimality tolerance |
| `constr_viol_tol` | number | `1e-5` | Constraint violation tolerance |
| `max_iter` | integer | `100` | Iteration limit |
| `print_level` | integer | `5` | Print level |
| `output_file` | string | `"opt_IPOPT.txt"` | Optimizer text output filename |
| `mu_strategy` | string | `"adaptive"` | Barrier parameter strategy |
| `limited_memory_max_history` | integer | `10` | Limited-memory history length |
| `nlp_scaling_method` | string | `"none"` | Internal problem scaling |
| `alpha_for_y` | string | `"full"` | Multiplier step policy |
| `recalc_y` | string | `"yes"` | Multiplier recalculation |

### `[optimizer.SNOPT]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `Major feasibility tolerance` | number | `1e-5` | Major feasibility tolerance |
| `Major optimality tolerance` | number | `1e-5` | Major optimality tolerance |
| `Minor feasibility tolerance` | number | `1e-5` | Minor feasibility tolerance |
| `Verify level` | integer | `-1` | SNOPT derivative verification level |
| `Function precision` | number | `1e-5` | Function precision |
| `Major iterations limit` | integer | `100` | Major iteration limit |
| `Nonderivative linesearch` | option keyword | enabled with no value | Select the nonderivative line search |
| `Print file` | string | `"opt_SNOPT_print.txt"` | Print log filename |
| `Summary file` | string | `"opt_SNOPT_summary.txt"` | Summary log filename |

### `[solver]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `primal` | table | section defaults | Primal solve controls |
| `adjoint` | table | section defaults | Discrete-adjoint solve controls |
| `numerics` | table | section defaults | Shared discretization |
| `linear` | table | section defaults | Shared linear solver |
| `multigrid` | table | section defaults | Multigrid controls |
| `convergence` | table | section defaults | Convergence controls |
| `adjoint_settings` | table | section defaults | Adjoint-specific options |
| `su2_extra` | table | `{}` | SU2 option passthrough |

Enum-valued settings in the solver, deformation, and SU2 output tables use the emitted cfg key's `ENUM_OF` and `ENUMS` entries in `src/mdao_su2/solver/option_inventory_v85.py`.

### `[solver.primal]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `iter` | integer | `10000` | Solve iteration limit, at least one |
| `mglevel` | integer | `3` | Nonnegative multigrid level count |
| `cfl_adapt` | boolean | `true` | Enable adaptive CFL |
| `cfl_adapt_param` | cfg tuple string | `"( 0.1, 2.0, 1.0, 100.0 )"` | Adaptive CFL parameters |
| `conv_residual_minval` | number | `-9.0` | Log-residual floor, at most zero |

### `[solver.adjoint]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `iter` | integer | `20000` | Solve iteration limit, at least one |
| `mglevel` | integer | `0` | Must be `0` |
| `cfl_adapt` | boolean | `true` | Accepted for cfg parity. The discrete adjoint leaves CFL adaptation inactive. |
| `cfl_adapt_param` | cfg tuple string | `"( 0.1, 2.0, 1.0, 100.0 )"` | Accepted for cfg parity |
| `conv_residual_minval` | number | `-8.0` | Log-residual floor, at most zero |

### `[solver.numerics]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `conv_method_flow` | string | `"JST"` | `CONV_NUM_METHOD_FLOW` |
| `muscl_flow` | string | `"NO"` | `MUSCL_FLOW`, `YES` or `NO` |
| `slope_limiter_flow` | string | `"VENKATAKRISHNAN"` | `SLOPE_LIMITER_FLOW` |
| `venkat_limiter_coeff` | number | `0.03` | `VENKAT_LIMITER_COEFF` |
| `jst_sensor_coeff` | cfg tuple string | `"( 0.5, 0.02 )"` | `JST_SENSOR_COEFF` |
| `time_discre_flow` | string | `"EULER_IMPLICIT"` | `TIME_DISCRE_FLOW` |
| `conv_method_turb` | string | `"SCALAR_UPWIND"` | `CONV_NUM_METHOD_TURB` |
| `muscl_turb` | string | `"NO"` | `MUSCL_TURB`, `YES` or `NO` |
| `slope_limiter_turb` | string | `"VENKATAKRISHNAN"` | `SLOPE_LIMITER_TURB` |
| `time_discre_turb` | string | `"EULER_IMPLICIT"` | `TIME_DISCRE_TURB` |
| `num_method_grad` | string | `"WEIGHTED_LEAST_SQUARES"` | `NUM_METHOD_GRAD` |
| `cfl_number` | number | `4.0` | Positive `CFL_NUMBER` |

### `[solver.linear]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `solver` | string | `"FGMRES"` | `LINEAR_SOLVER` |
| `error` | string | `"1E-1"` | `LINEAR_SOLVER_ERROR` |
| `iter` | integer | `3` | `LINEAR_SOLVER_ITER`, at least one |
| `prec` | string | `"ILU"` | `LINEAR_SOLVER_PREC`. The writer leaves SU2's `ILU` default implicit. |

### `[solver.multigrid]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `cycle` | string | `"V_CYCLE"` | `MGCYCLE` |
| `pre_smooth` | integer | `4` | Nonnegative pre-smoothing count |
| `post_smooth` | integer | `4` | Nonnegative post-smoothing count |
| `correction_smooth` | integer | `1` | Nonnegative correction smoothing count |
| `damp_restriction` | number | `0.5` | Restriction damping |
| `damp_prolongation` | number | `0.5` | Prolongation damping |

### `[solver.convergence]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `startiter` | integer | `10` | `CONV_STARTITER` |
| `cauchy_elems` | integer | `100` | `CONV_CAUCHY_ELEMS` |
| `cauchy_eps` | string | `"1E-6"` | `CONV_CAUCHY_EPS` |

### `[solver.adjoint_settings]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `frozen_visc_disc` | boolean | `false` | `FROZEN_VISC_DISC` |
| `frozen_limiter_disc` | boolean | `false` | `FROZEN_LIMITER_DISC` |
| `relaxation_factor` | number | `1.0` | `RELAXATION_FACTOR_ADJOINT` |
| `objective_function` | string | `"DRAG"` | Initial SU2 adjoint objective. The derivative route sets the functional for each solve. |

### `[solver.su2_extra]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `<SU2_KEY>` | scalar or scalar array | unset | Shared passthrough for both sides |
| `primal` | table | `{}` | Primal-only overrides allowed by the registry |
| `adjoint` | table | `{}` | Adjoint-only overrides allowed by the registry |

### `[solver.su2_extra.primal]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `<SU2_KEY>` | scalar or scalar array | unset | Primal-only passthrough |

### `[solver.su2_extra.adjoint]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `<SU2_KEY>` | scalar or scalar array | unset | Adjoint-only passthrough |

### `[deform]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `linear_solver` | string | `"FGMRES"` | `DEFORM_LINEAR_SOLVER` |
| `linear_solver_prec` | string | `"ILU"` | `DEFORM_LINEAR_SOLVER_PREC` |
| `linear_solver_error` | number | `1e-14` | Positive deformation linear solve tolerance |
| `linear_solver_iter` | integer | `1000` | Linear iteration limit, at least one |
| `stiffness_type` | string | `"WALL_DISTANCE"` | `DEFORM_STIFFNESS_TYPE` |
| `nonlinear_iter` | integer | `1` | Nonlinear iteration limit, at least one |
| `console_output` | boolean | `false` | Enable deformation solver logging |

### `[remesh]`

Runs never remesh. The mesher keys below are accepted for compatibility and have no effect with `mode = "none"`; `[remesh.solver]` `adjoint_stall_window` and `adjoint_stall_delta` set the adjoint stall detection of the multi-marker components.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `mode` | string | `"none"` | Must be `none`: a run deforms its one admitted mesh in memory. `gmsh` is refused at load; generate meshes before the run with `airfoilmesh generate`. |
| `first_cell_height` | number | `2e-6` | First layer height in chord units |
| `growth_ratio` | number | `1.2` | Boundary-layer growth ratio |
| `n_bl_layers` | integer | `25` | Boundary-layer layer count |
| `bl_thickness` | number | `0.0` | Boundary-layer thickness override |
| `fan_angle_deg` | number | `60.0` | Fan angle in degrees |
| `fan_elements` | integer | `7` | Fan resolution |
| `farfield_radius` | number | `100.0` | Outer domain radius |
| `farfield_meshsize` | number | `15.0` | Farfield mesh size |
| `near_meshsize` | number | `0.01` | Near-body mesh size |
| `far_growth_slope` | number | `0.07` | Farfield size growth |
| `wall_meshsize` | number | `0.0` | Wall size. Zero derives it from point spacing. |
| `wake_length` | number | `0.0` | Wake refinement length |
| `wake_angles_deg` | number array | `[]` | Lower and upper wake ray angles from positive `x` |
| `wake_meshsize` | number | `0.0` | Mesh size at the wake apex |
| `wake_stream_slope` | number | `0.0` | Size growth along the wake bisector |
| `viewable_mesh` | array | `[]` | Extra viewable mesh outputs |
| `verbose` | boolean | `false` | Enable mesher logging |
| `mesh_output` | string | `"remesh/mesh_current_{id}.su2"` | Mesh output template with point ID |
| `solver` | table | section defaults | Remesh solver controls |
| `quality` | table | section defaults | Remesh quality bounds |

### `[remesh.solver]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `primal_iter` | integer | `50000` | Primal iteration limit |
| `primal_mglevel` | integer | `0` | Primal multigrid levels |
| `adjoint_iter` | integer | `30000` | Adjoint iteration limit |
| `adjoint_mglevel` | integer | `0` | Adjoint multigrid levels |
| `primal_conv_residual_minval` | number | `-9.0` | Primal log-residual floor |
| `adjoint_conv_residual_minval` | number | `-6.0` | Adjoint log-residual floor |
| `cfl_adapt_param` | cfg tuple string | `"( 0.1, 2.0, 1.0, 1000.0 )"` | Adaptive CFL parameters |
| `adjoint_stall_delta` | number | `0.1` | Residual improvement threshold in decades |
| `adjoint_stall_window` | integer | `2000` | Stall detection window |

### `[remesh.quality]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `min_first_cell_height_ratio` | number | `0.5` | Lower first-cell height ratio to request |
| `max_first_cell_height_ratio` | number | `2.0` | Upper first-cell height ratio to request |
| `min_bl_thickness_ratio` | number | `0.5` | Lower boundary-layer thickness ratio to request |
| `max_bl_thickness_ratio` | number | `2.0` | Upper boundary-layer thickness ratio to request |
| `max_skewness` | number | `0.85` | Skewness ceiling |
| `max_aspect_ratio_p99` | number | `2000.0` | Ceiling for the 99th-percentile aspect ratio |

### `[restart]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `warm_start` | table | section defaults | Reuse solutions inside a run |
| `seed` | array of tables | `[]` | Initialize solver files from an earlier run |
| `clean_solver_files` | boolean | `true` | Clear stale solver restart files before applying seeds |
| `hot_start` | path string | `""` | Case-relative pyOptSparse history to replay under `run_driver` |

### `[restart.warm_start]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `primal` | boolean | `true`, explicit key required | Start subsequent primal solves from the preceding solution. `check_totals` requires `false`. |
| `adjoint` | boolean | `true`, explicit key required | Start subsequent adjoints from their earlier solutions |

### `[[restart.seed]]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `kind` | string | required | `flow` or `adjoint` |
| `from` | string | required | Run ID, which selects its `final/`, or a solver directory under the configured output root |
| `points` | table | `{}` | Destination-to-source point ID map. Empty uses matching IDs. |

### `[execution]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `task` | string | `"run_model"` | `run_model`, `trim`, `compute_totals`, `check_totals`, `run_driver`, or `polar` |
| `parallel_points` | boolean | `false` | Run points concurrently with MPI rank groups. The rank count must accommodate the points and divide evenly among them. |

### `[output]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `root` | path string | `"output"` | Run output root. Relative paths resolve from the case root. |
| `run_id` | string | `"auto"` | Run directory name or automatic UTC timestamp and run name |
| `on_exists` | string | `"fail"` | `fail`, `resume`, or `overwrite` |
| `solver_stdout` | string | `"log"` | `log` retains solve excerpts and failures. `discard` keeps the latest solve stdout. |
| `su2` | table | section defaults | SU2 file and field controls |
| `snapshots` | table | section defaults | Optimization artifact retention |

### `[output.su2]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `wrt_freq` | integer | `10000` | `OUTPUT_WRT_FREQ` |
| `mesh_format` | string | `"SU2"` | `MESH_FORMAT` |
| `tabular_format` | string | `"CSV"` | `TABULAR_FORMAT` |
| `history_output_primal` | string | `"ITER, RMS_RES, AOA, LIFT, DRAG, EFFICIENCY"` | Primal history fields and groups. Required response fields are appended. |
| `history_output_adjoint` | string | `"ITER, RMS_RES, SENS_AOA, LINSOL_RESIDUAL, LINSOL_ITER"` | Adjoint history fields and groups |
| `screen_output_primal` | string | `"INNER_ITER, RMS_RES, LIFT, DRAG"` | Primal screen fields |
| `screen_output_adjoint` | string | `"INNER_ITER, RMS_RES, SENS_AOA, LINSOL_RESIDUAL, LINSOL_ITER"` | Adjoint screen fields |
| `volume_output` | string array | `[]` | Volume and surface field groups. Empty leaves SU2 defaults. |
| `output_files` | string array | `[]` | SU2 file formats. A nonempty list requires `RESTART` and excludes `MESH`. |
| `restart_basename` | string | `"restart_flow"` | Primal restart stem |
| `volume_basename` | string | `"flow"` | Primal volume stem |
| `surface_basename` | string | `"surface_flow"` | Primal surface stem |

The three stems are distinct, use letters, digits, and underscores, and receive the point suffix in the working directory.

### `[output.snapshots]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `mode` | string | `"surface"` | `off`, `surface`, or `volume`. `volume` forces volume retention. |
| `every_n` | integer | `1` | Save every n-th call, at least one |
| `keep_volume` | string | `"all"` | `none`, `baseline_latest`, or `all` |

### `[verification]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `shape_step` | number | `1e-6` | Positive FD shape step |
| `alpha_step` | number | `1e-3` | Positive FD angle step in degrees |
| `twist_step` | number | unset | Positive FD twist step in degrees, required for a twist gate |
| `form` | string | `"central"` | `central`, `forward`, or `backward` |
| `step_calc` | string | `"abs"` | OpenMDAO FD step calculation. `abs` uses the stated physical step. |
| `alpha_band` | number | unset | Relative angle derivative band |
| `alpha_band_moment` | number | `0.0` | Positive value overrides the relative band for `C_M` angle rows |
| `alpha_band_moment_pivot` | number | `0.0` | Positive value judges the `C_M` angle row by equivalent pivot error in chord units and takes precedence over the relative moment band |
| `shape_band` | number | unset | Flat relative band for rows without applicable cancellation data |
| `shape_band_floor` | number | unset | Minimum cancellation-tiered band |
| `shape_band_slope` | number | unset | Multiplier on the per-row cancellation ratio |
| `shape_band_cap` | number | `1.0` | Maximum usable tiered band. Zero disables the cap. |
| `cancellation_cr` | table of number arrays | `{}` | Cancellation ratios by functional in shape DV order |
| `cancellation_cr_param` | string | `""` | Parameterization tag for the cancellation data |
| `shape_rows_unverifiable` | table of integer arrays | `{}` | Explicitly acknowledged unverifiable row indices by functional |
| `alpha_outputs` | string array | `[]` | Additional scenario outputs to check against angle |
| `shape_outputs` | string array | `[]` | Additional scenario outputs to check against shape |

### `[polar]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `enabled` | boolean | `false` | Enable the polar task |
| `alpha` | number array | `[]` | Strictly increasing angle sweep in degrees |
| `cl_band` | number | `0.0` | Positive lift band for selecting URANS candidates |
| `run_urans` | boolean | `false` | Run time-domain continuation at selected angles |
| `urans_max_angles` | integer | `0` | Maximum time-domain angles, at least one when URANS is on |
| `urans_min_cycles` | integer | `0` | Minimum averaging-window cycles, at least one when URANS is on |
| `mach_floor` | number | `0.0` | Positive Mach floor required for multiple points |
| `urans` | table | `{}` | Time-domain SU2 settings |

### `[polar.urans]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `TIME_MARCHING` | string | required with URANS | `DUAL_TIME_STEPPING-1ST_ORDER` or `DUAL_TIME_STEPPING-2ND_ORDER` |
| `TIME_STEP` | number | required with URANS | Positive physical time step |
| `TIME_ITER` | integer | required with URANS | Physical time limit, greater than `WINDOW_START_ITER` |
| `INNER_ITER` | integer | required with URANS | Inner iteration limit |
| `RESTART_ITER` | integer | required with URANS | `1` for first order or `2` for second order |
| `WINDOW_START_ITER` | integer | required with URANS | Averaging starts at or after `RESTART_ITER` |
| `OUTPUT_WRT_FREQ` | SU2 value | required with URANS | Output write frequency |
| `CFL_NUMBER` | number | required with URANS | Inner solver CFL |
| `<SU2_KEY>` | scalar or scalar array | unset | Additional valid SU2 v8.5 time-domain options |

The task owns `RESTART_SOL`, `TIME_DOMAIN`, `MESH_FILENAME`, `SOLUTION_FILENAME`, `RESTART_FILENAME`, `CONV_FILENAME`, `AOA`, `DEFORM_MESH`, `MAX_TIME`, and `WINDOW_CAUCHY_CRIT`. Use `INNER_ITER` and `TIME_ITER` for the two iteration limits. The window convergence controls `CONV_WINDOW_FIELD`, `CONV_WINDOW_CAUCHY_EPS`, `CONV_WINDOW_CAUCHY_ELEMS`, and `CONV_WINDOW_STARTITER` are rejected. If supplied, `OUTPUT_FILES` includes `RESTART` or `RESTART_BINARY` and excludes `MESH`. The steady seed requires binary restart reads and the time-domain writer requires overwrite behavior for restart, surface, and volume outputs.

### `[extensions]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `modules` | string array | `[]` | Modules to load. The package ships `span_load` and `span_efficiency`. |
| `paths` | string array | `[]` | Additional import search directories |
| `<module>` | table | `{}` | Settings parsed by the named module |

### `[extensions.span_load]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `enabled` | boolean | `false` | Produce sectional loads from final solver surfaces |
| `n_stations` | integer | unset | Required when enabled, at least four |
| `span_axis` | string | unset | Required when enabled, `x`, `y`, or `z` |
| `lift_axis` | string | unset | Required when enabled, a different axis from `span_axis` |
| `semispan` | number | unset | Required positive semispan for the elliptic reference |
| `aspect_ratio` | number | unset | Required positive aspect ratio |

### `[extensions.span_efficiency]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `cd0` | number | required | Finite nonnegative zero-angle drag reference. The module requires `span_load` enabled. |

### Retired keys

| v0.1.0 key | v0.2.0 replacement |
|---|---|
| `solver.primal.warm_start` | `restart.warm_start.primal` |
| `execution.adjoint_restart` | `restart.warm_start.adjoint` |
| `execution.clean_restart` | `restart.clean_solver_files` |
| `output.seed` | `[[restart.seed]]` |
| `output.seed_from` | `[[restart.seed]]` |
| `execution.derivative_mode` | Reverse derivative mode is automatic |

## 2. Command reference

Python entry points and console scripts accept `-h` or `--help` at the levels shown. Bracketed arguments are optional unless a row states otherwise.

### `python run/task.py`

| Flag | Meaning |
|---|---|
| `--config CONFIG` | Required run TOML |
| `--task {run_model,trim,compute_totals,check_totals,run_driver,polar}` | Evaluate once, match lift, compute totals, compare them with FD, optimize, or sweep angles |
| `--optimizer {SLSQP,IPOPT,SNOPT}` | Select the optimizer |
| `--cl-target CL_TARGET` | Set the lift equality target |
| `--ffd FFD` | Select a named lattice |
| `--run-id RUN_ID` | Set the run directory name |
| `--on-exists {fail,resume,overwrite}` | Select existing-directory behavior |
| `--seed-from RUN_ID` | Seed each point's flow and adjoint from the named run's `final/` |
| `--parallel-points` | Enable concurrent operating points |
| `--no-trim` | Disable initial trim |
| `--no-constraints` | Disable geometry constraints |
| `--set KEY=VALUE` | Override a dotted configuration key. Repeatable. |
| `--band NAME=VALUE` | Repeatable acceptance-band override. `alpha` maps to `verification.alpha_band`, `shape` to `verification.shape_band`, and `moment_pivot` to `verification.alpha_band_moment_pivot`. |
| `--print-config` | Print the resolved configuration as JSON and exit before solving |

### `python run/geometry.py`

| Subcommand | Inputs and flags | Meaning |
|---|---|---|
| `build` | `--recipe RECIPE`, `--level LEVEL`, `--name NAME`, `--kind {airfoil,wing}`, `--nx NX`, `--spacing SPACING`, `--zspan ZSPAN`, `--x-bounds LO HI`, `--y-bounds LO HI`, `--z-bounds LO HI`, `--x-margin X_MARGIN`, `--y-margin Y_MARGIN`, `--le-te LE TE`, `--n-span N_SPAN`, `--nz NZ`, `--surface SURFACE`, `-o` / `--output OUTPUT` | Print or write an inline FFD box table |
| `import` | `mesh`, required `-o` / `--output OUTPUT`, `--box BOX`, `--verify` | Export an embedded SU2 lattice to Plot3D. Verification compares corner-derived and stored points. |
| `inspect` | `mesh`, `--box BOX` | Print embedded FFD metadata |
| `check` | `mesh`, `--ffd FFD`, `--run-config RUN_CONFIG`, `--box BOX`, required `--tol TOL`, `--kmax KMAX`, `--enclosure ENCLOSURE ...`, `--json` | Check FFD embedding or wall enclosure |
| `freeze` | `mesh`, required `--wall WALL`, required `--continuity CONTINUITY`, `--symmetry-plane`, `--box BOX`, `--json` | Predict control-point planes SU2 freezes |
| `derivatives` | required `--config CONFIG`, `--set KEY=VALUE`, `--out OUT` | Check geometry products against FD. The default report is `<output root>/<run_id>/geometry_check.json`. |

### `python run/plot.py`

All subcommands write to `-o DIR` and record input and figure provenance in `manifest.json`.

| Common flag | Meaning |
|---|---|
| `-o`, `--out DIR` | Required output directory |
| `--format {png,pdf}` | Figure format, default `png` |
| `--dpi DPI` | Raster resolution |
| `--figsize WxH` | Figure dimensions in inches |
| `--colors LIST` | Comma-separated entry colors |
| `--styles LIST` | Comma-separated line styles |
| `--palette {default,categorical}` | Color sequence used in the absence of explicit colors |
| `--legend-out` | Write a separate legend image |
| `--xlim LO,HI`, `--ylim LO,HI` | Axis limits. Use `--xlim=LO,HI` or `--ylim=LO,HI` for signed limits. |
| `--no-footer` | Omit the image footer |
| `--legend-below` | Use one legend below the panels |
| `--font-scale K` | Multiply text sizes by `K`, default `1` |

| Subcommand | Additional inputs and flags |
|---|---|
| `dv-map` | Required `--config TOML`, `--figures FIGURES`, `--wall VTU`, `--dvs NPY`, `--elev DEG`, `--azim DEG`. Draws Hicks–Henne, CST, or FFD variable maps. |
| `optimizer` | Positional `.hst` files, repeatable `--file FILE` and `--label TEXT`, `--figures FIGURES`, `--constraints CONSTRAINTS`, `--dv DV`, `--dv-scale NAME=S`, `--crest CREST`, `--n-dv N_DV`, `--distribution {even,1-cos}`, `--bounds BOUNDS`, `--unit UNIT`, `--iteration ITERATION`. `--constraints` takes comma-separated `NAME[=TARGET][:eq or :ineq]` entries. |
| `iterations` | `--curve LABEL`, `--sample CSV or HST[:row=N]`, `--row ROW`, `--label LABEL`, `--expr EXPR`, `--margin MARGIN`, `--absolute`, `--y-label Y_LABEL`. Draws objective changes and linear-constraint margins from numeric rows. |
| `span-load` | Positional surface `.vtu` files, repeatable `--file FILE` and `--label TEXT`, `--aoa AOA`, `--ref-area REF_AREA`, `--su2-cfg CFG`, required `--semispan SEMISPAN`, `--n-stations N_STATIONS`, `--span-axis {x,y,z}`, `--lift-axis {x,y,z}`, `--no-ratio`. Draws sectional lift and the elliptic reference. |

### `airfoilmesh`

| Subcommand | Inputs and flags | Meaning |
|---|---|---|
| `airfoil` | `--recipe RECIPE`, `--fetch FETCH`, `--output-dir OUTPUT_DIR`, `--starter-recipe`, `--level LEVEL`, `--geometry GEOMETRY`, `--output OUTPUT` | Prepare a Selig surface |
| `generate` | Required `--recipe RECIPE`, required `--output-dir OUTPUT_DIR`, `--level LEVEL`, `--geometry GEOMETRY`, `--threads THREADS` | Generate one mesh recipe level and its quality report |
| `inspect` | `mesh`, `--wall WALL`, `--symmetry SYMMETRY`, `--farfield FARFIELD`, `--report-prefix REPORT_PREFIX` | Measure a mesh |
| `convert` | `mesh`, required `--output OUTPUT`, `--boundary BOUNDARY`, `--merged MERGED`, `--markers MARKERS ...` | Convert SU2 mesh data to VTU |
| `view` | Same inputs and flags as `convert` | Convert SU2 mesh data to VTU for viewing |

### `su2live`

| Subcommand | Inputs and flags |
|---|---|
| `follow` | `run_dir`, repeatable `--point POINT`, `--primal-columns COL ...`, `--adjoint-columns COL ...`, one of `--primal`, `--adjoint`, `--all`, `--by {quantity,point}`, `--window WINDOW`, `--interval INTERVAL`, `--once` |
| `status` | `run_dir`, repeatable `--point POINT`, `--primal-columns COL ...`, `--adjoint-columns COL ...`, `--out OUT` to also write a figure |
| `columns` | `run_dir` |

`follow` defaults to both stages, panels by quantity, a window of `5000` iterations, and a redraw interval of `2` seconds. `--once` prints one frame. Column names come from the recorded SU2 history. `residuals` selects all residual columns for that stage. `columns` lists the available fields.

### `su2plot`

| Subcommand | Inputs and flags |
|---|---|
| `field` | `path`, required `--field FIELD`, `--association {point,cell}`, `--component COMPONENT` for a zero-based component or magnitude, `--slice-axis {x,y,z}`, `--slice-at VALUE`, `--overlay PATH`, `--limits MIN MAX`, `--cmap CMAP`, `--output-dir DIR`, `--filename NAME` |
| `shape` | `paths ...`, `--labels LABELS ...`, `--output-dir DIR`, `--filename NAME` |
| `series` | `path`, required `--x X`, required `--columns COLUMNS ...`, `--log-y`, `--output-dir DIR`, `--filename NAME` |
| `inspect` | `path` |

Plotting commands default to the current output directory. The `field` color map defaults to `viridis`. `inspect` prints VTU fields and bounds.

### Diagnostics

Run these entry points as `python tools/diagnostics/<path>`. The verification commands share `--config CONFIG` (required), `--set KEY=VALUE` (repeatable), and `--run-id RUN_ID`. They use `compute_totals`.

| Script | Inputs and flags |
|---|---|
| `standalone/steady_primal.py` | Required `--cfg CFG`, required `--case-dir CASE_DIR`, optional `--alpha ALPHA` in degrees |
| `standalone/steady_adjoint.py` | Required `--cfg CFG`, required `--case-dir CASE_DIR`, optional `--alpha ALPHA` in degrees |
| `standalone/memory_profile.py` | Required `--primal-cfg PRIMAL_CFG`, `--adjoint-cfg ADJOINT_CFG`, and `--case-dir CASE_DIR` |
| `standalone/wall_fd.py` | Required `--primal-cfg PRIMAL_CFG`, `--adjoint-cfg ADJOINT_CFG`, and `--case-dir CASE_DIR`. `--steps STEPS` is a comma-separated list in chord units, default `1e-5,1e-6,1e-7`. |
| `verification/shape_sensitivity.py` | Shared verification flags. Archives the shape sensitivity fields and checks their contraction. |
| `verification/moment_pivot.py` | Shared verification flags, `--reference-pivot-x`, `--dcm-dalpha-ref`, `--dcl-dalpha`, `--dcd-dalpha`, `--cl`, `--cd`, `--alpha-deg`, `--band-pivot`, `--reference-run`. Checks the change-of-pivot identity for a moment derivative. |

### `bash setup.sh`

| Option | Meaning |
|---|---|
| `--all` | Select Open MPI, Python, and SU2. The default selection is Python only. |
| `--with-openmpi`, `--with-python`, `--with-su2` | Select individual components |
| `--without-openmpi`, `--without-python`, `--without-su2` | Remove components. `--no-openmpi`, `--no-python`, and `--no-su2` are aliases. |
| `--with-ipopt`, `--no-ipopt` | Select or deselect IPOPT explicitly |
| `--with-mdolab-checkouts` | Clone pinned MDOLab and MPhys sources |
| `--force` | Rebuild selected components in place |
| `--force-openmpi`, `--force-python`, `--force-su2`, `--force-ipopt` | Select and rebuild the named component |
| `--recreate-venv` | Delete and recreate the virtual environment |
| `--yes` | Accept setup confirmations |
| `--root DIR` | Installation root, default checkout parent |
| `--venv DIR` | Virtual environment path |
| `--python EXE` | Python executable, default saved value or `python3.14` |
| `--su2live-root DIR`, `--su2plot-root DIR`, `--airfoilmesh-root DIR` | Local checkout paths for editable installs |
| `--su2live-editable`, `--su2plot-editable`, `--airfoilmesh-editable` | Install the corresponding local checkout in editable mode |
| `--su2-ref REF` | SU2 ref, default `v8.5.0` |
| `--openmpi-version V` | Open MPI version, default `5.0.10` |
| `--jobs N` | Compile parallelism for Open MPI, SU2, and IPOPT. Defaults to `1` and is capped at `nproc`. |
| `--dry-run` | Show planned setup actions |
| `--skip-verify` | Skip the final verification step |
| `--bindings-only` | Install or check MPI bindings and stop |
| `-q`, `-v` | Quiet or verbose output |
| `-h`, `--help` | Print usage |

### `bash verify.sh [NP] [--lane LANE]`

| Argument or lane | Meaning |
|---|---|
| `NP` | MPI rank count, default `4` |
| `--lane fast` | Environment, lint, import boundaries, fast tests, and shipped-config resolution |
| `--lane parallel` | MPI wiring, failure propagation, and collectives |
| `--lane solver` | Solver, mesh, and parallel-point contracts. Parallel-point coverage needs at least four ranks. |
| `--lane all` | Run all three lanes |
| `--lane fast,parallel` | Run fast and parallel, the default lane selection |
| `-h`, `--help` | Print usage |

### v0.1.0 command successors

| v0.1.0 command | v0.2.0 command |
|---|---|
| `python run/optimize.py` | `python run/task.py`. Replace `--output-root DIR` with `--set output.root=DIR`. |
| `python run/mesh.py ffd` | `python run/geometry.py build` produces an inline FFD box table. |
| `python run/mesh.py ffd-from-su2` | `python run/geometry.py import` |
| `python run/mesh.py ffd-freeze` | `python run/geometry.py freeze` |
| `python run/mesh.py check-ffd` | `python run/geometry.py check` |
| `python run/mesh.py airfoil` | `airfoilmesh airfoil` |
| `python run/mesh.py mesh2d`, `wing3d`, `section2d` | `airfoilmesh generate` with the corresponding recipe and level |
| `python run/mesh.py view` | `airfoilmesh view` or `airfoilmesh convert` |
| `python run/mesh.py extract` | No direct subcommand in the public CLI |
| `python run/mesh.py all` | Run the preparation, generation, and geometry commands explicitly. |
| `python run/plot.py convert` | `airfoilmesh convert` |
| `python run/archive.py` | No successor |
| `python tests/regression.py` | `bash verify.sh` with the appropriate lane |

## 3. Run output layout

The default run directory is `cases/<case>/output/<run_id>/`. Set `[output].root` or pass `--set output.root=DIR` to choose another root. Set `[output].run_id` or pass `--run-id` to choose its child directory name. An automatic ID uses UTC in `YYYYMMDDTHHMM_<name>` form.

```text
<run>/
  STATUS
  run.toml
  resolved_config.json
  results_<task>.json
  geometry_check.json
  optimization_summary.json
  polar_table.txt
  ffd/<name>.xyz
  logs/
    progress.log
    solver.log
    solver.log.gz
    solver.<NNN>.log.gz
    solver_last.out
    solves/<seq>_<kind>_<point>_<tag>.csv[.gz]
    points/<point>.jsonl
    points/<point>.solver.log[.gz]
    check_totals_openmdao.txt
  opt_hst/
    optimizer.log
    opt_<NAME>.hst
    <optimizer output files>
  su2_workdir/
    <case>_primal_<point>.cfg
    <case>_adjoint_<point>.cfg
    <SU2 histories, fields, solution and restart files>
  final/
    <point>/
      primal.cfg
      primal_history.csv
      restart.dat
      surface.vtu
      volume.vtu
      adjoint_<functional>.cfg
      adjoint_<functional>_restart.dat
      adjoint_<functional>_history.csv
      adjoint_<functional>_surface.vtu
      adjoint_<functional>_volume.vtu
    baseline_surface.npy
    optimized_surface.npy
    optimized_shape_dvs.npy
    optimized_<dv>.npy
  evaluations/
    baseline/
    calls/call_NNNN/
    iterations/iter_NNN/
    final/
  polar/
    design_mesh.su2
    <point>/a<alpha>/
      primal.cfg
      primal_history.csv
      restart.dat
      surface.vtu
      urans.cfg
      urans_history.csv
```

Files are conditional on task, configured outputs, and solve progress.

| Path | Contents and lifecycle |
|---|---|
| `STATUS` | `RUNNING`, `DONE`, `FAILED:<error>`, or `STOPPED:<signal>` |
| `run.toml` | Effective merged TOML with overrides and run provenance |
| `resolved_config.json` | Validated settings, resolved operating points, design variables, and formulation metadata |
| `results_<task>.json` | Task result at full stored precision. Depending on the task it carries coefficients, constraints, totals, FD rows, optimizer outcome, or polar data. The span-load hook publishes `span_load` here. Span efficiency publishes `extensions.span_efficiency`. |
| `geometry_check.json` | Geometry preflight report with forward and reverse product checks, sign and symmetry checks, objective partials, and coverage |
| `ffd/<name>.xyz` | Selected inline FFD lattice written for pyGeo |
| `logs/progress.log` | Terminal progress, task summaries, and completion or failure lines |
| `logs/solver.log` | SU2 stdout excerpts for successful solves, full output for failed solves, and task tracebacks |
| `logs/solver.<NNN>.log.gz`, `logs/solver.log.gz` | Rotated segments and the compressed final log |
| `logs/solver_last.out` | Latest solve stdout with `solver_stdout = "discard"` |
| `logs/solves/<seq>_<kind>_<point>_<tag>.csv[.gz]` | Per-solve history copies for analysis and verification tasks. Driver snapshots keep their own histories. |
| `logs/points/<point>.jsonl` | Per-point solve events with attempt, stage, functional, call, residual, floor, convergence state, and FD metadata when applicable |
| `logs/points/<point>.solver.log[.gz]` | Per-point raw solver stdout. Compressed logs contain a gzip member per solve. |
| `logs/check_totals_openmdao.txt` | OpenMDAO's native FD comparison report |
| `opt_hst/optimizer.log` | OpenMDAO and pyOptSparse text output |
| `opt_hst/<history>` | pyOptSparse history, by default `opt_<NAME>.hst`, or the configured `hist_file` basename |
| `opt_hst/<optimizer output files>` | Files requested by the optimizer, including its configured print or summary files |
| `su2_workdir/` | Generated cfgs and native SU2 outputs. The working directory includes paths and files specific to the selected solver options. It remains available on failure and is normally removed after successful final artifact collection. |
| `final/<point>/primal.cfg` | Generated primal cfg |
| `final/<point>/primal_history.csv` | Last primal history, copied from `history_<point>.csv` |
| `final/<point>/restart.dat`, `surface.vtu`, `volume.vtu` | Last primal restart and fields, copied from the configured `[output.su2]` stems with point suffixes |
| `final/<point>/adjoint_<functional>.cfg`, `adjoint_<functional>_restart.dat` | Cfg and restart per retained functional, with the restart copied from `restart_adj_<point>_<tag>.dat` |
| `final/<point>/adjoint_<functional>_history.csv`, `adjoint_<functional>_surface.vtu`, `adjoint_<functional>_volume.vtu` | Last functional's adjoint history and fields, copied from `history_adj_<point>.csv`, `surface_adjoint_<point>.vtu`, and `adjoint_<point>.vtu` |
| `final/*.npy` | Driver baseline and optimized surface coordinates and geometry variables |
| `optimization_summary.json` | Optimizer, run state, iteration-to-call mapping, snapshot paths, and call classifications |
| `polar_table.txt` | Saved steady and time-domain polar tables and summary |
| `polar/design_mesh.su2` | Retained design mesh when the polar uses a deformed mesh |
| `polar/<point>/a<alpha>/` | Retained per-angle primal cfg, history, restart and surface, plus URANS cfg and history when present. Angle names use two decimal places. |
| `su2_workdir/polar/<point>/a<alpha>/` | URANS working cfg, seeded time levels, time-indexed history, and time-domain SU2 outputs |

A final primal reflects the last solve performed. For `check_totals` this can be a finite-difference perturbation. Polar results are checkpointed with `complete: false` while the sweep is in progress and carry `complete: true` when execution returns normally.

### Optimization evaluations

`baseline/` stores the baseline design. `calls/call_NNNN/` stores saved function evaluations. `iterations/iter_NNN/` exposes the corresponding files for major iterations, using hard links where possible. `evaluations/final/` stores the final optimizer design. A call skipped by `every_n` still appears in `optimization_summary.json` with a null folder.

| Path within an evaluation | Contents |
|---|---|
| `call_summary.json` | Call number, major iteration, status, gradient availability, failure, point coefficients, geometry constraints, adjoints, and stage file inventory |
| `geometry/design_variables.npy` | Shape design variables |
| `geometry/surface_coordinates.npy` | Evaluated surface coordinates |
| `geometry/mesh.su2`, `geometry/mesh.vtu` | Corresponding solver and visualization meshes. Deformed SU2 meshes preserve the source point numbering, connectivity, and markers. |
| `geometry/hicks_henne_bumps.vtu`, `geometry/ffd_box.vtu`, or `geometry/cst_stations.vtu` | Parameterization geometry at the evaluation design |
| `geometry/wing_description.csv` | 3D wing section description when available |
| `primal/` | `config.cfg`, `history.csv`, `restart.dat`, `surface.vtu`, `surface.csv`, `volume.vtu` |
| `adjoint_<functional>/` | `config.cfg`, `history.csv`, `restart.dat`, `surface.vtu`, `surface.csv`, `sensitivity.vtu`, `sensitivity.csv`, `volume.vtu` |

Multipoint solver stage names append `_<point>`. With `keep_volume = "baseline_latest"`, volume fields are kept for the baseline, final, latest call, and latest major iteration. The geometry meshes and surface artifacts follow their own snapshot retention.

## 4. SU2 options

The generated [SU2 v8.5 compatibility matrix](su2_compatibility_matrix.md) lists every SU2 cfg option and enum value with what the package writes and imports.

`src/mdao_su2/solver/option_registry.py` maps typed settings to cfg keys. Its registry records ownership, TOML path, emission conditions, formatting, side, and permitted primal/adjoint differences. `src/mdao_su2/solver/option_inventory_v85.py` supplies the scanned SU2 v8.5 option names and enums. For an enum-valued cfg key, `ENUM_OF` identifies its map in `ENUMS`. The configuration checker validates enum values in emitted cfgs.

| Option owner | Configuration route |
|---|---|
| Typed setting | Set its registered TOML path. For example, `solver.numerics.cfl_number` supplies `CFL_NUMBER`. |
| Marker family and role | Declare `[[case.boundary]]`. Roles supply monitoring, plotting, analysis, deformation, and symmetry markers. The `design` role selects the wall used by the model. |
| Shared passthrough | Set a scanned key directly in `[solver.su2_extra]`. Use a string, number, boolean, or array of those values. Booleans emit `YES` or `NO` and arrays emit SU2 tuples. |
| Side-specific passthrough | Use `[solver.su2_extra.primal]` or `[solver.su2_extra.adjoint]` for permitted side-specific keys. A shared key cannot also occur in either side table. |
| Fixed lift | Use `[trim]`, `[constraints.lift]`, and the point angle settings. The SU2 fixed-lift key family is reserved. |
| Time-domain continuation | Use `[polar.urans]`. Steady passthrough rejects `TIME_DOMAIN = YES`. |

Passthrough rejects unknown inventory keys, invalid enum tokens, typed keys, boundary keys, and runtime-owned keys. Physical and discretization settings such as flow conditions, reference values, mesh, markers, turbulence, and schemes must agree across the primal and discrete adjoint. The side-specific checker enforces this for passthrough.

| Runtime-owned cfg keys | Source |
|---|---|
| `MATH_PROBLEM` | Direct or discrete-adjoint side |
| `OBJECTIVE_FUNCTION`, `OBJECTIVE_WEIGHT` | Functional selected by the derivative route |
| `RESTART_SOL` | Start state for the current solve |
| `DEFORM_MESH` | Mesh workflow and solve stage |
| `MESH_FILENAME` | Resolved mesh path |
| `CONV_FILENAME` | Point and stage history name |
| `RESTART_FILENAME`, `SOLUTION_FILENAME` | Primal restart and solution names |
| `RESTART_ADJ_FILENAME`, `SOLUTION_ADJ_FILENAME`, `VOLUME_ADJ_FILENAME`, `GRAD_OBJFUNC_FILENAME`, `SURFACE_ADJ_FILENAME` | Adjoint point and functional files |
| `VOLUME_FILENAME`, `SURFACE_FILENAME` | Point-specific output names derived from the configured stems |

### Import a cfg

`python -m mdao_su2.config.cfg_importer --cfg CFG --out OUT` imports an SU2 cfg to a run TOML.

| Flag | Meaning |
|---|---|
| `--cfg CFG` | Required source cfg |
| `--out OUT` | Required output TOML |
| `--case-root CASE_ROOT` | Override the repository-relative case root inferred from the cfg path |
| `--mesh MESH` | Override the case-relative mesh. The inferred path uses the source mesh basename under `input/mesh/`. |
| `-h`, `--help` | Print usage |

The importer maps typed keys through the registry, reconstructs boundary declarations and an operating point, and carries eligible untyped keys into `solver.su2_extra`. It regenerates runtime-owned settings from the run configuration. An enabled fixed-lift request imports as lift equality plus trim, with generated bounds and trim controls for review. Imported warm-start settings select cold starts.

## 5. Derivative routing and verification policy

The model computes totals in reverse mode. The SU2 side uses the reverse discrete adjoint via `pysu2ad`, seeded once per required functional at each operating point. The primal and adjoint share the same discretized physical problem. The adjoint supplies angle and wall sensitivities, and the model contracts wall sensitivities with the geometry parameterization's derivatives to form design-variable totals. Objective and constraint derivatives combine point responses through their configured expressions. Derivative tasks run the geometry preflight before constructing the solver.

`compute_totals` evaluates the analytic totals. `check_totals` adds a finite-difference comparison. Set `[restart.warm_start].primal = false` for the FD reference and supply the relevant steps, including `twist_step` when checking twist. With no acceptance bands, the task reports differences. Once any band is stated, every judged row needs its applicable band.

| Row family | Acceptance band |
|---|---|
| Angle | `alpha_band`, with `alpha_band_moment` available for the moment row |
| Moment angle normalized by pivot error | `alpha_band_moment_pivot` compares the derivative discrepancy divided by the magnitude of the body-normal-force slope. The result is an equivalent pivot error in chord units. |
| Shape with matching cancellation data | `max(shape_band_floor, shape_band_slope × C_r)` using the stated functional and row data |
| Shape without matching cancellation data | `shape_band` |
| Shape above the tiered cap | Reject the row unless its index is explicitly acknowledged in `shape_rows_unverifiable`. An acknowledged row is reported as unverified. |

The FD report distinguishes a band violation from a comparison whose noise makes the verdict inconclusive. A preflight checks geometry and objective partials. Aerodynamic total-derivative status requires an applicable aerodynamic comparison.

| Status | Policy |
|---|---|
| `assumed` | The derivative route exists and the response and physics scope still need applicable FD evidence. |
| `unsupported` | The response and physics scope has no supported derivative route. |
| `fd_validated` | An applicable FD check supports the derivative within the stated bands and scope. |
| `fd_failed` | An applicable FD check rejects the derivative against a stated band. |

These labels record evidence for the response and physics scope. They do not change solver routing.
