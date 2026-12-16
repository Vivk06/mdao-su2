# ADODG benchmark study: three cases

The three Aerodynamic Design Optimisation Discussion Group (ADODG) cases provide benchmark evidence that the optimization workflow produced recorded drag reductions. Case 3 also passed mesh admission and a cold finite-difference derivative gate. The record does not establish grid-independent or experimentally validated absolute drag for any case. Case 1 and Case 2 run outputs are historical records; their raw directories are outside this release.

The benchmark is [Yang and Da Ronch, *Aerodynamic Shape Optimisation of Benchmark Problems Using SU2* (2018)](https://doi.org/10.2514/6.2018-0412). Their structured grids and continuous adjoint differ from this project's unstructured meshes and discrete-adjoint OpenMDAO/MPhys workflow. Values read from paper figures are approximate context, not exact regression targets.

![Local drag changes for the three ADODG cases](figures/validation/adodg-summary.png)

*Figure 1.* Recorded local endpoints, with a separate baseline and scale for each case. The Case 1 full-mesh FFD-thickness run appears only in the table because it uses another baseline. The bars show within-case changes, not a ranking across different flows.

## Case 1: transonic NACA 0012 airfoil

At Mach 0.85 and zero angle, the Euler study reduces drag while retaining baseline thickness. The [case parent](../cases/adodg1_naca0012_euler/input/configs/parent.toml) and retained [1-cos Hicks–Henne](../cases/adodg1_naca0012_euler/input/configs/opt_hh_1cos.toml), [even Hicks–Henne](../cases/adodg1_naca0012_euler/input/configs/opt_hh_even.toml), [FFD control-point](../cases/adodg1_naca0012_euler/input/configs/opt_ffd_cp.toml), and [FFD thickness](../cases/adodg1_naca0012_euler/input/configs/opt_ffd_thickness.toml) files give the current runnable forms. They resolve to the same settings as the v0.1.0 inputs ([case](https://github.com/Vivk06/mdao-su2/tree/v0.1.0/cases/adodg1_naca0012_euler_ffd)); see [v0.2.0 notes](#v020-notes).

| Historical local run | Baseline | Final drag | Reduction | Recorded outcome |
| --- | ---: | ---: | ---: | --- |
| Even Hicks–Henne, 20 variables | 468.93 counts, half mesh | 198.22 counts | 57.7% | SLSQP success, 24 major iterations |
| 1-cos Hicks–Henne, 20 variables | 468.93 counts, half mesh | 75.01 counts | 84.0% | SLSQP success, 40 major iterations |
| FFD control points, 9 variables | 468.93 counts, half mesh | 222.43 counts | 52.6% | SLSQP success, 15 major iterations |
| FFD thickness, 9 variables | 454.45 counts, full mesh | 298.11 counts | 34.4% | Separate full-mesh baseline |

The half-mesh baseline lies within the paper's approximately 468–469-count medium-grid range. The local even-family endpoint is near the paper's approximately 205-count 20-variable point, read from a figure to about five counts. The local 1-cos endpoint is about 25 counts lower than the paper's approximately 100-count point. The paper documents mesh-dependent, non-unique optimized branches, so the latter difference cannot be assigned a scalar pass or failure. Both studies show strong drag reduction and an altered transonic shock pattern.

The retained half mesh has no complete admission record or local grid-error estimate. No Case 1 finite-difference TOML checks these shape rows.

## Case 2: transonic RAE 2822 airfoil

At Mach 0.734 and Reynolds number 6.5 million, the RANS–SA problem minimizes drag at lift 0.824 with a moment bound and retained area. The [case parent](../cases/adodg2_rae2822_rans_sa/input/configs/parent.toml) and retained [1-cos](../cases/adodg2_rae2822_rans_sa/input/configs/opt_hh_1cos.toml), [even](../cases/adodg2_rae2822_rans_sa/input/configs/opt_hh_even.toml), and [FFD](../cases/adodg2_rae2822_rans_sa/input/configs/opt_ffd_cp.toml) files select a 65,458-point, 85,330-cell unstructured mesh, [`rae2822_unstr_w1102_n65k.su2`](../cases/adodg2_rae2822_rans_sa/input/mesh/rae2822_unstr_w1102_n65k.su2), the v0.1.0 [`mesh_adodg2_remesh_25k.su2`](https://github.com/Vivk06/mdao-su2/blob/v0.1.0/cases/adodg2_rae2822_rans_sa_ffd/input/mesh/mesh_adodg2_remesh_25k.su2) under its contract name. The historical summary reports those counts, although no stored hash proves file identity.

| Historical local run | Baseline drag | Final drag | Reduction | Final constraints |
| --- | ---: | ---: | ---: | --- |
| 1-cos Hicks–Henne, 20 variables | 217.16 counts | 135.70 counts | 37.5% | Lift 0.8240, moment and area passed |
| Even Hicks–Henne, 20 variables | 217.16 counts | 136.34 counts | 37.2% | Lift 0.8240, moment and area passed |
| FFD control points, 18 variables | 217.16 counts | 136.52 counts | 37.1% | Lift 0.8240, moment and area passed |

The paper reports about 38% drag reduction across structured-grid comparisons. The three retained local parameterizations cluster at 37.1–37.5%, with similar aft-shifted, weakened-shock patterns in the historical pressure and Mach plots. The local absolute baseline drag is below the paper's 228.81–241.24-count grid range, so the reduction trend is the defensible comparison. A removed historical 30-variable 1-cos endpoint missed lift by 0.54%; it is not counted as feasible here.

In the Hicks–Henne files, `n_dv = 20` is the bump count per surface: the Case 2 files place 20 bumps on each surface (40 shape variables, as the v0.1.0 files resolved), while the Case 1 half-model files place 20 on the upper surface only. The table labels follow `n_dv`.

The selected mesh has no recorded admission gate or grid-error estimate, and no Case 2 finite-difference TOML is shipped. Historical optimizer summaries cannot certify derivative or physical drag accuracy in this checkout.

## Case 3: subsonic rectangular wing

The [wing case](../cases/adodg3_naca0012_euler/input/configs/parent.toml) uses Euler flow at Mach 0.5 and lift 0.375. The [five-twist optimization](../cases/adodg3_naca0012_euler/input/configs/opt_ffd_twist_n5.toml) ([v0.1.0 input](https://github.com/Vivk06/mdao-su2/blob/v0.1.0/cases/adodg3_naca0012_euler_ffd/input/configs/opt_ffd_twist_n5.toml)) selects the exact-leading-edge mesh, now [`naca0012_tet_w40k_n241k.su2`](../cases/adodg3_naca0012_euler/input/mesh/naca0012_tet_w40k_n241k.su2) (the v0.1.0 `mesh_adodg3_le_exact.su2`), five trailing-edge twist variables within ±4 degrees, a fixed trim angle of 4.263906770 degrees, and SLSQP. The admitted mesh has 1,283,195 tetrahedra.

| Check | Recorded result | Scope |
| --- | --- | --- |
| Mesh | Structural and quality admission passed | One exact-leading-edge mesh; no local grid uncertainty |
| Derivatives | Cold finite differences passed 12 of 12 twist and angle rows at 60 ranks | Twist band 10⁻³; angle band 10⁻⁴; other geometry rows untested |
| Optimization | SLSQP succeeded after 13 major iterations and 14 calls at 64 ranks; no failed call | Accepted primals and adjoints reached the configured −12 residual floor |
| Lift | Final lift 0.37499997; largest call deviation from 0.375 was 0.000009 | Recorded lift constraint passed |

Near-field drag fell from 65.487 to 64.542 counts, a 0.945-count or 1.44% reduction. Span efficiency \(e_0\) rose from 0.9360 to 0.9472, or 1.20%. The paper's five-variable wing shows about 0.9 count of drag reduction and about 1.26% efficiency improvement, read from figures and text. Local twist moved positive inboard and negative outboard, matching the published direction. These compare changes, not absolute coefficients.

The separate Trefftz induced-drag estimate fell by 1.06–1.45 counts over modal orders 5–15. The near-field reduction has the same sign and is 65–89% of that estimate. The near-field reduction lies 0.12 count outside the modal range, with no acceptance band for that gap. The near-field minus Trefftz offset changed by 0.41 count.

The scheme reports −14.22 counts of zero-lift drag and roughly 11 counts of near-field versus Trefftz offset at the trimmed designs. Those offsets prevent an absolute-drag validation claim. A grid-refinement study of the drag change remains open.

## What the evidence establishes

| Evidence | Case 1 | Case 2 | Case 3 |
| --- | --- | --- | --- |
| Runnable current configuration | Retained 20-variable HH and FFD files | Retained `n_dv = 20` HH files (20 bumps per surface) and FFD files | Trim, derivative, and five-twist files |
| Historical benchmark comparison | Baseline and drag-reduction trends | Drag-reduction and shock-pattern trends | Drag change, efficiency, and twist direction |
| Mesh admission | Incomplete for historical half mesh | No recorded gate for selected remesh | Passed for exact-leading-edge mesh |
| Cold finite-difference gate | None for these shape rows | None for this mesh | 12/12 tested rows passed |
| Grid uncertainty and absolute physical validation | Not established | Not established | Not established |

These comparisons support using the three configurations as benchmark workflows. A new run needs its own mesh, residual, derivative, and final-constraint checks. Physical validation would also require a numerical-error bound from grid refinement and independent data with stated uncertainty.

**Sources.** The benchmark is Yang and Da Ronch (2018), [DOI 10.2514/6.2018-0412](https://doi.org/10.2514/6.2018-0412), especially Figs. 6, 14, 26, and 30–33. Case 1 and Case 2 values were transcribed from the project's archived ADODG study and run summaries. Those raw runs are not bundled.

Case 3 conditions and gates come from the recorded five-twist run and selected TOMLs. [Recorded case evidence](#recorded-case-evidence) below keeps the v0.1.0 case and derivative limits. No published paper figures are copied here.

## v0.2.0 notes

v0.2.0 adds no new CFD or derivative result. The release moved the cases to the `parent.toml` + task TOML layout and
renamed the case directories and meshes; the checks below were made on the shipped files on 2026-12-17 and concern file
identity and configuration only.

| Check | Result |
| --- | --- |
| Case 2 mesh file | `rae2822_unstr_w1102_n65k.su2` is byte-identical to the v0.1.0 `mesh_adodg2_remesh_25k.su2` (SHA-256 `8d65db949c99e17cf98caec46487a506da2253457baf243081831d5aaeb53b19`); its header gives `NPOIN= 65458` and `NELEM= 85330`. This identifies the shipped file; it does not prove that the historical runs read this file, so the caveat above stands. |
| Case 3 mesh file | `naca0012_tet_w40k_n241k.su2` is byte-identical to the v0.1.0 `mesh_adodg3_le_exact.su2` (SHA-256 `880b2cae3a9e152216e71173ab0f7550a5a62bae00ce28ecc580bfc5ca4224bd`); its header gives `NELEM= 1283195`. |
| Case 1 meshes | `naca0012_unstr_w129_n13k_half.su2` and `naca0012_unstr_w128_n24k.su2` are byte-identical to the v0.1.0 half and gmsh full meshes. |
| FFD lattices | The `[geometry.ffd_box]` tables that replace the v0.1.0 lattice files reproduce every control point to within 5e-11 (the files' print precision). |
| Run settings | Each of the 33 v0.1.0 task TOMLs of the seven cases, resolved by the v0.1.0 code, matches its v0.2.0 counterpart resolved by the v0.2.0 code in Mach, angle, Reynolds number, physics, numerics, solver caps and floors, design variables, constraints, trim and optimizer settings. `derivative_mode = "auto"` requests are now always reverse mode, which changes product cost, not the total. Outside the ADODG cases, the RAE 2822 moment-pivot task is now `compute_totals` judged by `tools/diagnostics/verification/moment_pivot.py`, and its mission task states explicit points and linear constraints expanded from the v0.1.0 `[mission]` table. |

## Recorded case evidence

This section keeps the case records published with v0.1.0. Paths are updated to v0.2.0; the values, conditions and
limitations are unchanged and were not re-measured.

### Case dossiers

| Case directory (v0.1.0 name) | Evidence boundary |
| --- | --- |
| `adodg1_naca0012_euler` (`adodg1_naca0012_euler_ffd`) | Euler NACA 0012 full and half models. The half model pins symmetry nodes. Grid sensitivity for the shipped meshes is not measured; another Euler derivative gate does not cover every shape row. |
| `adodg2_rae2822_rans_sa` (`adodg2_rae2822_rans_sa_ffd`) | RAE 2822 transonic RANS-SA. The selected remesh has no recorded admission gate or original source; no finite-difference TOML is shipped for this mesh. |
| `adodg3_naca0012_euler` (`adodg3_naca0012_euler_ffd`) | Euler wing on the exact-leading-edge mesh. The five-variable twist gate and optimization are recorded; local grid uncertainty is unverified. |
| `rae2822_rans_sa_hh` | RAE 2822 RANS-SA includes baseline, multipoint, mission, optimization, and several derivative checks. Each gate's own TOML states its band and exclusions. |
| `oneram6_euler_ffd` | ONERA M6 Euler wing. Multiple wall markers and the symmetry plane are part of the derivative contract. An 18-row finite-difference record passed at 36 ranks. |
| `val_e387_rans_sa_bcm` (`e387_rans_sa_bcm`) | E387 transition studies. SA-BCM primals and finite analytic totals were recorded, but no SA-BCM finite-difference gate establishes derivative accuracy. |
| `nlf0416_rans_sa_bcm` | NLF(1)-0416 transition studies. Mach 0.25 primals were accepted; the shipped Mach 0.40 case has no accepted run in the record. Derivatives are assumed. |

### Derivative records

| Recorded object | Result and limitation |
| --- | --- |
| Standalone RAE 2822 derivative | At Mach 0.74, the recorded finite-difference agreement was 0.00 to 0.07 percent. The result is specific to its selected rows and conditions. |
| RANS-SA efficiency derivative | The angle row had relative error 1.7e-5; 5 of 8 shape rows passed. Three leading-edge rows were excluded and are not validated by that record. |
| ONERA M6 multi-marker path | A 36-rank seam comparison was bit-identical, and 18 finite-difference rows were in band. |
| ADODG Case 3 twist | The exact-leading-edge mesh passed 12 of 12 cold-start twist and angle rows at 60 ranks. Twist band: 1e-3. Angle band: 1e-4. This does not validate normal shape rows on other Euler meshes. |
| E387 SA-BCM | A Mach 0.55 primal reached residual -11; analytic totals were finite after an adjoint at -8. A finite-difference derivative gate has not been established. |
| Langtry–Menter transition | SU2 v8.5 does not supply the transition solver slot required by its discrete-adjoint setup. The supported scope is primal-only. |

| Gate TOML | Stated bands and scope |
| --- | --- |
| [`rae2822_rans_sa_hh/.../fd_check_totals.toml`](../cases/rae2822_rans_sa_hh/input/configs/fd_check_totals.toml) | Shape floor `0.001`, slope `0.002*C_r`, angle band `0.00012`. A measured `dC_L/dalpha` relative error of `0.000118` at four ranks exceeds the general `0.0001` angle recommendation. The gate applies to that file's mesh, physics, points, and rows. |
| [`oneram6_euler_ffd/.../fd_check_totals.toml`](../cases/oneram6_euler_ffd/input/configs/fd_check_totals.toml) | The same shape floor and slope, an angle band of `0.0001`, and a `wing` cancellation-ratio table. Its first drag row has `C_r = 239.3`, giving a band of `0.4786`; this does not set a tolerance for another parameterization. |

Mostly tangential 2D wall motion is outside the reliable shape-derivative contract. A cold finite-difference sweep
needs a stable adjacent-step plateau and a band stated by the selected gate TOML. The generally recommended shape band
is `max(1e-3, 2e-3*C_r)`, capped at 1.0, with `C_r` the measured cancellation ratio; the generally recommended angle
band is 1e-4. A converged primal does not establish adjoint convergence or physical validation.

### Recorded baselines and physical limits

| Case and condition | Recorded value | Interpretation |
| --- | --- | --- |
| RAE 2822 at Mach 0.74, angle 2.70 degrees | Lift 0.791755; drag 0.020697 | Historical values on the 13,937-point mesh; the solver-lane tests use them as regression pins, not as validation. |
| RAE 2822 four-point trim | Weighted drag 0.020637 | Historical value; inspect each point before adopting a new-run baseline. |
| ADODG Case 3 exact-leading-edge mesh | Zero-lift drag -14.22 counts; trim angle 4.263906770 degrees at lift 0.375 | Absolute drag has a mesh-and-scheme offset. Local grid uncertainty is unverified. |
| ADODG Case 3 five-variable twist optimum | Drag 65.487 to 64.542 counts; span efficiency 0.9360 to 0.9472 | The accepted result is the drag change of -0.945 count, not raw absolute drag. The near-field to Trefftz offset changed by 0.41 count. |
| NLF(1)-0416 at Mach 0.25 | At 0 and 4 degrees: lift 0.4748 and 0.9183; drag 0.020717 and 0.031434 | These primals were accepted. A Mach 0.75 trial was rejected after a residual plateau; it is not a shipped accepted condition. |

A 12-rank NACA 0012 Euler benchmark stopped at density residual -12.781 against a -13 target; that rank count is not
validated for the benchmark. The 2D Gmsh generator can return distinct interior meshes for identical inputs. One E387
finest-level repeat failed a 0.85 skewness gate with 0.908. Admit and compare each mesh file, including a regenerated
one. A successful optimizer exit still requires converged primal and adjoint solves and final unscaled constraints.

### Input provenance

The bundled tutorial meshes, FFD lattices, and native SU2 comparison inputs have unresolved per-input provenance or
license evidence; each mesh recipe states what is known. The intermediate Gmsh file of the Case 2 remesh is not
shipped; its selected SU2 mesh remains. Numerical checks do not establish redistribution rights. Do not claim physical
validation from a published comparison without stated numerical, input, and experimental uncertainties.
