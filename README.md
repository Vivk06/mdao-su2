# mdao-su2

`mdao-su2` connects SU2 flow and discrete-adjoint solves to OpenMDAO and MPhys for aerodynamic shape optimization. You
can parameterize geometry, prepare meshes, configure and optimize runs, and inspect recorded results. The package
includes seven reference cases and two SU2-native tutorial runs.

## Install and activate

The package requires Python 3.14. The runtime stack (SU2 v8.5 with its Python wrappers, Open MPI, OpenMDAO, MPhys,
pyGeo, pyOptSparse and the pinned helper packages `airfoilmesh`, `su2live` and `su2plot`) is installed by `setup.sh`; a
plain `pip install` does not provision it.

On Ubuntu 22.04 or a compatible Linux, from a checkout of this repository, choose a writable install root. The example
below uses `~/shape_optimisation`; change `INSTALL_ROOT` to another path if needed.

```bash
INSTALL_ROOT="$HOME/shape_optimisation"
mkdir -p "$INSTALL_ROOT"
bash setup.sh --all --root "$INSTALL_ROOT" --jobs 8 --dry-run
bash setup.sh --all --root "$INSTALL_ROOT" --jobs 8
```

What the flags do:

- `--root` places Open MPI, the pinned Python 3.14 stack and SU2 v8.5.0 under `INSTALL_ROOT`. Without it, setup uses
  the checkout's parent directory.
- `--dry-run` prints the planned changes and runs the preflight checks without installing anything.
- `--jobs N` sets the number of parallel compile jobs for the Open MPI, SU2 and IPOPT builds. The default is 1 (a
  serial build); a value above the machine's core count is lowered to it.
- `--with-ipopt` adds the optional IPOPT build.
- `--without-openmpi`, `--without-python` or `--without-su2` reuse an existing component. These choices work in either
  flag order.
- `--with-mdolab-checkouts` clones the pinned pySpline, pyGeo, pyOptSparse, preFoil and MPhys sources under
  `INSTALL_ROOT/feature-repos/` for development. Combine it with `--without-python` to clone without reinstalling the
  venv.

Bare `bash setup.sh` installs the Python stack only. Activate the environment in each new shell:

```bash
source activate.sh
```

`bash setup.sh --help` lists every option. The [human guide](docs/human-guide.md) gives the full installation and
workflow instructions.

## Inspect and run a case

Each case keeps a `parent.toml` and task TOMLs under `cases/<case>/input/configs/`. Inspect the resolved configuration
before starting a solver run; this runs no SU2 solve and launches no MPI ranks:

```bash
CFG=cases/rae2822_rans_sa_hh/input/configs/run_sp.toml
python run/task.py --config "$CFG" --print-config
```

To run the task selected by that file, give it a run ID and, optionally, an output root:

```bash
$(bash tools/bind_cores.sh 4) python run/task.py --config "$CFG" --run-id baseline --set output.root=/tmp/mdao-su2-runs
```

The run writes its status, resolved configuration, logs, results and final artifacts to `/tmp/mdao-su2-runs/baseline/`
(by default `cases/<case>/output/<run_id>/`). `python run/task.py --help` lists the tasks: model evaluation, trim,
derivative evaluation and checks, optimization and polars. `run/geometry.py` builds and checks FFD lattices,
`run/plot.py` draws design-variable maps and optimizer figures, `airfoilmesh` generates and inspects meshes, and
`su2live` and `su2plot` follow and plot SU2 output.

## Reference cases

The seven cases include three Aerodynamic Design Optimisation Discussion Group (ADODG) benchmarks:

- [ADODG Case 1: NACA 0012 airfoil, Euler flow](cases/adodg1_naca0012_euler/input/configs/parent.toml)
- [ADODG Case 2: RAE 2822 airfoil, RANS–SA flow](cases/adodg2_rae2822_rans_sa/input/configs/parent.toml)
- [ADODG Case 3: NACA 0012 wing, Euler flow](cases/adodg3_naca0012_euler/input/configs/parent.toml)
- [RAE 2822 airfoil with FFD, CST and Hicks–Henne geometry](cases/rae2822_rans_sa_hh/input/configs/parent.toml)
- [ONERA M6 wing, Euler flow](cases/oneram6_euler_ffd/input/configs/parent.toml)
- [E387 airfoil, RANS–SA with BCM transition](cases/val_e387_rans_sa_bcm/input/configs/parent.toml)
- [NLF(1)-0416 airfoil, RANS–SA with BCM transition](cases/nlf0416_rans_sa_bcm/input/configs/parent.toml)

`cases/su2_native/` holds the ONERA M6 and RAE 2822 SU2-native shape-optimization tutorials, each self-contained.
The [ADODG validation study](docs/validation-study.md) reports recorded outcomes and their evidence limits. Historical
results do not establish grid-independent or experimentally validated absolute drag for these cases.

## Verify and read more

After `source activate.sh`, run the bounded checks with:

```bash
bash verify.sh --lane fast
```

The fast lane needs no solver or MPI. The `parallel` and `solver` lanes launch MPI and SU2 work and take longer:
`bash verify.sh 4 --lane parallel` and `bash verify.sh 4 --lane solver`.

The [human guide](docs/human-guide.md) covers workflows and extension. The
[code manual](docs/manuals/code_manual.md) maps package behavior, and the
[reference manual](docs/manuals/reference_manual.md) lists configuration keys, command flags and run files.

## License

This project is licensed under [LGPL-2.1-only](LICENSE).
