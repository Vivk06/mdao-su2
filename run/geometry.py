#!/usr/bin/env python
"""Process entry point for FFD lattice preparation and checks. No logic lives here.

Commands (``python run/geometry.py <command> --help`` lists the flags):

  build    print or write a ``[geometry.ffd_box.<name>]`` table from flags or a mesh recipe
  import   write the FFD box embedded in a .su2 mesh as a Plot3D .xyz file (--verify: corner check)
  inspect  print the embedded FFD box of a .su2 mesh
  check    embedding or enclosure check of a lattice against a mesh
  freeze   predict the control-point planes SU2 freezes for a wall
  derivatives  geometry preflight of a run TOML: parameterization derivatives against finite differences

Sample commands:

  python run/geometry.py build --recipe cases/adodg3_naca0012_euler/input/mesh/naca0012_tet_mesh_recipe.toml --n-span 5 --name wing_n5
  python run/geometry.py import cases/su2_native/oneram6_euler_ffd/mesh_ONERAM6_inv_FFD.su2 -o /tmp/wing.xyz --verify
  python run/geometry.py check cases/su2_native/oneram6_euler_ffd/mesh_ONERAM6_inv_FFD.su2 --tol 1e-6
  python run/geometry.py derivatives --config cases/<case>/input/configs/<file>.toml --out /tmp/geometry_check.json
"""

import argparse
import json
import os
import sys
import tomllib

BUILD_KEYS = (
    "name",
    "kind",
    "nx",
    "spacing",
    "zspan",
    "x_bounds",
    "y_bounds",
    "z_bounds",
    "x_margin",
    "y_margin",
    "le_te",
    "n_span",
    "nz",
)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Prepare, import, inspect and check FFD lattices",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1],
    )
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--recipe")
    build.add_argument("--level")
    build.add_argument("--name")
    build.add_argument("--kind", choices=("airfoil", "wing"))
    build.add_argument("--nx", type=int)
    build.add_argument("--spacing")
    build.add_argument("--zspan", type=float)
    for axis in "xyz":
        build.add_argument(f"--{axis}-bounds", nargs=2, type=float)
    build.add_argument("--x-margin", type=float)
    build.add_argument("--y-margin", type=float)
    build.add_argument("--le-te", nargs=2, type=float)
    build.add_argument("--n-span", type=int)
    build.add_argument("--nz", type=int)
    build.add_argument("--surface")
    build.add_argument("-o", "--output")
    convert = commands.add_parser("import")
    convert.add_argument("mesh")
    convert.add_argument("-o", "--output", required=True)
    convert.add_argument("--box")
    convert.add_argument("--verify", action="store_true", help="run the corner check (corner-derived vs stored points)")
    inspect = commands.add_parser("inspect")
    inspect.add_argument("mesh")
    inspect.add_argument("--box")
    check = commands.add_parser("check")
    check.add_argument("mesh")
    check.add_argument("--ffd")
    check.add_argument("--run-config")
    check.add_argument("--box")
    check.add_argument("--tol", type=float, required=True)
    check.add_argument("--kmax", type=int)
    check.add_argument("--enclosure", nargs="+")
    check.add_argument("--json", action="store_true")
    freeze = commands.add_parser("freeze")
    freeze.add_argument("mesh")
    freeze.add_argument("--wall", action="append", required=True)
    freeze.add_argument("--continuity", required=True)
    freeze.add_argument("--symmetry-plane", action="store_true")
    freeze.add_argument("--box")
    freeze.add_argument("--json", action="store_true")
    derivatives = commands.add_parser("derivatives")
    derivatives.add_argument("--config", required=True, help="path to a run TOML")
    derivatives.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE", help="override any config key"
    )
    derivatives.add_argument(
        "--out", help="report path (default: <case root>/<output.root>/<run id>/geometry_check.json)"
    )
    return parser


def read_recipe_values(args):
    """Merge the flags over the recipe's ``[mesh.ffd]`` table (and its level) into one value dict."""
    values = {}
    if args.recipe:
        with open(args.recipe, "rb") as stream:
            values = tomllib.load(stream).get("mesh", {}).get("ffd", {})
        if not values.get("enabled", False):
            raise ValueError(f"{args.recipe}: [mesh.ffd] is not enabled")
        if args.level:
            values = {**values, **values.get("levels", {}).get(args.level, {})}
    values = {key: getattr(args, key) if getattr(args, key) is not None else values.get(key) for key in BUILD_KEYS}
    missing = [key for key in ("name", "kind", "nx", "spacing") if values[key] is None]
    if missing:
        raise ValueError(f"FFD build needs {missing} from flags or [mesh.ffd]")
    return values


def run_build(args):
    from airfoilmesh.airfoil import read_surface

    from mdao_su2.geometry.ffd_lattice import build_lattice_from_recipe

    values = read_recipe_values(args)
    coords = read_surface(args.surface) if args.surface and values["kind"] == "airfoil" else None
    content, shape, error = build_lattice_from_recipe(values, coords)
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as stream:
            stream.write(content)
        print(f"geometry build: {values['kind']} {shape} -> {args.output} (max point error {error:.1e})")
    else:
        print(content, end="")
        print(f"geometry build: {values['kind']} {shape} (max point error {error:.1e})", file=sys.stderr)
    return 0


def select_box(mesh, tag, command):
    """The one embedded FFD box of ``mesh``, chosen by ``tag`` when the mesh holds several."""
    from mdao_su2.geometry.ffd_lattice import read_ffd_boxes

    boxes = read_ffd_boxes(mesh, with_surface_points=False)
    if tag is not None:
        boxes = [box for box in boxes if box.tag == tag]
        if not boxes and command == "inspect":
            raise ValueError(f"no FFD box tagged {tag!r} in {mesh}")
    if len(boxes) != 1:
        if command == "inspect" and len(boxes) > 1:
            raise ValueError(f"{mesh} holds {len(boxes)} FFD boxes; pass --box <FFD_TAG>")
        raise ValueError("select exactly one embedded FFD box with --box")
    return boxes[0]


def print_box_summary(box):
    from mdao_su2.geometry.ffd_lattice import recommended_kmax

    n_i, n_j, n_k = box.shape
    print(f"FFD_TAG      : {box.tag}  (level {box.level}, {box.ndim}D)")
    print(f"blending     : {box.blending}")
    print(
        f"lattice      : {'STORED in the mesh' if box.control_points_stored else 'DERIVED from the 8 corners (FFD_CONTROL_POINTS= 0)'}"
    )
    print(f"degree       : {box.degree}  ->  lattice {n_i} x {n_j} x {n_k} = {box.n_control_points} control points")
    print(f"pyGeo kmax   : {recommended_kmax(box)}   (order = nCtl, no interior knots)")
    lo = box.control_points.reshape(-1, 3).min(axis=0)
    hi = box.control_points.reshape(-1, 3).max(axis=0)
    print(f"bounds       : x [{lo[0]:.6g}, {hi[0]:.6g}]  y [{lo[1]:.6g}, {hi[1]:.6g}]  z [{lo[2]:.6g}, {hi[2]:.6g}]")


def run_inspect(args):
    print_box_summary(select_box(args.mesh, args.box, "inspect"))
    return 0


def run_import(args):
    from mdao_su2.geometry.ffd_lattice import CORNER_RECON_TOL, check_corner_reconstruction, write_plot3d

    box = select_box(args.mesh, args.box, "import")
    ok = True
    if args.verify:
        passed, err = check_corner_reconstruction(box)
        if err is None:
            print(
                "corner check : INAPPLICABLE -- FFD_CONTROL_POINTS= 0, so the "
                "lattice below IS the corner-derived one and there is nothing "
                "independent to compare it against."
            )
            print(
                "               Verify the box with the containment check instead "
                "(python run/geometry.py check --enclosure): every wall node must fall inside it."
            )
        else:
            print(
                f"corner check : corner-derived vs stored, max |err| = {err:.3e}"
                f"  (tol {CORNER_RECON_TOL:.0e})  {'PASS' if passed else 'FAIL'}"
            )
        ok = passed
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    write_plot3d(box.control_points, args.output)
    print(f"geometry import: {args.mesh} [{box.tag}] {box.shape} -> {args.output}")
    return 0 if ok else 1


def run_check(args):
    from mdao_su2.geometry import ffd_lattice

    if args.run_config:
        if args.ffd:
            raise ValueError("--run-config and --ffd both name the lattice")
        from mdao_su2.config.toml_processor import load_config

        args.ffd = load_config(args.run_config, check_files=False).ffd_file()
    if args.enclosure:
        result = ffd_lattice.check_enclosure(
            args.mesh, args.enclosure, ffd_path=args.ffd, box_tag=args.box, kmax=args.kmax
        )
        print(
            f"FFD_TAG {result['tag']}: {result['n_points']} wall nodes, "
            f"max embed residual {result['max_residual']:.3e} "
            f"(tol {result['tol']:.0e}) {'PASS' if result['ok'] else 'FAIL'}",
            file=sys.stderr if args.json else sys.stdout,
        )
    else:
        result = ffd_lattice.check_box(args.mesh, args.ffd, args.tol, args.box, args.kmax)
        print(
            f"FFD_TAG {result['tag']}: {result['n_points']} points, kmax {result['kmax']}, "
            f"max |err| {result['max_err']:.3e} (tol {result['tol']:.0e}) "
            f"{'PASS' if result['ok'] else 'FAIL'}",
            file=sys.stderr if args.json else sys.stdout,
        )
    if args.json:
        print(
            json.dumps(
                {
                    "mesh": args.mesh,
                    "ffd": args.ffd,
                    "enclosure": args.enclosure,
                    "passed": result["ok"],
                    **result,
                },
                indent=2,
                default=str,
            )
        )
    return 0 if result["ok"] else 1


def run_freeze(args):
    from mdao_su2.geometry import ffd_lattice

    _, _, frozen, _ = ffd_lattice.compute(args.mesh, args.wall, args.continuity, args.symmetry_plane, args.box)
    for axis in "ijk":
        print(f"freeze_{axis} = {frozen[axis]}", file=sys.stderr if args.json else sys.stdout)
    if args.json:
        print(
            json.dumps(
                {
                    "mesh": args.mesh,
                    "wall": args.wall,
                    "continuity": args.continuity,
                    "box": args.box,
                    "symmetry_plane": args.symmetry_plane,
                    **{f"freeze_{axis}": [int(v) for v in frozen[axis]] for axis in "ijk"},
                },
                indent=2,
            )
        )
    return 0


def run_derivatives(args):
    from pathlib import Path

    # Third-party geometry libraries import mpi4py, but this command uses
    # only serial collectives and must never initialize MPI.
    import mpi4py

    mpi4py.rc.initialize = False
    os.environ["OPENMDAO_USE_MPI"] = "0"
    from mdao_su2.base.errors import ConfigError
    from mdao_su2.config.toml_processor import load_config, parse_set_override
    from mdao_su2.records.output.run_directory import resolve_run_id
    from mdao_su2.workflows.verification.geometry_check import check_geometry

    try:
        overrides = dict(parse_set_override(item) for item in args.overrides)
        cfg = load_config(args.config, overrides, check_files=True)
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2
    if args.out:
        path = Path(args.out)
    else:
        root = Path(cfg.output.root)
        if not root.is_absolute():
            root = Path(cfg.case.root) / root
        path = root / resolve_run_id(cfg) / "geometry_check.json"
    result = check_geometry(cfg, path)
    return 0 if result["status"] == "PASS" else 1


COMMANDS = {
    "build": run_build,
    "import": run_import,
    "inspect": run_inspect,
    "check": run_check,
    "freeze": run_freeze,
    "derivatives": run_derivatives,
}


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except (OSError, ValueError, KeyError) as exc:
        print(f"geometry {args.command}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
