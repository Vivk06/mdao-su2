"""Serial geometry and expression derivative checks, without a flow solver."""

import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import openmdao.api as om
from mphys import MPhysVariables
from openmdao.utils.mpi import FakeComm

from ...geometry.parameterizations import add_geometry_dvs, build_geometry_component
from ...geometry.symmetry_pins import symmetry_pinned_rows
from ...solver.mesh import NODES_OF_TYPE, parse_su2_mesh

_V = MPhysVariables.Aerodynamics.Surface
_OUT = f"geometry.{_V.Geometry.COORDINATES_OUTPUT}"


class GeometryComm(FakeComm):
    """Serial buffer collectives required by pyGeo, without MPI communication."""

    def Allreduce(self, send, receive, op=None):
        source = send[0] if isinstance(send, (list, tuple)) else send
        target = receive[0] if isinstance(receive, (list, tuple)) else receive
        np.copyto(target, source)

    def allreduce(self, value, op=None):
        return value

    def Bcast(self, buffer, root=0):
        return None


def build_wall(cfg):
    """Read every design-wall node in global-id order, including 3D faces."""
    points, _, markers = parse_su2_mesh(cfg.mesh_path)
    elements = [e for tag in cfg.case.design_markers for e in markers[tag]]
    gids = sorted({n for e in elements for n in e[1 : 1 + NODES_OF_TYPE[e[0]]]})
    xyz = np.zeros((len(gids), 3))
    xyz[:, : cfg.case.ndim] = [points[g] for g in gids]
    position = {g: i for i, g in enumerate(gids)}
    segments = [(position[e[1]], position[e[2]]) for e in elements if e[0] == 3]
    return SimpleNamespace(gid_order=np.asarray(gids), wall_segments=segments, get_surface_points=lambda: xyz.ravel())


class GeometryGroup(om.Group):
    """The production parameterization wired to the serial case wall."""

    def initialize(self):
        self.options.declare("cfg", recordable=False)
        self.options.declare("wall", recordable=False)

    def setup(self):
        self.add_subsystem("dvs", om.IndepVarComp(), promotes=["*"])
        self.add_subsystem("geometry", build_geometry_component(self.options["cfg"]))

    def configure(self):
        cfg, wall = self.options["cfg"], self.options["wall"]
        self.counts = add_geometry_dvs(self.geometry, wall, cfg)
        for name, (n, _) in self.counts.items():
            initial = cfg.dv.twist.init_deg if name == "twist" else 0.0
            self.dvs.add_output(name, val=np.full(n, initial))
            self.connect(name, f"geometry.{name}")
        self.set_input_defaults(f"geometry.{_V.Geometry.COORDINATES_INPUT}", val=wall.get_surface_points())


def build_geometry_problem(cfg, mode="fwd"):
    """Build only geometry on a serial communicator, even during MPI preflight."""
    wall = build_wall(cfg)
    prob = om.Problem(model=GeometryGroup(cfg=cfg, wall=wall), comm=GeometryComm(), reports=False)
    prob.setup(mode=mode)
    prob.run_model()
    return prob, wall


def check_geometry(cfg, output_path):
    """Compare analytic wall products with central FD, then check expression partials.

    Forward unit products avoid forming a wall-by-wall reverse Jacobian on a
    large 3D surface. After 30 seconds remaining DVs are explicitly marked
    untested; the first and last DV of each family are always checked.
    """
    start = time.monotonic()
    prob, wall = build_geometry_problem(cfg)
    rows = []
    reference = wall.get_surface_points().reshape(-1, 3)
    pins, axis = (np.array([], dtype=int), 0)
    if cfg.geometry.pin_symmetry:
        pins, axis = symmetry_pinned_rows(
            cfg.mesh_path, cfg.case.design_markers, cfg.case.markers_of("sym"), wall.gid_order
        )
    reverse_prob, _ = build_geometry_problem(cfg, mode="rev")
    wall_seed = np.cos(np.arange(reference.size, dtype=float))
    reverse = (
        reverse_prob.compute_jacvec_product(of=[_OUT], wrt=list(prob.model.counts), mode="rev", seed={_OUT: wall_seed})
        if prob.model.counts
        else {}
    )
    for name, (n, _) in prob.model.counts.items():
        baseline = prob.get_val(name).copy()
        for i in range(n):
            if time.monotonic() - start > 30 and i not in (0, n - 1):
                rows.append(dict(name=name, index=i, status="NOT_CHECKED", reason="30 s FD budget"))
                continue
            seed = np.zeros(n)
            seed[i] = 1.0
            analytic = prob.compute_jacvec_product(of=[_OUT], wrt=[name], mode="fwd", seed={name: seed})[_OUT]
            step = 1e-6 if name == "twist" else 1e-7
            values = []
            for sign in (1, -1):
                prob.set_val(name, baseline + sign * step * seed)
                prob.run_model()
                values.append(prob.get_val(_OUT).copy())
            prob.set_val(name, baseline)
            prob.run_model()
            fd = (values[0] - values[1]) / (2 * step)
            error = float(np.linalg.norm(analytic - fd))
            scale = float(np.linalg.norm(fd))
            passed = bool(np.isfinite(error) and error <= 1e-7 + 1e-5 * scale)
            derivative = np.asarray(analytic).reshape(-1, 3)
            pin_ok = not len(pins) or bool(np.all(np.abs(derivative[pins, axis]) < 1e-12))
            sign_ok = True
            if name == "shape" and cfg.geometry.parameterization == "hicks_henne":
                positive = i < cfg.dv.shape.n_dv
                sign_ok = (
                    bool(np.min(derivative[:, 1]) >= -1e-12) if positive else bool(np.max(derivative[:, 1]) <= 1e-12)
                )
            if name == "twist":
                # Positive nose-up rotation about span y raises the LE relative to TE.
                active = np.linalg.norm(derivative, axis=1) > 1e-10
                if np.any(active):
                    sign_ok = bool(np.sum(derivative[active, 2] * (1.0 - reference[active, 0])) >= -1e-10)
            reverse_error = float(abs(np.dot(wall_seed, fd) - reverse[name][i]))
            reverse_ok = reverse_error <= 1e-7 + 1e-5 * abs(float(np.dot(wall_seed, fd)))
            passed = passed and pin_ok and sign_ok and reverse_ok
            rows.append(
                dict(
                    name=name,
                    index=i,
                    status="PASS" if passed else "FAIL",
                    absolute_error=error,
                    relative_error=error / max(scale, 1e-30),
                    reverse_error=reverse_error,
                    pin_pass=pin_ok,
                    sign_pass=sign_ok,
                )
            )
            print(f"[geometry] {name}[{i}] {rows[-1]['status']} error={error:.3e}", flush=True)
    compiled = cfg.objective_compiled
    values = {name: 0.5 + 0.1 * i for i, name in enumerate(compiled.inputs)}
    analytic = compiled.partials(values)
    expression = []
    for name in compiled.inputs:
        plus, minus = dict(values), dict(values)
        plus[name] += 1e-6
        minus[name] -= 1e-6
        fd = (compiled.evaluate(plus) - compiled.evaluate(minus)) / 2e-6
        passed = bool(np.isclose(analytic[name], fd, atol=1e-7, rtol=1e-5))
        expression.append(dict(input=name, status="PASS" if passed else "FAIL"))
    result = dict(
        status="PASS" if all(r["status"] != "FAIL" for r in rows + expression) else "FAIL",
        parameterization=cfg.geometry.parameterization,
        dvs=rows,
        expression=expression,
        elapsed_seconds=time.monotonic() - start,
    )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    prob.cleanup()
    reverse_prob.cleanup()
    print(f"[geometry] {result['status']} -> {path}", flush=True)
    return result
