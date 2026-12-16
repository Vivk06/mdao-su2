"""Solver stdout kept out of the terminal, and the run's progress log.

Inside the console, file descriptor 1 (where SU2 writes) goes to
``<logdir>/solver.log`` on rank 0 (``solver_stdout = "log"``) or to
``<logdir>/solver_last.out`` (``"discard"``, truncated before each solve), and
to ``/dev/null`` on other ranks. Python's ``sys.stdout`` on rank 0 is a tee to
the terminal and ``<logdir>/progress.log``, so task reports and progress lines
reach both while SU2's residuals reach neither.

Under ``"log"``, a solve that succeeds keeps its header line and its last
``KEEP_LINES`` lines; a failed solve keeps all of its output. Between solves,
once ``solver.log`` passes ``ROTATE_BYTES``, it is gzipped to
``solver.<NNN>.log.gz`` and a new ``solver.log`` is opened.

With a run directory, each point root also sends a solve's SU2 output to
``logs/points/<point>.solver.log`` and gzips it to ``<point>.solver.log.gz``
when the solve ends (``redirect_stdout_fd``), so every point keeps its own
log. A traceback goes to the solver output, never to the terminal.
"""

import ast
import ctypes
import glob
import gzip
import json
import os
import shutil
import sys
import warnings
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone

from ...base.repository import REPO, git_head

#: Lines a successful solve keeps in ``solver.log`` after its header line.
KEEP_LINES = 30
#: ``solver.log`` size past which it is gzipped and reopened between solves.
ROTATE_BYTES = 50 * 1024 * 1024


def show_warnings_once(comm):
    """Python and OpenMDAO warnings: shown once on rank 0, ignored elsewhere.

    One copy per rank flooded the console at 48 ranks. OpenMDAO sets its own
    ``always`` filters at import, so this must run after that import and
    before the problem is built. An invalid ``check_partials`` option stays an
    error on every rank, so ranks do not diverge. OpenMDAO's derivative mode
    warning compares row counts, which do not measure cost here: geometry rows
    never reach SU2 and a gradient takes one adjoint per functional.
    """
    from openmdao.utils.om_warnings import DerivativesWarning, OMInvalidCheckDerivativesOptionsWarning

    warnings.simplefilter("once" if comm is None or comm.rank == 0 else "ignore")
    warnings.filterwarnings("error", category=OMInvalidCheckDerivativesOptionsWarning)
    warnings.filterwarnings("ignore", message="Inefficient choice of derivative mode", category=DerivativesWarning)


class _Tee:
    """A text stream writing to several streams; ``fileno`` is the first's."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def fileno(self):
        return self.streams[0].fileno()

    def isatty(self):
        return self.streams[0].isatty()

    def writable(self):
        return True

    @property
    def encoding(self):
        return getattr(self.streams[0], "encoding", "utf-8")


def flush_c_stdout():
    """Flush C stdio so a header line follows the previous solve's output."""
    try:
        ctypes.CDLL(None).fflush(None)
    except OSError, AttributeError:
        pass


class SolverConsole:
    """Route SU2 stdout to the run's logs; keep Python output on the terminal."""

    def __init__(self, comm, logdir=None, quiet=True, solver_stdout="log", **_ignored):
        self.comm = comm
        # quiet=False leaves rank 0's SU2 output on the terminal (diagnosis only).
        self.quiet = bool(quiet)
        self.logdir = logdir or os.path.join(REPO, "logs")
        self.solver_stdout = solver_stdout
        self.terminal = None
        self._raw_terminal = None
        self._progress = None
        self._saved_fd = None
        self._saved_stdout = None
        self._fh = None
        self._solve_start = None
        self._solve_origin = None
        self._rotations = 0

    @property
    def rank(self):
        return 0 if self.comm is None else self.comm.rank

    @property
    def last_output(self):
        return os.path.join(self.logdir, "solver_last.out")

    @property
    def solver_log(self):
        return os.path.join(self.logdir, "solver.log")

    @property
    def progress_log(self):
        return os.path.join(self.logdir, "progress.log")

    def truncate_last_output(self):
        if self.rank == 0 and self.solver_stdout == "discard" and self.quiet and self._saved_fd is not None:
            flush_c_stdout()
            os.ftruncate(1, 0)
            os.lseek(1, 0, os.SEEK_SET)

    @property
    def _logging(self):
        return self.rank == 0 and self._saved_fd is not None and self.quiet and self.solver_stdout == "log"

    def solver_note(self, line):
        """Write ``line`` into the solver output, between two solves."""
        if self.rank != 0 or self._saved_fd is None or not self.quiet:
            return
        flush_c_stdout()
        os.write(1, f"{line}\n".encode())

    def solve_started(self, header):
        """Write a solve's header line; the solve's output follows it."""
        if self._logging:
            flush_c_stdout()
            if os.fstat(1).st_size > ROTATE_BYTES:
                self._rotate()
        self._solve_origin = os.fstat(1).st_size if self._logging else None
        self.solver_note(header)
        self._solve_start = os.fstat(1).st_size if self._logging else None

    def solve_finished(self, ok, archive=None):
        """Close a solve's output; return the ``SHOWN_ONCE`` warnings it printed.

        ``archive`` is a path that receives the whole solve's output as one
        gzip member (``<archive>.gz``). A successful solve then keeps only its
        last ``KEEP_LINES`` lines in ``solver.log``; a failed one keeps all.
        """
        start, self._solve_start = self._solve_start, None
        origin, self._solve_origin = self._solve_origin, None
        if not self._logging or start is None:
            return []
        flush_c_stdout()
        found = find_warnings(self.solver_log, start)
        if archive is not None:
            os.makedirs(os.path.dirname(archive), exist_ok=True)
            with open(self.solver_log, "rb") as source, gzip.open(f"{archive}.gz", "ab") as target:
                source.seek(origin if origin is not None else start)
                shutil.copyfileobj(source, target)
        if not ok:
            return found
        with open(self.solver_log, "rb") as stream:
            stream.seek(start)
            tail = deque(stream, maxlen=KEEP_LINES)
        os.ftruncate(1, start)
        if tail:
            os.write(1, b"".join(tail))
        return found

    def _rotate(self):
        """Gzip ``solver.log`` to ``solver.<NNN>.log.gz`` and open a new one."""
        self._rotations += 1
        stem = os.path.join(self.logdir, f"solver.{self._rotations:03d}.log")
        os.rename(self.solver_log, stem)
        fh = open(self.solver_log, "a")
        os.dup2(fh.fileno(), 1)
        self._fh.close()
        self._fh = fh
        # Append: a resumed run restarts the count and must not overwrite.
        with open(stem, "rb") as source, gzip.open(f"{stem}.gz", "ab") as target:
            shutil.copyfileobj(source, target)
        os.remove(stem)

    @contextmanager
    def solver_output(self):
        """Send Python's ``print`` to the solver output (library text such as prefoil's)."""
        if self.rank != 0 or self._saved_fd is None or not self.quiet:
            yield
            return
        saved = sys.stdout
        saved.flush()
        stream = open(1, "w", closefd=False)
        sys.stdout = stream
        try:
            yield
        finally:
            stream.flush()
            sys.stdout = saved

    def __enter__(self):
        os.makedirs(self.logdir, exist_ok=True)
        sys.stdout.flush()
        self._saved_fd = os.dup(1)
        if self.rank == 0:
            path = self.solver_log if self.solver_stdout == "log" else self.last_output
            self._fh = open(path, "a" if self.solver_stdout == "log" else "w")
            self._raw_terminal = os.fdopen(os.dup(self._saved_fd), "w")
            self._progress = open(self.progress_log, "a")
            self.terminal = _Tee(self._raw_terminal, self._progress)
            self._saved_stdout = sys.stdout
            sys.stdout = self.terminal
        else:
            self._fh = open(os.devnull, "w")
        if self.quiet or self.rank != 0:
            os.dup2(self._fh.fileno(), 1)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # A gate that printed its own report (GateError.reported) needs no
        # traceback; its report already says what went wrong. Any other
        # traceback goes to the solver output (logs/solver.log on rank 0),
        # never to the terminal; the task prints its failure line.
        reported = getattr(exc_val, "reported", False)
        if exc_type is not None and not reported:
            import traceback

            flush_c_stdout()
            text = "".join(traceback.format_exception(exc_type, exc_val, exc_tb))
            if self.quiet or self.rank != 0:
                os.write(1, text.encode())
            else:
                print(text, file=sys.stderr, end="")
            try:
                exc_val.traceback_logged = True
            except AttributeError:
                pass
        if self._saved_stdout is not None:
            self.terminal.flush()
            sys.stdout = self._saved_stdout
        else:
            sys.stdout.flush()
        flush_c_stdout()
        os.dup2(self._saved_fd, 1)
        os.close(self._saved_fd)
        self._saved_fd = None
        self._fh.close()
        if self._progress is not None:
            self._progress.close()
            self._raw_terminal.close()
        self.terminal = None
        return False


#: Directory of the per-point files under a run root.
POINTS = os.path.join("logs", "points")


def points_dir(run_root):
    """``<run_root>/logs/points``."""
    return os.path.join(run_root, POINTS)


def _stem(point_id):
    return str(point_id).replace(os.sep, "_")


def point_solver_log(run_root, point_id):
    """The raw SU2 stdout of one point, before it is gzipped to ``<point>.solver.log.gz``."""
    return os.path.join(points_dir(run_root), f"{_stem(point_id)}.solver.log")


def _report_once(owner, exc):
    """Name a logging failure on stderr, once per owner; never raise."""
    if getattr(owner, "_failed", False):
        return
    owner._failed = True
    try:
        print(f"[points] logging disabled for {owner.label}: {exc}", file=sys.stderr, flush=True)
    except OSError:
        pass


class _Redirect:
    """Failure state of ``redirect_stdout_fd``: reported once per process."""

    label = "the point solver log"
    _failed = False


class PointSink:
    """Append-only JSON-lines writer of one point, owned by the point root.

    Each record is flushed and ``os.fsync``-ed before ``write`` returns, so a
    reader on another rank sees it once the writer reaches its next
    collective. A write error is reported once on stderr and the sink goes
    quiet: the solve and its collectives are never affected.
    """

    def __init__(self, run_root, point_id, attempt):
        self.point = point_id
        self.attempt = attempt
        self.label = f"point {point_id}"
        self.path = os.path.join(points_dir(run_root), f"{_stem(point_id)}.jsonl")
        self._stream = None
        self._failed = False

    def write(self, record):
        """Append ``record`` with the sink's ``attempt`` and ``point``; never raises."""
        if self._failed:
            return
        try:
            if self._stream is None:
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
                self._stream = open(self.path, "a", encoding="utf-8")
            line = json.dumps({**record, "attempt": self.attempt, "point": self.point}, allow_nan=True)
            self._stream.write(line + "\n")
            self._stream.flush()
            os.fsync(self._stream.fileno())
        except (OSError, TypeError, ValueError) as exc:
            _report_once(self, exc)

    def close(self):
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


class PointInbox:
    """World rank 0's reader of every ``logs/points/*.jsonl`` of one attempt.

    ``drain`` is non-blocking and makes no MPI call. It returns the records
    written since the previous call, files in name order and lines in file
    order.
    """

    def __init__(self, run_root, attempt):
        self.directory = points_dir(run_root)
        self.attempt = attempt
        self._offsets = {}

    def drain(self):
        records = []
        for path in sorted(glob.glob(os.path.join(self.directory, "*.jsonl"))):
            offset = self._offsets.get(path, 0)
            try:
                with open(path, "rb") as stream:
                    stream.seek(offset)
                    data = stream.read()
            except OSError:
                continue
            end = data.rfind(b"\n") + 1
            if not end:
                continue
            self._offsets[path] = offset + end
            for line in data[:end].splitlines():
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if isinstance(record, dict) and record.get("attempt") == self.attempt:
                    records.append(record)
        return records


#: SU2 warnings the console shows once per run; ``solver.log`` keeps every copy.
SHOWN_ONCE = ("SURFACE_PRESSURE_DROP can only be computed for at least 2 surfaces",)


def find_warnings(path, start):
    """The distinct ``SHOWN_ONCE`` lines in ``path`` after byte ``start``, in order of appearance."""
    found = []
    try:
        with open(path, "rb") as stream:
            stream.seek(start)
            text = stream.read().decode(errors="replace")
    except OSError:
        return found
    for line in text.splitlines():
        line = line.strip()
        if any(known in line for known in SHOWN_ONCE) and line not in found:
            found.append(line)
    return found


def compress_log(path):
    """Gzip ``path`` onto ``<path>.gz`` (a gzip member is appended when it exists) and remove it."""
    if not os.path.isfile(path):
        return
    with open(path, "rb") as source, gzip.open(f"{path}.gz", "ab") as target:
        shutil.copyfileobj(source, target)
    os.remove(path)


@contextmanager
def redirect_stdout_fd(path, header=None, found=None):
    """Send file descriptor 1 (where SU2 writes) to ``path`` for the block.

    Every point root does this for each solve, so each point has its own log.
    Descriptor 1 is restored afterwards, ``path`` is gzipped to ``<path>.gz``
    (one gzip member per solve), and the ``SHOWN_ONCE`` warnings the solve
    printed are appended to ``found`` when given. A failure to open or
    redirect is reported once and the block runs unredirected.
    """
    saved = stream = None
    start = 0
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        sys.stdout.flush()
        flush_c_stdout()
        stream = open(path, "ab")
        start = os.fstat(stream.fileno()).st_size
        saved = os.dup(1)
        os.dup2(stream.fileno(), 1)
        if header:
            os.write(1, f"{header}\n".encode())
    except OSError as exc:
        _report_once(_Redirect, exc)
        if saved is not None:
            os.dup2(saved, 1)
            os.close(saved)
            saved = None
    try:
        yield
    finally:
        if saved is not None:
            try:
                sys.stdout.flush()
                flush_c_stdout()
                os.dup2(saved, 1)
                os.close(saved)
            except OSError:
                pass
        if stream is not None:
            stream.close()
            if saved is not None:
                if found is not None:
                    found.extend(w for w in find_warnings(path, start) if w not in found)
                try:
                    compress_log(path)
                except OSError as exc:
                    _report_once(_Redirect, exc)


def _split_solver_log(log_path):
    """Split a solver log into (primal_lines, adjoint_lines).

    Detects SU2's adjoint-solver header to find the boundary. If no adjoint
    marker is found, adjoint_lines is empty.
    """
    if not os.path.isfile(log_path):
        return [], []
    with open(log_path) as f:
        lines = f.readlines()
    split_idx = None
    for i, line in enumerate(lines):
        for marker in _ADJOINT_MARKERS:
            if marker in line:
                split_idx = i
                break
        if split_idx is not None:
            break
    if split_idx is None:
        return lines, []
    return lines[:split_idx], lines[split_idx:]


_ADJOINT_MARKERS = (
    "MATH_PROBLEM= DISCRETE_ADJOINT",
    "Discrete Adjoint",
    "DISCRETE_ADJOINT",
)


# ── Startup banner ──
# The startup banner says what this run is; blocks below it list the
# overrides, points, solver settings and the plan. Rank 0 prints the banner
# once, first, from ``tasks.prepare``. A value wider than its row widens the
# row: nothing is shortened.


#: Width of every banner row, borders included.
WIDTH = 79
#: Room for text between ``| `` and `` |``.
_INNER = WIDTH - 4
#: Column of the right-hand field in a two-field row.
_RIGHT = 38
#: Width of a row label (``Task``, ``Config``, ...).
_LABEL = 8

_TITLE = "mdao-su2   adjoint aerodynamic design: SU2 v8.5 inside OpenMDAO"


def _field(label, value):
    return f"{label:<{_LABEL}}{value}"


def _row(text):
    return f"| {text:<{_INNER}} |"


def _pair(left_label, left, right_label, right):
    """Two labelled fields; the second label starts at column ``_RIGHT``."""
    return _row(_field(left_label, left).ljust(_RIGHT) + _field(right_label, right))


def banner_lines(task, case, config, run, ranks, su2_commit, code_sha, dirty, start):
    """The banner rows; ``dirty`` is True, False or None (unknown).

    ``config`` and ``run`` are paths relative to the case directory.
    """
    rule = "-" * WIDTH
    state = {True: "dirty", False: "clean"}.get(dirty)
    code = f"{str(code_sha)[:7]} ({state})" if state else str(code_sha)[:7]
    return [
        rule,
        _row(""),
        _row(_TITLE),
        _row(""),
        rule,
        _pair("Task", task, "Case", case),
        _row(_field("Config", config)),
        _row(_field("Run", run)),
        _pair("Ranks", ranks, "SU2", f"v8.5 ({str(su2_commit)[:10]})"),
        _pair("Code", code, "Start", start),
        rule,
    ]


def _relative(path, base):
    """``path`` relative to ``base`` when it lies below it, else ``path``."""
    path = os.path.abspath(path)
    return os.path.relpath(path, base) if path.startswith(base + os.sep) else path


def run_banner(cfg, rd, ranks):
    """``banner_lines`` for a configured run in ``rd``; paths are relative to the case directory."""
    from ...solver.option_inventory_v85 import SU2_COMMIT

    sha, dirty = git_head(REPO)
    case_root = os.path.abspath(cfg.case_root)
    source = cfg.source or ""
    config = _relative(source if os.path.isabs(source) else os.path.join(REPO, source), case_root)
    run = _relative(rd.root, case_root)
    start = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return banner_lines(cfg.execution.task, cfg.case.name, config, run, ranks, SU2_COMMIT, sha, dirty, start)


def _override_pair(text):
    """``'a.b=1.5'`` (a ``cfg.overrides`` entry, ``key=repr(value)``) as ``(key, value text)``."""
    key, _, value = text.partition("=")
    try:
        parsed = ast.literal_eval(value)
    except ValueError, SyntaxError:
        return key, value
    if isinstance(parsed, bool):
        return key, "true" if parsed else "false"
    if isinstance(parsed, (str, list, tuple, dict)):
        return key, json.dumps(parsed, default=str)
    return key, repr(parsed)


def _block(title, lines):
    """A titled block preceded by a blank line."""
    return ["", title, *(f"  {line}" for line in lines)]


def setup_blocks(cfg, rd, pairs):
    """The blocks below the banner: overrides, points, solver settings.

    The plan block follows once the model is built (``Plan.block``).
    """
    lines = []
    if cfg.overrides:
        parsed = [_override_pair(item) for item in cfg.overrides]
        width = max(len(key) for key, _ in parsed)
        lines += _block("Overrides (--set)", [f"{key:<{width}} = {value}" for key, value in parsed])
    width = max(len(p.id) for p in cfg.points)
    lines += _block(
        "Points",
        [f"{p.id:<{width}}  M {p.mach:.2f}   alpha0 {p.aoa_init:.2f}   w {p.weight:g}" for p in cfg.points],
    )
    primal, adjoint = cfg.solver_blocks
    rows = [
        (
            "primal",
            f"ITER {primal.iter}   MGLEVEL {primal.mglevel}   floor {primal.conv_residual_minval:g}"
            f"   CFL adapt {'on' if str(primal.cfl_adapt).lower() in ('true', 'yes', 'on', '1') else 'off'}",
        )
    ]
    if cfg.execution.spec.adjoint:
        rows.append(
            ("adjoint", f"ITER {adjoint.iter}   MGLEVEL {adjoint.mglevel}   floor {adjoint.conv_residual_minval:g}")
        )
    used = cfg.execution.spec.adjoint
    for point, (primal_cfg, adjoint_cfg) in zip(cfg.points, pairs):
        names = [primal_cfg, adjoint_cfg] if used else [primal_cfg]
        paths = "   ".join(os.path.relpath(os.path.join(rd.workdir, name), rd.root) for name in names)
        rows.append(("cfg", paths if len(cfg.points) == 1 else f"{point.id}  {paths}"))
    lines += _block("Solver", [f"{label:<8} {text}" for label, text in rows])
    return lines
