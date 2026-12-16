#!/usr/bin/env bash
# Verification lanes. Usage: bash verify.sh [NP] [--lane fast|parallel|solver|all]
#   fast      no solver or MPI: environment, contracts, and shipped-config resolution.
#   parallel  MPI wiring at NP ranks.
#   solver    SU2 solver contracts at NP ranks, mesh baselines, and parallel points
#             (NP >= 4). Derivative verification is run on demand: run/task.py
#             --config <case>/input/configs/fd_*.toml.
# The fast lane needs no solver or MPI; the parallel and solver lanes launch mpirun and SU2.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NP=4
LANE="fast,parallel"

usage() { echo "Usage: bash verify.sh [NP] [--lane fast|parallel|solver|all]"; }
while [ "$#" -gt 0 ]; do
    case "$1" in
        --lane) [ "$#" -ge 2 ] || { usage; exit 2; }; LANE="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *[!0-9]*|'') usage; exit 2 ;;
        *) NP="$1"; shift ;;
    esac
done

FAST=0; PARALLEL=0; SOLVER=0
case "$LANE" in
    fast)     FAST=1 ;;
    parallel) PARALLEL=1 ;;
    solver)   SOLVER=1 ;;
    fast,parallel) FAST=1; PARALLEL=1 ;;
    all)      FAST=1; PARALLEL=1; SOLVER=1 ;;
    *)   usage; exit 2 ;;
esac

step=0
run_step() {
    step=$((step + 1))
    local desc="$1"; shift
    echo "--- Step $step: $desc ---"
    if "$@"; then echo "  PASS"; echo ""; else echo "  FAIL (step $step)"; exit 1; fi
}

# A fully skipped MPI step is indistinguishable from a green one, so any skip fails it.
run_step_no_skips() {
    step=$((step + 1))
    local desc="$1"; shift
    local out rc
    echo "--- Step $step: $desc ---"
    out=$(mktemp)
    set +e; "$@" 2>&1 | tee "$out"; rc=${PIPESTATUS[0]}; set -e
    if [ "$rc" -ne 0 ]; then rm -f "$out"; echo "  FAIL (step $step)"; exit 1; fi
    # [1-9] avoids matching "0 skipped" in the pass banner.
    if grep -qE '[1-9][0-9]* skipped' "$out"; then
        echo "  FAIL (step $step): this step must run with zero skips."
        grep -E '[1-9][0-9]* skipped|^SKIPPED' "$out" | head -20
        rm -f "$out"; exit 1
    fi
    rm -f "$out"; echo "  PASS"; echo ""
}

# State of cases/ as git sees it: status, the content of uncommitted edits and of
# untracked files. Taken before the lanes run, so edits made before the run are
# not blamed on it.
cases_state() {
    git -C "$REPO" status --porcelain cases/
    git -C "$REPO" diff --no-ext-diff HEAD -- cases/ | sha256sum
    git -C "$REPO" ls-files -o --exclude-standard -z cases/ | (cd "$REPO" && xargs -0 -r sha256sum)
}
CASES_BEFORE=$(cases_state)

cases_untouched() {
    local now stray
    now=$(cases_state)
    if [ "$now" != "$CASES_BEFORE" ]; then
        echo "the run changed cases/; before:"; echo "$CASES_BEFORE"; echo "after:"; echo "$now"
        return 1
    fi
    # Gitignored solver output in a case root is invisible to git status.
    stray=$(find "$REPO"/cases/*/ -maxdepth 1 \( \
                -name "*.vtu" -o -name "*.vtk" -o -name "*.csv" -o \
                -name "restart_*.dat" -o -name "solution_*.dat" -o \
                -name "*_out" -o -name "flow.meta" -o -name "forces_breakdown.dat" \) 2>/dev/null)
    if [ -n "$stray" ]; then
        echo "solver output loose in a case root; it belongs in cases/<case>/output/<run_id>/su2_workdir/:"
        echo "$stray"; return 1
    fi
}

echo "=== SU2 MDO verification (lane: $LANE, np=$NP) ==="
echo ""

# ── Fast lane: no solver, no MPI ─────────────────────────────────────
if [ "$FAST" -eq 1 ]; then
    echo "=== Fast lane: contracts and configuration ==="
    echo ""

    run_step "Environment" \
        python "$REPO/tools/check_env.py"

    run_step "Lint and format (ruff)" \
        bash -c "cd '$REPO' && ruff check -q . && ruff format --check -q ."

    run_step "Layer imports" \
        python "$REPO/tools/check_layers.py"

    # plot_diagnostic modules run by node ID when a user's plot fails; they are not routine.
    run_step "Fast tests and pins" \
        python -m pytest "$REPO/tools/tests/fast" \
            -m "not slow and not solver and not plot_diagnostic and not mpi" -q --tb=short

    run_step "Every shipped config resolves" \
        bash -c "find '$REPO/cases' -path '*/input/configs/*.toml' -print0 | sort -z |
                 while IFS= read -r -d '' c; do
                     python '$REPO/run/task.py' --config \"\$c\" --print-config > /dev/null || exit 1
                 done"
fi

# ── Parallel lane: MPI wiring ────────────────────────────────────────
if [ "$PARALLEL" -eq 1 ]; then
    echo "=== Parallel lane: MPI wiring (np=$NP) ==="
    echo ""

    run_step "MPI environment" \
        mpirun -np "$NP" python "$REPO/tools/check_env.py"

    run_step_no_skips "Failure propagation and collectives" \
        mpirun -np "$NP" python -m pytest \
            "$REPO/tools/tests/parallel/test_collectives.py" -m mpi -q --tb=short -rs

    run_step_no_skips "Model structure and surface partition" \
        mpirun -np "$NP" python -m pytest \
            "$REPO/tools/tests/solver/test_solver_model_structure.py::TestModelStructure" -m solver -q --tb=short -rs

    run_step "Run left cases/ untouched" cases_untouched
fi

# ── Solver lane: SU2 solver contracts ────────────────────────────────
# Each test runs once, at the rank count its contract or tolerance belongs to.
if [ "$SOLVER" -eq 1 ]; then
    echo "=== Solver lane: SU2 solver contracts (np=$NP) ==="
    echo ""

    # At np>1 a skip means a contract went unchecked; at np=1 the
    # serial-vs-parallel comparison has nothing to compare and skips.
    contracts_step=run_step
    [ "$NP" -gt 1 ] && contracts_step=run_step_no_skips
    $contracts_step "Solver contracts: primal, adjoint, components, geometry chain (np=$NP)" \
        mpirun -np "$NP" python -m pytest "$REPO/tools/tests/solver/" \
            -m "solver and not slow" -q --tb=short -rs --durations=0

    if [ "$NP" -ge 4 ]; then
        run_step_no_skips "Parallel points equal sequential (np=$NP)" \
            mpirun -np "$NP" python -m pytest \
                "$REPO/tools/tests/solver/test_solver_multipoint.py::TestParallelEqualsSequential" \
                -m slow -q --tb=short -rs --durations=0
    fi

    run_step "Solver run left cases/ untouched" cases_untouched
fi

echo "==========================================="
echo "  PASSED (lane: $LANE, np=$NP)"
echo "==========================================="
