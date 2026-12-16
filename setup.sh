#!/usr/bin/env bash
# One-time environment setup. Default: --with-python only; native builds opt-in.
set -euo pipefail

# The environment this script was started with, unchanged. The activation gate
# at the end replays it, so it sees exactly what a new terminal sees.
mapfile -d '' -t _ORIG_ENV < <(env -0)

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "$REPO/tools/shell/env_common.sh"
source "$REPO/tools/shell/preflight.sh"

# Started from a terminal with an active venv (e.g. after `source activate.sh`):
# its python3.14 would come first on PATH and build the new venv from it.
if [ -n "${VIRTUAL_ENV:-}" ]; then
    _p=""
    while IFS= read -r -d: _e; do
        [ "$_e" = "$VIRTUAL_ENV/bin" ] || _p="${_p:+$_p:}$_e"
    done < <(printf '%s:' "$PATH")
    export PATH="$_p"
    unset VIRTUAL_ENV _p _e
fi

# Precedence: --cli > environment > .env_local > derived from SHAPEOPT_ROOT.
_PATH_VARS=(SHAPEOPT_ROOT VENV_DIR OPENMPI_PREFIX SU2_PREFIX SU2_SRC SU2_HOME IPOPT_PREFIX USER_PACKAGES_DIR FEATURE_REPOS_ROOT SU2LIVE_ROOT SU2PLOT_ROOT AIRFOILMESH_ROOT)
declare -A PATH_SRC=()
for _v in "${_PATH_VARS[@]}"; do
    [ -n "${!_v+x}" ] && PATH_SRC[$_v]="env"
done

WITH_OPENMPI=0; WITH_SU2=0; WITH_IPOPT=0; WITH_PYTHON=1
WITH_MDOLAB_CHECKOUTS=0
SELECT_ALL=0
declare -A COMPONENT_CHOICE=()
FORCE_OPENMPI=0; FORCE_SU2=0; FORCE_IPOPT=0; FORCE_PYTHON=0
RECREATE_VENV=0
_DRY_RUN=0
SKIP_VERIFY=0
BINDINGS_ONLY=0
JOBS=1
_ROOT_EXPLICIT=0
# Precedence: --python > environment > .env_local > python3.14 (set after .env_local).
PYTHON_EXE="${PYTHON_EXE:-}"
OPENMPI_VERSION="${OPENMPI_VERSION:-5.0.10}"
SU2_REF="${SU2_REF:-v8.5.0}"
# v0.1.2 release commit; use the immutable revision even if a remote tag moves.
SU2LIVE_REF="4e0537cb1020b85cb52acf5a845a578d11d9d0e7"
SU2LIVE_EDITABLE=0
# v0.1.2 VTU/VTP I/O commit; the immutable revision protects the parent pin.
SU2PLOT_REF="136700835764b52bc38e6183cd8ad6f628b2af45"
SU2PLOT_EDITABLE=0
# v0.1.0 release commit; keep the parent on the verified immutable revision.
AIRFOILMESH_REF="736833001e89cddd58d7f4c2bb35cfca5b6d6fe5"
AIRFOILMESH_EDITABLE=0
# MDO Lab source releases required before airfoilmesh resolves prefoil.
PYSPLINE_REF="v1.5.4"
PREFOIL_REF="v2.0.2"
# Python packages pinned to the versions the verification lanes passed with
# (2026-10-03). OpenMDAO's finite-difference order and relevance, which the
# progress console's FD plan follows, were measured on 3.45.0.
NUMPY_PIN="numpy==2.5.2"
CORE_PINS=("$NUMPY_PIN" "scipy==1.18.1" "matplotlib==3.11.1" "pytest==9.1.1" "ruff==0.17.6")
OPENMDAO_PIN="openmdao==3.45.0"
MPHYS_PIN="mphys==2.0.0"
GMSH_PIN="gmsh==4.15.2"
PETSC_VERSION="3.25.4"
VERBOSE=0
YES=0

usage() {
    cat <<'EOF'
setup.sh [OPTIONS]

COMPONENTS (default: Python only)
  --all                                Open MPI, Python stack and SU2; excludes IPOPT
  --without-openmpi|python|su2         remove a component from --all (any order)
  --with-ipopt                         explicit IPOPT opt-in
  --with-mdolab-checkouts              clone the pinned MDOLab and MPhys sources into feature-repos
  --with-openmpi|python|su2            compatibility aliases to add a component

REBUILD
  --force[-<component>]                rebuild in place
  --recreate-venv                      [DESTRUCTIVE]
  --yes

PATHS/VERSIONS
  --root DIR [checkout parent]         --venv DIR      --python EXE [saved, else python3.14]
  --su2live-root DIR                  local su2live checkout for editable install
  --su2live-editable                  install the local checkout instead of the release
  --su2plot-root DIR                  local su2plot checkout for editable install
  --su2plot-editable                  install the local checkout instead of the release
  --airfoilmesh-root DIR              local airfoilmesh checkout for editable install
  --airfoilmesh-editable              install the local checkout instead of the release
  --su2-ref REF [v8.5.0]              --openmpi-version V [5.0.10]

TUNING
  --jobs N [1]                         parallel compile jobs for Open MPI, SU2 and IPOPT; at most nproc

OUTPUT
  --dry-run   --skip-verify   -q/-v   -h
  --bindings-only                     install/check MPI bindings, then stop
EOF
    exit "${1:-0}"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --with-openmpi)   COMPONENT_CHOICE[openmpi]=1 ;;
        --with-su2)       COMPONENT_CHOICE[su2]=1 ;;
        --with-ipopt)     COMPONENT_CHOICE[ipopt]=1 ;;
        --with-mdolab-checkouts) WITH_MDOLAB_CHECKOUTS=1 ;;
        --with-python)    COMPONENT_CHOICE[python]=1 ;;
        --without-openmpi|--no-openmpi) COMPONENT_CHOICE[openmpi]=0 ;;
        --without-su2|--no-su2) COMPONENT_CHOICE[su2]=0 ;;
        --without-python|--no-python) COMPONENT_CHOICE[python]=0 ;;
        --no-ipopt)       COMPONENT_CHOICE[ipopt]=0 ;;
        --all)            SELECT_ALL=1 ;;
        --force)          FORCE_OPENMPI=1; FORCE_SU2=1; FORCE_IPOPT=1; FORCE_PYTHON=1 ;;
        --force-openmpi)  FORCE_OPENMPI=1; COMPONENT_CHOICE[openmpi]=1 ;;
        --force-su2)      FORCE_SU2=1; COMPONENT_CHOICE[su2]=1 ;;
        --force-ipopt)    FORCE_IPOPT=1; COMPONENT_CHOICE[ipopt]=1 ;;
        --force-python)   FORCE_PYTHON=1; COMPONENT_CHOICE[python]=1 ;;
        --recreate-venv)  RECREATE_VENV=1 ;;
        --yes)            YES=1 ;;
        --root)           shift; SHAPEOPT_ROOT="$1"; PATH_SRC[SHAPEOPT_ROOT]="cli"; _ROOT_EXPLICIT=1 ;;
        --venv)           shift; VENV_DIR="$1"; PATH_SRC[VENV_DIR]="cli" ;;
        --python)         shift; PYTHON_EXE="$1" ;;
        --su2live-root)    shift; SU2LIVE_ROOT="$1"; PATH_SRC[SU2LIVE_ROOT]="cli" ;;
        --su2live-editable) SU2LIVE_EDITABLE=1 ;;
        --su2plot-root)    shift; SU2PLOT_ROOT="$1"; PATH_SRC[SU2PLOT_ROOT]="cli" ;;
        --su2plot-editable) SU2PLOT_EDITABLE=1 ;;
        --airfoilmesh-root) shift; AIRFOILMESH_ROOT="$1"; PATH_SRC[AIRFOILMESH_ROOT]="cli" ;;
        --airfoilmesh-editable) AIRFOILMESH_EDITABLE=1 ;;
        --su2-ref)        shift; SU2_REF="$1" ;;
        --openmpi-version) shift; OPENMPI_VERSION="$1" ;;
        --jobs)           shift; JOBS="${1:-}" ;;
        --dry-run)        _DRY_RUN=1 ;;
        --skip-verify)    SKIP_VERIFY=1 ;;
        --bindings-only) BINDINGS_ONLY=1 ;;
        -v)               VERBOSE=1 ;;
        -q)               VERBOSE=0 ;;
        -h|--help)        usage 0 ;;
        *)                echo "Unknown option: $1"; usage 1 ;;
    esac
    shift
done

if [ "$SELECT_ALL" -eq 1 ]; then
    WITH_OPENMPI=1; WITH_PYTHON=1; WITH_SU2=1
fi
for _component in openmpi python su2 ipopt; do
    if [ -n "${COMPONENT_CHOICE[$_component]+x}" ]; then
        case "$_component" in
            openmpi) WITH_OPENMPI=${COMPONENT_CHOICE[$_component]} ;;
            python) WITH_PYTHON=${COMPONENT_CHOICE[$_component]} ;;
            su2) WITH_SU2=${COMPONENT_CHOICE[$_component]} ;;
            ipopt) WITH_IPOPT=${COMPONENT_CHOICE[$_component]} ;;
        esac
    fi
done
[ "$BINDINGS_ONLY" -eq 0 ] || [ "$WITH_PYTHON" -eq 1 ] \
    || die "--bindings-only requires Python; remove --without-python."

export _DRY_RUN

# Compile parallelism: serial unless --jobs asks for more, never above nproc.
if ! [[ "$JOBS" =~ ^[0-9]+$ ]] || [ "$JOBS" -lt 1 ]; then
    warn "--jobs must be a positive integer; using 1"
    JOBS=1
fi
_NPROC="$(nproc 2>/dev/null || echo 1)"
if [ "$JOBS" -gt "$_NPROC" ]; then
    warn "--jobs $JOBS exceeds the $_NPROC available cores; using $_NPROC"
    JOBS=$_NPROC
fi

# Load saved paths; re-passing the same --root must not discard them.
parse_env_file "$REPO/.env_local"
_FILE_ROOT="${ENV_FILE_VALUES[SHAPEOPT_ROOT]:-}"

# A terminal that ran `source activate.sh` exports the .env_local values. They
# are not user overrides: a new --root must still re-derive them. A prefix the
# user exports in a terminal that was never activated stays an override.
if [ "${MDAO_SU2_ACTIVATED_REPO:-}" = "$REPO" ]; then
    for _v in "${_PATH_VARS[@]}"; do
        if [ "${PATH_SRC[$_v]:-}" = "env" ] && [ -n "${ENV_FILE_VALUES[$_v]+x}" ] \
                && [ "${!_v}" = "${ENV_FILE_VALUES[$_v]}" ]; then
            unset "PATH_SRC[$_v]"
        fi
    done
fi

load_env_file "$REPO/.env_local"

for _v in "${_PATH_VARS[@]}"; do
    [ -n "${!_v+x}" ] && [ -z "${PATH_SRC[$_v]:-}" ] && PATH_SRC[$_v]=".env_local"
done

# --root with a new root: clear .env_local-sourced paths so they re-derive.
if [ "$_ROOT_EXPLICIT" -eq 1 ] && [ "$SHAPEOPT_ROOT" != "$_FILE_ROOT" ]; then
    for _v in VENV_DIR OPENMPI_PREFIX SU2_PREFIX SU2_SRC SU2_HOME IPOPT_PREFIX USER_PACKAGES_DIR FEATURE_REPOS_ROOT SU2LIVE_ROOT SU2PLOT_ROOT AIRFOILMESH_ROOT; do
        case "${PATH_SRC[$_v]:-}" in
            cli|env) ;;
            *)       unset "$_v" 2>/dev/null || true; unset "PATH_SRC[$_v]" 2>/dev/null || true ;;
        esac
    done
fi

# ── Resolve paths ──
: "${SHAPEOPT_ROOT:=$(cd "$REPO/.." && pwd)}"
: "${VENV_DIR:=$SHAPEOPT_ROOT/venvs/mdo}"
: "${OPENMPI_PREFIX:=$SHAPEOPT_ROOT/openmpi}"
: "${SU2_PREFIX:=$SHAPEOPT_ROOT/SU2v8.5/Binaries}"
: "${SU2_SRC:=$SHAPEOPT_ROOT/SU2v8.5/SU2}"
: "${SU2_HOME:=$SU2_PREFIX}"
: "${IPOPT_PREFIX:=$SHAPEOPT_ROOT/coin-or/Optimise}"
: "${USER_PACKAGES_DIR:=$SHAPEOPT_ROOT/User_Packages}"
: "${FEATURE_REPOS_ROOT:=$SHAPEOPT_ROOT/feature-repos}"
: "${SU2LIVE_ROOT:=$FEATURE_REPOS_ROOT/su2live}"
: "${SU2PLOT_ROOT:=$FEATURE_REPOS_ROOT/su2plot}"
: "${AIRFOILMESH_ROOT:=$FEATURE_REPOS_ROOT/airfoilmesh}"
: "${PYTHON_EXE:=python3.14}"
PYTHON_EXE="$(command -v "$PYTHON_EXE" 2>/dev/null || echo "$PYTHON_EXE")"
# A pyenv shim is a script that picks an interpreter per directory; build from,
# and save, the interpreter it resolves to now.
if [[ "$PYTHON_EXE" == */shims/* ]] && command -v pyenv &>/dev/null; then
    _real="$(pyenv which "$(basename "$PYTHON_EXE")" 2>/dev/null || true)"
    [ -n "$_real" ] || die "pyenv shim $PYTHON_EXE resolves to no interpreter here. Select one (pyenv shell/local) or pass --python /path/to/python3.14."
    PYTHON_EXE="$_real"
    unset _real
fi

# Conda is not supported: an active environment puts its own compilers, flags
# and MPI first on PATH, and the native builds would mix them with the system
# toolchain.
if [ -n "${CONDA_PREFIX:-}" ]; then
    die "An active conda environment ($CONDA_PREFIX) is not supported: its compilers, flags and MPI leak into the builds. Run 'conda deactivate' (until no environment is active) and re-run."
fi


for _v in "${_PATH_VARS[@]}"; do
    [ -z "${PATH_SRC[$_v]:-}" ] && PATH_SRC[$_v]="derived"
done

# print_prefixes [TITLE] — resolved prefixes and their provenance.
print_prefixes() {
    [ -n "${1:-}" ] && echo "  --- $1 ---"
    local v
    for v in SHAPEOPT_ROOT VENV_DIR OPENMPI_PREFIX SU2_PREFIX IPOPT_PREFIX; do
        printf "  %-16s %s  (%s)\n" "$v:" "${!v}" "${PATH_SRC[$v]:-derived}"
    done
}

# ── Library search path ──
# Every program this script starts (wget, git, compilers, pip builds) loads
# libraries through LD_LIBRARY_PATH; drop entries that replace system libraries
# or add another MPI. The project's own prefixes are added back below.
filter_ld_library_path "$SHAPEOPT_ROOT" "$OPENMPI_PREFIX" "$IPOPT_PREFIX" "$SU2_PREFIX"
_ld_dropped=${#LD_LIBRARY_PATH_DROPPED[@]}
# Another application's PYTHONPATH (e.g. a Python 2.7 site-packages) comes before
# the venv's site-packages and replaces its setuptools, numpy or mpi4py. This
# run uses none of it; activate.sh sets the entries the project needs.
filter_python_path
_py_dropped=$PYTHON_PATH_DROPPED
unset LD_LIBRARY_PATH_DROPPED PYTHON_PATH_DROPPED

echo "=== SU2 MDO Environment Setup ==="
echo "  Repo:            $REPO"
echo "  Python:          $PYTHON_EXE"
print_prefixes
echo "  Components:      python=$(( WITH_PYTHON )) openmpi=$(( WITH_OPENMPI )) su2=$(( WITH_SU2 )) ipopt=$(( WITH_IPOPT ))"
echo "  Source checkouts: mdolab=$WITH_MDOLAB_CHECKOUTS"
echo "  Jobs:            $JOBS of $_NPROC cores (--jobs N)"
echo "  Dry-run:         $(( _DRY_RUN ))"
[ "$_py_dropped" -eq 0 ] || \
echo "  PYTHONPATH:      previous Python paths removed for this run; the venv is used alone"
[ "$_ld_dropped" -eq 0 ] || \
echo "  LD_LIBRARY_PATH: inherited entries removed ($_ld_dropped: another MPI or replaced system libraries)"
echo ""

# ── Preflight ──
echo "=== Preflight checks ==="
preflight_base
[ "$WITH_PYTHON" -eq 0 ] && [ "$WITH_SU2" -eq 0 ] || preflight_python
[ "$WITH_SU2" -eq 1 ] && preflight_su2
[ "$WITH_IPOPT" -eq 1 ] && preflight_ipopt
# Omitted dependencies must already exist; report them with the other missing
# requirements before any component starts.
if [ "$WITH_OPENMPI" -eq 0 ] && { [ "$WITH_PYTHON" -eq 1 ] || [ "$WITH_SU2" -eq 1 ]; }; then
    _ALL_DEPS+=("Open MPI $OPENMPI_VERSION at $OPENMPI_PREFIX")
    if ! preflight_existing_openmpi; then
        _MISSING_TOOLS+=("Open MPI $OPENMPI_VERSION at $OPENMPI_PREFIX")
        _MISSING_ADVICE+=("Run bash setup.sh --all without --without-openmpi, or export OPENMPI_PREFIX=/path/to/openmpi.")
    fi
fi
if [ "$WITH_SU2" -eq 1 ] && [ "$WITH_PYTHON" -eq 0 ]; then
    _ALL_DEPS+=("existing venv with mpi4py at $VENV_DIR")
    if [ ! -x "$VENV_DIR/bin/python" ] || ! "$VENV_DIR/bin/python" -c 'import mpi4py' 2>/dev/null; then
        _MISSING_TOOLS+=("existing venv with mpi4py at $VENV_DIR")
        _MISSING_ADVICE+=("Run bash setup.sh --all without --without-python, or pass --venv /path/to/a/compatible/venv.")
    fi
fi
if ! preflight_report; then
    exit 2
fi
# Native builds download Open MPI, SU2 and COIN-OR sources over HTTPS.
if [ "$_DRY_RUN" -eq 0 ] && [ $(( WITH_OPENMPI + WITH_SU2 + WITH_IPOPT + WITH_MDOLAB_CHECKOUTS )) -gt 0 ]; then
    check_https "https://github.com" || die "HTTPS certificate verification fails; see above."
fi


# logs/ must exist before any component block.
mkdir -p "$SHAPEOPT_ROOT/logs"
# Advisory only.
check_disk_gb 12 "$SHAPEOPT_ROOT" || true
echo "  All prerequisites found."
echo ""

# persist_env — write .env_local.
persist_env() {
    [ "$_DRY_RUN" -eq 0 ] || return 0
    local resolved_python
    resolved_python="$(readlink -f "$(command -v "$PYTHON_EXE" 2>/dev/null || echo "$PYTHON_EXE")")"
    write_env_file "$REPO/.env_local" \
        "SHAPEOPT_ROOT=\"$SHAPEOPT_ROOT\"" \
        "PYTHON_EXE=\"$resolved_python\"" \
        "VENV_DIR=\"$VENV_DIR\"" \
        "USER_PACKAGES_DIR=\"$USER_PACKAGES_DIR\"" \
        "FEATURE_REPOS_ROOT=\"$FEATURE_REPOS_ROOT\"" \
        "SU2LIVE_ROOT=\"$SU2LIVE_ROOT\"" \
        "SU2PLOT_ROOT=\"$SU2PLOT_ROOT\"" \
        "AIRFOILMESH_ROOT=\"$AIRFOILMESH_ROOT\"" \
        "OPENMPI_PREFIX=\"$OPENMPI_PREFIX\"" \
        "OPENMPI_VERSION=\"$OPENMPI_VERSION\"" \
        "SU2_PREFIX=\"$SU2_PREFIX\"" \
        "SU2_SRC=\"$SU2_SRC\"" \
        "SU2_HOME=\"$SU2_HOME\"" \
        "SU2_REF=\"$SU2_REF\"" \
        "IPOPT_PREFIX=\"$IPOPT_PREFIX\"" \
        "SETUP_TIMESTAMP=\"$(date -Iseconds)\"" \
        "SETUP_REVISION=\"$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)\""
    echo "  Saved paths to $REPO/.env_local"
}

# Every install goes through the venv's own interpreter, never a `pip` or
# `python3` found on PATH or defined as an alias.
VENV_PY="$VENV_DIR/bin/python"
PIP=("$VENV_PY" -m pip)
# Progress bars only add noise to the step logs; -v keeps them.
[ "$VERBOSE" = "1" ] || export PIP_PROGRESS_BAR=off
PIP_PLANNED=15
if [ "$BINDINGS_ONLY" -eq 1 ]; then
    PIP_PLANNED=4
elif [ "$WITH_PYTHON" -eq 1 ] && [ "$WITH_IPOPT" -eq 1 ]; then
    PIP_PLANNED=16
fi
# A dry run builds nothing, so its build summaries name the planned prefix.
INSTALLED_AT="installed at"
[ "$_DRY_RUN" -eq 0 ] || INSTALLED_AT="to be installed at"

PIP_DONE=0
pip_progress() {
    local status="$2"
    if [ "$_DRY_RUN" -eq 1 ] && [ "$status" = complete ]; then status=planned; fi
    PIP_DONE=$((PIP_DONE + 1))
    printf '  Python packages: %3d%% (%d/%d) %s — %s\n' \
        "$((100 * PIP_DONE / PIP_PLANNED))" "$PIP_DONE" "$PIP_PLANNED" "$1" "$status"
}
pip_install() {
    local label="$1" log="$2"; shift 2
    quiet "$SHAPEOPT_ROOT/logs/$log.log" run "${PIP[@]}" install "$@"
    pip_progress "$label" complete
}

# venv_has PKG — is PKG importable by the venv interpreter?
venv_has() {
    [ -x "$VENV_DIR/bin/python" ] || return 1
    "$VENV_DIR/bin/python" -c "import $1" 2>/dev/null
}


# Each predicate sets <COMPONENT>_SKIP_REASON for diagnostics.

openmpi_installed() {
    _OPENMPI_SKIP_REASON=""
    local libdir=""
    local d
    for d in "$OPENMPI_PREFIX/lib" "$OPENMPI_PREFIX/lib64"; do
        if ls "$d"/libmpi.so* &>/dev/null; then libdir="$d"; break; fi
    done
    local f
    for f in mpirun mpicc mpicxx ompi_info; do
        if [ ! -x "$OPENMPI_PREFIX/bin/$f" ]; then
            _OPENMPI_SKIP_REASON="$f not executable in $OPENMPI_PREFIX/bin"
            return 1
        fi
    done
    if [ -z "$libdir" ]; then
        _OPENMPI_SKIP_REASON="libmpi.so not found in $OPENMPI_PREFIX/{lib,lib64}"
        return 1
    fi
    if [ ! -f "$OPENMPI_PREFIX/include/mpi.h" ]; then
        _OPENMPI_SKIP_REASON="mpi.h not found in $OPENMPI_PREFIX/include"
        return 1
    fi
    # Version probe; both tools need libmpi on the loader path.
    local found
    found=$(LD_LIBRARY_PATH="$libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
            "$OPENMPI_PREFIX/bin/ompi_info" --parsable 2>/dev/null \
            | sed -n 's/^ompi:version:full://p' | head -1)
    if [ -z "$found" ]; then
        found=$(LD_LIBRARY_PATH="$libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
                "$OPENMPI_PREFIX/bin/mpirun" --version 2>/dev/null \
                | sed -n '1s/.*) \([0-9][0-9.]*\).*/\1/p')
    fi
    if [ -z "$found" ]; then
        _OPENMPI_SKIP_REASON="neither ompi_info nor mpirun could report a version (broken install)"
        return 1
    fi
    if [ "$found" != "$OPENMPI_VERSION" ]; then
        _OPENMPI_SKIP_REASON="version mismatch: found $found, wanted $OPENMPI_VERSION"
        return 1
    fi
    _OPENMPI_FOUND_VERSION="$found"
    _OPENMPI_LIBDIR="$libdir"
    return 0
}

su2_python_abi() {
    [ -x "$VENV_DIR/bin/python" ] || return 0
    "$VENV_DIR/bin/python" -c 'import sysconfig; print(sysconfig.get_config_var("SOABI"))' 2>/dev/null || true
}

su2_installed() {
    _SU2_SKIP_REASON=""
    local f
    for f in bin/SU2_CFD bin/SU2_CFD_AD bin/SU2_DOT_AD \
             bin/_pysu2.so bin/_pysu2ad.so bin/pysu2ad.py; do
        if [ ! -e "$SU2_PREFIX/$f" ]; then
            _SU2_SKIP_REASON="missing $f"
            return 1
        fi
    done
    return 0
}

ipopt_installed() {
    _IPOPT_SKIP_REASON=""
    local f
    for f in lib/libipopt.so lib/pkgconfig/ipopt.pc bin/ipopt; do
        if [ ! -e "$IPOPT_PREFIX/$f" ]; then
            _IPOPT_SKIP_REASON="missing $f"
            return 1
        fi
    done

    if ! ls "$IPOPT_PREFIX/lib"/libcoinmumps.so* &>/dev/null && \
       ! ls "$IPOPT_PREFIX/lib"/libcoinhsl.so* &>/dev/null; then
        _IPOPT_SKIP_REASON="no linear solver (libcoinmumps/libcoinhsl) in $IPOPT_PREFIX/lib"
        return 1
    fi
    return 0
}

# ── Optional MDOLab source checkouts ──

if [ "$WITH_MDOLAB_CHECKOUTS" -eq 1 ]; then
    echo "=== MDOLab and MPhys source checkouts ==="
    run mkdir -p "$FEATURE_REPOS_ROOT"
    for _spec in \
        "pyspline mdolab $PYSPLINE_REF" \
        "pygeo mdolab v1.17.0" \
        "pyoptsparse mdolab v2.16.0" \
        "prefoil mdolab $PREFOIL_REF" \
        "mphys OpenMDAO v2.0.0"; do
        read -r _name _owner _tag <<< "$_spec"
        _checkout="$FEATURE_REPOS_ROOT/$_name"
        _source="https://github.com/$_owner/$_name.git"
        if [ -e "$_checkout" ]; then
            _top="$(git -C "$_checkout" rev-parse --show-toplevel 2>/dev/null || true)"
            [ -n "$_top" ] && [ "$(readlink -f "$_top")" = "$(readlink -f "$_checkout")" ] \
                || die "$_checkout exists but is not its own Git checkout"
            echo "  $_name: existing checkout left untouched ($(git -C "$_checkout" remote get-url origin 2>/dev/null || echo 'no origin'))"
        else
            quiet "$SHAPEOPT_ROOT/logs/mdolab_${_name}.log" git clone --depth 1 --branch "$_tag" "$_source" "$_checkout"
        fi
    done
    echo ""
fi

# ── Open MPI ──

if [ "$WITH_OPENMPI" -eq 1 ]; then
    echo "=== Open MPI ==="
    echo "  OPENMPI_PREFIX:  $OPENMPI_PREFIX  (${PATH_SRC[OPENMPI_PREFIX]:-derived})"
    if openmpi_installed && [ "$FORCE_OPENMPI" -eq 0 ]; then
        echo "  SKIPPED — Open MPI ${_OPENMPI_FOUND_VERSION} verified at $OPENMPI_PREFIX"
    else
        if [ "$FORCE_OPENMPI" -eq 1 ]; then
            echo "  REBUILD — --force-openmpi requested"
        else
            echo "  NOT USABLE — ${_OPENMPI_SKIP_REASON:-unknown}"
            echo "  To adopt an Open MPI $OPENMPI_VERSION that is already on this machine,"
            echo "  re-run with it exported (an explicit prefix survives --root):"
            echo "      export OPENMPI_PREFIX=/path/to/openmpi"
        fi
        echo "  Building Open MPI $OPENMPI_VERSION at $OPENMPI_PREFIX"
        run mkdir -p "$USER_PACKAGES_DIR"
        OMPI_TARBALL="$USER_PACKAGES_DIR/openmpi-${OPENMPI_VERSION}.tar.bz2"
        OMPI_URL="https://download.open-mpi.org/release/open-mpi/v${OPENMPI_VERSION%.*}/openmpi-${OPENMPI_VERSION}.tar.bz2"
        # Reuse a cached tarball only if it is a complete archive.
        if [ -f "$OMPI_TARBALL" ] && tar tjf "$OMPI_TARBALL" &>/dev/null; then
            echo "  Using cached tarball: $OMPI_TARBALL"
        else
            [ -f "$OMPI_TARBALL" ] && echo "  Cached tarball is incomplete — re-downloading."
            echo "  Downloading $OMPI_URL ..."
            # Download to .part; rename only on success.
            if [ "$_DRY_RUN" -eq 0 ]; then
                rm -f "$OMPI_TARBALL" "$OMPI_TARBALL.part"
                if ! wget -q -O "$OMPI_TARBALL.part" "$OMPI_URL" && \
                   ! curl -fsSL -o "$OMPI_TARBALL.part" "$OMPI_URL"; then
                    rm -f "$OMPI_TARBALL.part"
                    die "Failed to download $OMPI_URL"
                fi
                tar tjf "$OMPI_TARBALL.part" &>/dev/null \
                    || { rm -f "$OMPI_TARBALL.part"; die "Downloaded archive is corrupt: $OMPI_URL"; }
                mv -f "$OMPI_TARBALL.part" "$OMPI_TARBALL"
            fi
        fi
        OMPI_BUILD="$USER_PACKAGES_DIR/openmpi-${OPENMPI_VERSION}"
        if [ ! -d "$OMPI_BUILD" ]; then
            run tar xjf "$OMPI_TARBALL" -C "$USER_PACKAGES_DIR"
        fi
        echo "  Configuring..."
        quiet "$SHAPEOPT_ROOT/logs/openmpi_configure.log" run_in "$OMPI_BUILD" ./configure \
            --prefix="$OPENMPI_PREFIX" \
            --with-pmix=internal --with-prrte=internal \
            --with-hwloc=internal --with-libevent=internal
        echo "  Building (jobs=$JOBS)..."
        quiet "$SHAPEOPT_ROOT/logs/openmpi_build.log" run_in "$OMPI_BUILD" make -j"$JOBS"
        echo "  Installing (serial)..."
        quiet "$SHAPEOPT_ROOT/logs/openmpi_install.log" run_in "$OMPI_BUILD" make install
        echo "  Open MPI $OPENMPI_VERSION $INSTALLED_AT $OPENMPI_PREFIX"
    fi
    echo ""
fi

# ── IPOPT ──


if [ "$WITH_IPOPT" -eq 1 ]; then
    echo "=== IPOPT ==="
    echo "  IPOPT_PREFIX:    $IPOPT_PREFIX  (${PATH_SRC[IPOPT_PREFIX]:-derived})"
    if ipopt_installed && [ "$FORCE_IPOPT" -eq 0 ]; then
        echo "  SKIPPED — IPOPT already installed at $IPOPT_PREFIX"
    else
        [ "$FORCE_IPOPT" -eq 1 ] && echo "  REBUILD — --force-ipopt requested" \
                                 || echo "  NOT USABLE — ${_IPOPT_SKIP_REASON:-unknown}"
        echo "  Building IPOPT at $IPOPT_PREFIX"
        run mkdir -p "$SHAPEOPT_ROOT/coin-or"
        COINBREW="$SHAPEOPT_ROOT/coin-or/coinbrew"
        COINBREW_URL="https://raw.githubusercontent.com/coin-or/coinbrew/master/coinbrew"
        # An interrupted or failed download leaves an empty file; fetch again.
        if [ ! -s "$COINBREW" ]; then
            echo "  Downloading $COINBREW_URL ..."
            # Download to .part; rename only on success. Time out instead of hanging.
            if [ "$_DRY_RUN" -eq 0 ]; then
                rm -f "$COINBREW" "$COINBREW.part"
                if ! wget -q --timeout=30 --tries=3 -O "$COINBREW.part" "$COINBREW_URL" && \
                   ! curl -fsSL --connect-timeout 30 --retry 2 -o "$COINBREW.part" "$COINBREW_URL"; then
                    rm -f "$COINBREW.part"
                    die "Failed to download $COINBREW_URL (check network access to raw.githubusercontent.com)"
                fi
                head -c 2 "$COINBREW.part" | grep -q '^#!' \
                    || { rm -f "$COINBREW.part"; die "Downloaded coinbrew is not a script: $COINBREW_URL"; }
                mv -f "$COINBREW.part" "$COINBREW"
            fi
        fi
        run chmod u+x "$COINBREW"
        echo "  Fetching Ipopt..."
        quiet "$SHAPEOPT_ROOT/logs/ipopt_fetch.log" run_in "$SHAPEOPT_ROOT/coin-or" "$COINBREW" fetch Ipopt --no-prompt
        echo "  Building (jobs=$JOBS); full output in $SHAPEOPT_ROOT/logs/ipopt.log ..."
        quiet "$SHAPEOPT_ROOT/logs/ipopt.log" run_in "$SHAPEOPT_ROOT/coin-or" "$COINBREW" build Ipopt \
            --prefix="$IPOPT_PREFIX" --no-prompt -j "$JOBS" --test
        echo "  IPOPT $INSTALLED_AT $IPOPT_PREFIX"
    fi
    echo ""
fi

# ── Export paths ──
export OPENMPI_PREFIX SU2_PREFIX IPOPT_PREFIX
export PATH="$OPENMPI_PREFIX/bin:$SU2_PREFIX/bin:${IPOPT_PREFIX:+$IPOPT_PREFIX/bin:}$PATH"
export LD_LIBRARY_PATH="${_OPENMPI_LIBDIR:-$OPENMPI_PREFIX/lib}${IPOPT_PREFIX:+:$IPOPT_PREFIX/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PKG_CONFIG_PATH="${IPOPT_PREFIX:+$IPOPT_PREFIX/lib/pkgconfig}${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
# SU2 needs mpi.h in both C and C++ include paths.
export CPLUS_INCLUDE_PATH="$OPENMPI_PREFIX/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
export C_INCLUDE_PATH="$OPENMPI_PREFIX/include${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"

# ── Python stack ──

if [ "$WITH_PYTHON" -eq 1 ]; then

    if [ "$_DRY_RUN" -eq 0 ] && ! openmpi_installed; then
        echo ""
        echo "  Unusable OpenMPI at OPENMPI_PREFIX=$OPENMPI_PREFIX (${PATH_SRC[OPENMPI_PREFIX]:-derived})"
        echo "    reason: ${_OPENMPI_SKIP_REASON:-unknown}"
        _root_arg=""
        [ "$_ROOT_EXPLICIT" -eq 1 ] && _root_arg=" --root $SHAPEOPT_ROOT"
        echo "  The Python stack requires a working Open MPI $OPENMPI_VERSION. Either:"
        echo "    - point setup at an existing install (survives --root):"
        echo "        export OPENMPI_PREFIX=/path/to/openmpi"
        echo "        bash setup.sh$_root_arg"
        echo "    - or build it into the root:"
        echo "        bash setup.sh$_root_arg --with-openmpi"
        die "OpenMPI is required for the Python stack."
    fi

    echo "=== Python venv ==="
    echo "  VENV_DIR:        $VENV_DIR  (${PATH_SRC[VENV_DIR]:-derived})"

    if [ "$RECREATE_VENV" -eq 1 ] && [ -d "$VENV_DIR" ]; then
        if [ "$YES" -eq 0 ] && [ "$_DRY_RUN" -eq 0 ]; then
            echo "  --recreate-venv will DELETE $VENV_DIR. Pass --yes to confirm."
            exit 1
        fi
        run rm -rf "$VENV_DIR"
    fi

    if [ -d "$VENV_DIR" ]; then
        # The compiled bindings need the venv to be isolated and on Python 3.14.
        # -I ignores PYTHON* variables, so these test the venv itself.
        _venv_problem=""
        if ! "$VENV_DIR/bin/python" -I -c '' &>/dev/null; then
            _venv_problem="its interpreter does not run (was its base Python removed or upgraded?)"
        elif ! grep -qiE '^[[:space:]]*include-system-site-packages[[:space:]]*=[[:space:]]*false' "$VENV_DIR/pyvenv.cfg" 2>/dev/null; then
            _venv_problem="it includes the system site-packages, which shadow the pinned packages"
        else
            _venv_ver="$("$VENV_DIR/bin/python" -I -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
            [ "$_venv_ver" = "3.14" ] || _venv_problem="it runs Python $_venv_ver, not 3.14"
        fi
        if [ -n "$_venv_problem" ]; then
            _root_arg=""
            [ "$_ROOT_EXPLICIT" -eq 1 ] && _root_arg=" --root $SHAPEOPT_ROOT"
            [ "${PATH_SRC[VENV_DIR]:-}" = "cli" ] && _root_arg+=" --venv $VENV_DIR"
            echo "  The venv at $VENV_DIR cannot be used: $_venv_problem."
            echo "  Recreate it (this deletes $VENV_DIR):"
            echo "      bash setup.sh$_root_arg --recreate-venv --yes"
            die "Unusable venv at $VENV_DIR."
        fi
        echo "  Venv exists — activating."
    else
        run "$PYTHON_EXE" -m venv "$VENV_DIR"
    fi
    if [ "$_DRY_RUN" -eq 0 ]; then
        source "$VENV_DIR/bin/activate"
    fi
    pip_install 'pip, setuptools, wheel' python_bootstrap --no-cache-dir -q --upgrade pip setuptools wheel
    echo "  Python: $("$VENV_PY" --version 2>/dev/null) at $VENV_PY"
    echo ""

    # Build the three MPI bindings with this venv and this Open MPI prefix.
    echo "=== MPI & PETSc Python bindings ==="
    echo "  OPENMPI_PREFIX:  $OPENMPI_PREFIX  (${PATH_SRC[OPENMPI_PREFIX]:-derived})"
    echo "  Interpreter:     $VENV_PY"
    _MPI_LIBDIR="${_OPENMPI_LIBDIR:-$OPENMPI_PREFIX/lib}"
    export PATH="$OPENMPI_PREFIX/bin:$PATH"
    if [ "$_DRY_RUN" -eq 1 ] && [ ! -x "$OPENMPI_PREFIX/bin/mpicc" ]; then
        echo "  [dry-run] mpicc, mpicxx and mpifort come from the planned Open MPI build in $OPENMPI_PREFIX/bin"
    else
        [ -x "$OPENMPI_PREFIX/bin/mpicc" ] || die "No mpicc at $OPENMPI_PREFIX/bin/mpicc"
        [ -x "$OPENMPI_PREFIX/bin/mpicxx" ] || die "No mpicxx at $OPENMPI_PREFIX/bin/mpicxx"
        [ -x "$OPENMPI_PREFIX/bin/mpifort" ] || die "No mpifort at $OPENMPI_PREFIX/bin/mpifort"
        [ "$(command -v mpicc)" = "$OPENMPI_PREFIX/bin/mpicc" ] \
            || die "mpicc does not resolve to $OPENMPI_PREFIX/bin/mpicc"
    fi
    export LD_LIBRARY_PATH="$_MPI_LIBDIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export OPAL_PREFIX="$OPENMPI_PREFIX" PRTE_PREFIX="$OPENMPI_PREFIX"
    export MPICC="$OPENMPI_PREFIX/bin/mpicc"
    export MPICXX="$OPENMPI_PREFIX/bin/mpicxx"
    export MPIFORT="$OPENMPI_PREFIX/bin/mpifort"
    export MPI4PY_BUILD_MPICC="$MPICC"
    unset PETSC_CONFIGURE_OPTIONS
    export CFLAGS="-I$OPENMPI_PREFIX/include"
    export LDFLAGS="-L$_MPI_LIBDIR -Wl,-rpath,$_MPI_LIBDIR"
    unset PETSC_DIR PETSC_ARCH PYTHONHOME

    binding_version() {
        "$VENV_PY" -I -c 'from importlib.metadata import version; import sys; print(version(sys.argv[1]))' "$1" 2>/dev/null || true
    }
    _mpi_ver="$(binding_version mpi4py)"
    _petsc_ver="$(binding_version petsc)"
    _petsc4py_ver="$(binding_version petsc4py)"
    _rebuild_bindings=$FORCE_PYTHON
    if [ "$_DRY_RUN" -eq 0 ] && [ -n "$_mpi_ver$_petsc_ver$_petsc4py_ver" ]; then
        if ! OPENMPI_PREFIX="$OPENMPI_PREFIX" SU2_RUN="$SU2_PREFIX/bin" \
                "$VENV_PY" "$REPO/tools/check_env.py" --abi-only; then
            _rebuild_bindings=1
            echo "  Existing binding ABI is wrong; rebuilding against $OPENMPI_PREFIX."
        fi
    fi
    _force_arg=()
    [ "$_rebuild_bindings" -eq 0 ] || _force_arg=(--force-reinstall)
    if [ "$_mpi_ver" != 4.1.2 ] || [ "$_rebuild_bindings" -eq 1 ]; then
        echo "  Installing mpi4py 4.1.2 from source..."
        pip_install mpi4py mpi4py --no-cache-dir --no-binary=mpi4py "${_force_arg[@]}" "mpi4py==4.1.2"
    else
        echo "  mpi4py $_mpi_ver already installed."
        pip_progress mpi4py skipped
    fi
    _petsc_changed=0
    if [ "$_petsc_ver" != "$PETSC_VERSION" ] || [ "$_rebuild_bindings" -eq 1 ]; then
        _petsc_changed=1
        echo "  Installing PETSc $PETSC_VERSION for $OPENMPI_PREFIX..."
        pip_install PETSc petsc --no-cache-dir "${_force_arg[@]}" "petsc==$PETSC_VERSION"
    else
        echo "  PETSc $_petsc_ver already installed."
        pip_progress PETSc skipped
    fi
    if [ "$_DRY_RUN" -eq 0 ]; then
        export PETSC_DIR="$("$VENV_PY" -I -c 'import petsc; print(petsc.__path__[0])')"
        [ -d "$PETSC_DIR" ] || die "PETSc directory missing: $PETSC_DIR"
    fi
    if [ "$_petsc4py_ver" != "$PETSC_VERSION" ] || [ "$_petsc_changed" -eq 1 ] || [ "$_rebuild_bindings" -eq 1 ]; then
        echo "  Installing petsc4py $PETSC_VERSION..."
        quiet "$SHAPEOPT_ROOT/logs/petsc4py.log" run "${PIP[@]}" install 'cython<3.1' "$NUMPY_PIN"
        _petsc4py_force=()
        [ "$_petsc_changed" -eq 0 ] && [ "$_rebuild_bindings" -eq 0 ] || _petsc4py_force=(--force-reinstall)
        quiet -a "$SHAPEOPT_ROOT/logs/petsc4py.log" run "${PIP[@]}" install --no-cache-dir --no-build-isolation --no-deps "${_petsc4py_force[@]}" "petsc4py==$PETSC_VERSION"
        pip_progress petsc4py complete
    else
        echo "  petsc4py $_petsc4py_ver already installed."
        pip_progress petsc4py skipped
    fi
    if [ "$_DRY_RUN" -eq 0 ]; then
        OPENMPI_PREFIX="$OPENMPI_PREFIX" SU2_RUN="$SU2_PREFIX/bin" \
            "$VENV_PY" "$REPO/tools/check_env.py" --abi-only \
            || die "MPI ABI mismatch after binding installation."
    fi
    echo ""
    # Four-layer mpi4py assertion via the venv interpreter.
    if [ "$_DRY_RUN" -eq 0 ] && venv_has mpi4py; then
        echo "  Verifying mpi4py binding..."
        OPENMPI_VERSION="$OPENMPI_VERSION" SU2_RUN="$SU2_PREFIX/bin" "$VENV_DIR/bin/python" -c "
import sys, os, subprocess, re

# 1. mpi4py.__file__ is under sys.prefix (catches the no-op)
import mpi4py
if not mpi4py.__file__.startswith(sys.prefix):
    print(f'  FAIL: mpi4py at {mpi4py.__file__} is outside venv {sys.prefix}')
    print(f'  This is caused by a foreign PYTHONPATH entry shadowing the venv copy.')
    print(f'  Check: echo \$PYTHONPATH')
    print(f'  Fix: remove entries containing other Python versions from PYTHONPATH,')
    print(f'       then re-run setup.sh --with-python')
    sys.exit(1)
print('  [1/4] mpi4py.__file__ is inside the venv')

# 2. Exact version check, against the version this setup targets
from mpi4py import MPI
want = os.environ['OPENMPI_VERSION']
lib_ver = MPI.Get_library_version()
if want not in lib_ver:
    print(f'  FAIL: mpi4py is linked to {lib_ver.splitlines()[0]}, not Open MPI {want}')
    print('  Re-run setup.sh with the selected venv and Open MPI prefix.')
    sys.exit(1)
print(f'  [2/4] MPI library: {lib_ver.splitlines()[0]}')

# 3. ldd with IPOPT_LIBRARY_PATH cleared resolves inside OPENMPI_PREFIX
mpi_so = os.path.join(os.path.dirname(mpi4py.__file__), 'MPI.cpython*.so')
import glob
mpi_sos = glob.glob(mpi_so)
assert mpi_sos, f'Cannot find MPI.*.so at {mpi_so}'
env = dict(os.environ)
env.pop('IPOPT_LIBRARY_PATH', None)
env.pop('LD_LIBRARY_PATH', None)
ldd_out = subprocess.check_output(['ldd', mpi_sos[0]], env=env, text=True)
ompi_prefix = os.environ['OPENMPI_PREFIX'].rstrip('/') + '/'
libmpi_lines = [l for l in ldd_out.splitlines() if 'libmpi.so' in l and '=>' in l]
assert libmpi_lines, f'ldd shows no libmpi.so link'
resolved = libmpi_lines[0].split('=>')[1].split('(')[0].strip()
assert resolved.startswith(ompi_prefix), (
    f'libmpi.so resolves to {resolved}, not inside {ompi_prefix}')
print(f'  [3/4] libmpi.so RPATH resolves inside \$OPENMPI_PREFIX (no env var needed)')

# 4. mpi4py and _pysu2.so share the same libmpi realpath
su2_run = os.environ.get('SU2_RUN', os.environ.get('SU2_PREFIX', '') + '/bin')
pysu2_so_glob = glob.glob(os.path.join(su2_run, '_pysu2*.so'))
if pysu2_so_glob:
    ldd_su2 = subprocess.check_output(['ldd', pysu2_so_glob[0]], env=env, text=True)
    su2_libmpi = [l for l in ldd_su2.splitlines() if 'libmpi.so' in l and '=>' in l]
    if su2_libmpi:
        su2_resolved = os.path.realpath(su2_libmpi[0].split('=>')[1].split('(')[0].strip())
        mpi4py_resolved = os.path.realpath(resolved)
        assert su2_resolved == mpi4py_resolved, (
            f'ABI mismatch: mpi4py -> {mpi4py_resolved}, _pysu2.so -> {su2_resolved}')
        print(f'  [4/4] mpi4py and _pysu2.so share the same libmpi: {mpi4py_resolved}')
    else:
        print('  [4/4] SKIP — _pysu2.so has no libmpi link to check')
else:
    print('  [4/4] SKIP — _pysu2.so not found (SU2 not installed yet)')

print('  mpi4py binding verified.')
"
    fi
    echo ""

    if [ "$BINDINGS_ONLY" -eq 1 ]; then
        echo "  Binding installation complete for $VENV_DIR."
        exit 0
    fi

    # ── Core scientific stack ──
    echo "=== Core scientific stack ==="
    pip_install 'core scientific stack' python_core --no-cache-dir -q "${CORE_PINS[@]}"
    echo ""

    echo "=== su2live ==="
    if [ "$SU2LIVE_EDITABLE" -eq 1 ]; then
        [ -f "$SU2LIVE_ROOT/pyproject.toml" ] || die "No su2live checkout at $SU2LIVE_ROOT"
        pip_install su2live su2live --no-cache-dir -q -e "$SU2LIVE_ROOT"
    else
        pip_install su2live su2live --no-cache-dir -q \
            "su2live @ git+https://github.com/Vivk06/su2live.git@$SU2LIVE_REF"
    fi
    echo ""

    echo "=== su2plot ==="
    if [ "$SU2PLOT_EDITABLE" -eq 1 ]; then
        [ -f "$SU2PLOT_ROOT/pyproject.toml" ] || die "No su2plot checkout at $SU2PLOT_ROOT"
        pip_install su2plot su2plot --no-cache-dir -q -e "$SU2PLOT_ROOT"
    else
        pip_install su2plot su2plot --no-cache-dir -q \
            "su2plot @ git+https://github.com/Vivk06/su2plot.git@$SU2PLOT_REF"
    fi
    echo ""

    echo "=== Airfoil dependencies ==="
    if venv_has pyspline; then
        echo "  pyspline already installed — skipping."
        pip_progress pyspline skipped
    else
        echo "  pyspline (Fortran source build)..."
        if [ "$_DRY_RUN" -eq 1 ]; then
            echo "  [dry-run] git clone --depth 1 --branch $PYSPLINE_REF https://github.com/mdolab/pyspline.git <tmpdir>"
        else
            PYSPLINE_DIR=$(mktemp -d)
            quiet "$SHAPEOPT_ROOT/logs/pyspline.log" git clone --depth 1 --branch "$PYSPLINE_REF" https://github.com/mdolab/pyspline.git "$PYSPLINE_DIR"
            pushd "$PYSPLINE_DIR" > /dev/null
            cp config/defaults/config.LINUX_GFORTRAN.mk config/config.mk
            sed -i "s|^F2PY = f2py|F2PY = $VENV_PY -m numpy.f2py|" config/config.mk
            quiet -a "$SHAPEOPT_ROOT/logs/pyspline.log" make -s
            quiet -a "$SHAPEOPT_ROOT/logs/pyspline.log" "${PIP[@]}" install --no-cache-dir -q .
            popd > /dev/null
            rm -rf "$PYSPLINE_DIR"
        fi
        pip_progress pyspline complete
    fi

    # prefoil (required): airfoilmesh prepares airfoil geometry through it, and
    # pygeo's DVGeometryCST imports it. Not on PyPI at all -- GitHub only.
    if venv_has prefoil; then
        echo "  prefoil already installed — skipping."
        pip_progress prefoil skipped
    else
        echo "  prefoil (from mdolab GitHub)..."
        pip_install prefoil prefoil --no-cache-dir -q "prefoil @ git+https://github.com/mdolab/prefoil.git@$PREFOIL_REF"
    fi

    echo "=== airfoilmesh ==="
    if [ "$AIRFOILMESH_EDITABLE" -eq 1 ]; then
        [ -f "$AIRFOILMESH_ROOT/pyproject.toml" ] || die "No airfoilmesh checkout at $AIRFOILMESH_ROOT"
        pip_install airfoilmesh airfoilmesh --no-cache-dir -q -e "$AIRFOILMESH_ROOT"
    else
        pip_install airfoilmesh airfoilmesh --no-cache-dir -q \
            "airfoilmesh @ git+https://github.com/Vivk06/airfoilmesh.git@$AIRFOILMESH_REF"
    fi
    echo ""

    # ── MDO stack ──
    echo "=== MDO Python stack ==="

    echo "  openmdao..."
    pip_install OpenMDAO openmdao --no-cache-dir -q "$OPENMDAO_PIN" "$NUMPY_PIN"

    echo "  mphys..."
    pip_install MPhys mphys --no-cache-dir -q "$MPHYS_PIN" "$NUMPY_PIN"

    if venv_has pygeo; then
        echo "  pygeo already installed — skipping."
        pip_progress pyGeo skipped
    else
        echo "  pygeo (from mdolab GitHub)..."
        pip_install pyGeo pygeo --no-cache-dir -q "pygeo @ git+https://github.com/mdolab/pygeo.git@v1.17.0"
    fi

    if venv_has pyoptsparse; then
        echo "  pyoptsparse already installed — skipping."
        pip_progress pyOptSparse skipped
    else
        echo "  pyoptsparse (from mdolab GitHub)..."
        pip_install pyOptSparse pyoptsparse --no-cache-dir -q "pyoptsparse @ git+https://github.com/mdolab/pyoptsparse.git@v2.16.0"
    fi

    echo "  gmsh..."
    pip_install gmsh gmsh --no-cache-dir -q "$GMSH_PIN"

    # ── cyipopt ──
    if [ "$WITH_IPOPT" -eq 1 ]; then
        if venv_has cyipopt && [ "$FORCE_PYTHON" -eq 0 ]; then
            echo ""
            echo "  cyipopt already installed — skipping."
            pip_progress cyipopt skipped
        else
            echo ""
            echo "=== cyipopt (source build with RPATH against $IPOPT_PREFIX) ==="
            quiet "$SHAPEOPT_ROOT/logs/cyipopt.log" run env \
                LDFLAGS="-Wl,-rpath,$IPOPT_PREFIX/lib${LDFLAGS:+ $LDFLAGS}" \
                PKG_CONFIG_PATH="$IPOPT_PREFIX/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}" \
                "${PIP[@]}" install --no-cache-dir --ignore-installed --no-binary=cyipopt cyipopt
            pip_progress cyipopt complete

            if [ "$_DRY_RUN" -eq 0 ]; then
                echo "  Verifying cyipopt RPATH..."
                "$VENV_PY" -c "
import subprocess, os, glob, sysconfig

site = sysconfig.get_paths()['purelib']
cyipopt_sos = glob.glob(os.path.join(site, 'cyipopt', '*.so'))
if not cyipopt_sos:
    cyipopt_sos = glob.glob(os.path.join(site, 'cyipopt*.so'))
if cyipopt_sos:
    env = dict(os.environ)
    env.pop('IPOPT_LIBRARY_PATH', None)
    env.pop('LD_LIBRARY_PATH', None)
    ldd = subprocess.check_output(['ldd', cyipopt_sos[0]], env=env, text=True)
    ipopt_prefix = os.environ['IPOPT_PREFIX'].rstrip('/') + '/'
    ipopt_lines = [l for l in ldd.splitlines() if 'libipopt' in l and '=>' in l]
    if ipopt_lines:
        resolved = ipopt_lines[0].split('=>')[1].split('(')[0].strip()
        assert resolved.startswith(ipopt_prefix), (
            f'cyipopt libipopt resolves to {resolved}, not inside {ipopt_prefix}')
        print(f'  cyipopt RPATH verified: libipopt -> {resolved}')
    else:
        print('  WARNING: ldd shows no libipopt link')
else:
    print('  WARNING: cyipopt .so not found for RPATH check')
"
            fi
        fi
    else
        echo ""
        echo "  Skipping cyipopt (select --with-ipopt to install it). SLSQP still works."
    fi
    echo ""
fi

# ── SU2 ──

if [ "$WITH_SU2" -eq 1 ]; then
    echo "=== SU2 ==="
    echo "  SU2_PREFIX:      $SU2_PREFIX  (${PATH_SRC[SU2_PREFIX]:-derived})"
    echo "  SU2_SRC:         $SU2_SRC  (${PATH_SRC[SU2_SRC]:-derived})"
    if su2_installed && [ "$FORCE_SU2" -eq 0 ]; then
        echo "  SKIPPED — SU2 already installed at $SU2_PREFIX"
    else
        [ "$FORCE_SU2" -eq 1 ] && echo "  REBUILD — --force-su2 requested" \
                               || echo "  NOT USABLE — ${_SU2_SKIP_REASON:-unknown}"
        echo "  Building SU2 ($SU2_REF) at $SU2_PREFIX"
        # SU2 meson build requires mpi4py from the venv.
        if [ "$_DRY_RUN" -eq 0 ]; then
            [ -x "$VENV_DIR/bin/python" ] \
                || die "No venv at $VENV_DIR. SU2's meson build imports mpi4py from it — run setup.sh --with-python first."
            venv_has mpi4py \
                || die "mpi4py is not importable by $VENV_DIR/bin/python. SU2's pywrapper build requires it — run setup.sh --with-python first."
        fi
        run mkdir -p "$SHAPEOPT_ROOT/SU2v8.5"
        # Pinned shallow clone; meson handles submodule init. SU2_REF is a tag
        # or a branch of origin (git clone --branch takes either).
        if [ ! -d "$SU2_SRC/.git" ]; then
            echo "  Cloning SU2 $SU2_REF (shallow, pinned)..."
            quiet "$SHAPEOPT_ROOT/logs/su2_git.log" run git clone --depth 1 --branch "$SU2_REF" \
                https://github.com/su2code/SU2.git "$SU2_SRC"
        else
            # Never move a checkout that has local changes to tracked files.
            if [ -n "$(git -C "$SU2_SRC" status --porcelain --untracked-files=no 2>/dev/null)" ]; then
                die "SU2_SRC ($SU2_SRC) has local changes to tracked files. Commit, stash or discard them, then re-run."
            fi
            # Ensure existing checkout is on the correct ref.
            _have="$(git -C "$SU2_SRC" rev-parse --verify -q "refs/tags/$SU2_REF^{commit}" 2>/dev/null || true)"
            _head="$(git -C "$SU2_SRC" rev-parse HEAD 2>/dev/null || echo unknown)"
            if [ -n "$_have" ] && [ "$_have" = "$_head" ]; then
                echo "  SU2_SRC already at $SU2_REF."
            elif git -C "$SU2_SRC" ls-remote --exit-code --tags origin "refs/tags/$SU2_REF" &>/dev/null; then
                echo "  SU2_SRC is not at tag $SU2_REF — fetching and checking out."
                quiet "$SHAPEOPT_ROOT/logs/su2_git.log" run git -C "$SU2_SRC" fetch --depth 1 origin "refs/tags/$SU2_REF:refs/tags/$SU2_REF"
                quiet -a "$SHAPEOPT_ROOT/logs/su2_git.log" run git -C "$SU2_SRC" checkout --detach "refs/tags/$SU2_REF"
            elif git -C "$SU2_SRC" ls-remote --exit-code --heads origin "refs/heads/$SU2_REF" &>/dev/null; then
                echo "  Fetching branch $SU2_REF and checking out its head."
                quiet "$SHAPEOPT_ROOT/logs/su2_git.log" run git -C "$SU2_SRC" fetch --depth 1 origin "refs/heads/$SU2_REF"
                quiet -a "$SHAPEOPT_ROOT/logs/su2_git.log" run git -C "$SU2_SRC" checkout --detach FETCH_HEAD
            else
                die "SU2_REF=$SU2_REF is neither a tag nor a branch of $(git -C "$SU2_SRC" remote get-url origin 2>/dev/null || echo origin)."
            fi
        fi
        if [ "$_DRY_RUN" -eq 0 ]; then
            source "$VENV_DIR/bin/activate"
        fi
        echo "  Configuring..."
        SU2_MESON_OPTS=(-Denable-autodiff=true -Denable-pywrapper=true -Dwith-mpi=enabled
                        -Denable-cgns=true "--prefix=$SU2_PREFIX")
        if [ -d "$SU2_SRC/build" ]; then
            # An existing build directory: reconfigure in place, else wipe it.
            # The reconfigure attempt may fail by design; its log is kept and the
            # wipe below reports any real failure.
            if [ "$_DRY_RUN" -eq 1 ]; then
                echo "  [dry-run] (in $SU2_SRC) meson.py setup build --reconfigure; --wipe if that fails"
            elif ! { mkdir -p "$SHAPEOPT_ROOT/logs" && run_in "$SU2_SRC" "$VENV_DIR/bin/python" ./meson.py setup build \
                    --reconfigure "${SU2_MESON_OPTS[@]}" > "$SHAPEOPT_ROOT/logs/su2_reconfigure.log" 2>&1; }; then
                echo "  Reconfigure failed — wiping the build directory ($SHAPEOPT_ROOT/logs/su2_reconfigure.log kept)."
                quiet "$SHAPEOPT_ROOT/logs/su2_configure.log" run_in "$SU2_SRC" "$VENV_DIR/bin/python" \
                    ./meson.py setup build --wipe "${SU2_MESON_OPTS[@]}"
            fi
        else
            quiet "$SHAPEOPT_ROOT/logs/su2_configure.log" run_in "$SU2_SRC" "$VENV_DIR/bin/python" \
                ./meson.py setup build "${SU2_MESON_OPTS[@]}"
        fi
        echo "  Building + installing (jobs=$JOBS)..."
        quiet "$SHAPEOPT_ROOT/logs/su2_install.log" run_in "$SU2_SRC" ./ninja -C build -j "$JOBS" install

        if [ "$_DRY_RUN" -eq 0 ]; then
            su2_commit=$(git -C "$SU2_SRC" rev-parse HEAD 2>/dev/null || echo "unknown")

            su2_describe=$(git -C "$SU2_SRC" describe --tags --always 2>/dev/null || echo "unknown")
            cat > "$SU2_PREFIX/.mdao-su2-stamp" <<STAMP
su2_ref=$SU2_REF
su2_commit=$su2_commit
su2_describe=$su2_describe
python=$("$VENV_DIR/bin/python" --version 2>/dev/null)
python_abi=$(su2_python_abi)
meson_options=${SU2_MESON_OPTS[*]}
STAMP
        fi
        echo "  SU2 $INSTALLED_AT $SU2_PREFIX"
    fi
    echo ""
fi

# ── Write .env_local ──
echo "=== Writing .env_local ==="
persist_env
echo ""

# ── Verification ──
if [ "$SKIP_VERIFY" -eq 0 ] && [ "$_DRY_RUN" -eq 0 ] && [ "$WITH_PYTHON" -eq 1 ]; then
    echo "=== Verifying installed packages ==="

    "$VENV_DIR/bin/python" - "$VERBOSE" <<'PY'
import importlib, sys
verbose = sys.argv[1] == "1"
pkgs = ['numpy', 'scipy', 'matplotlib', 'pytest', 'mpi4py', 'petsc', 'petsc4py',
        'openmdao', 'mphys', 'pygeo', 'pyspline', 'pyoptsparse', 'gmsh',
        'prefoil', 'ruff', 'su2live', 'su2plot', 'airfoilmesh']
rows, ok = [], True
for p in pkgs:
    try:
        m = importlib.import_module(p)
        v = getattr(m, '__version__', '?')
        loc = getattr(m, '__file__', '?')
        rows.append(f'  {p:16s} {v:12s}  {loc}')
    except ImportError as e:
        rows.append(f'  {p:16s} MISSING  ({e})')
        ok = False
if verbose or not ok:
    print("\n".join(rows))
if not ok:
    sys.exit(1)
print(f'  All {len(pkgs)} packages import from the venv.')
PY
    echo ""
fi

# ── Activation gate ──
# The check above runs in the environment this script cleaned, so it passes even
# when the user's own terminal would load another application's Python packages.
# Repeat it the way every run starts: the environment setup.sh was started with,
# then source activate.sh.
if [ "$SKIP_VERIFY" -eq 0 ] && [ "$_DRY_RUN" -eq 0 ]; then
    echo "=== Verifying imports through activate.sh ==="
    if [ ! -x "$VENV_PY" ] || [ ! -d "$SU2_PREFIX/bin" ] || [ ! -d "$OPENMPI_PREFIX/bin" ]; then
        echo "  SKIPPED — activate.sh needs the venv, SU2 and Open MPI installed."
    elif ! env -i "${_ORIG_ENV[@]}" bash -c \
            'source "$1/activate.sh" > /dev/null || exit 1
             python "$1/tools/check_env.py" --isolation-only' _ "$REPO"; then
        echo ""
        echo "  The packages import from the venv only in the environment this script"
        echo "  cleans; after 'source activate.sh' in your terminal they load from"
        echo "  elsewhere. The table above names the foreign path or module."
        die "Activated environment does not import from $VENV_DIR."
    fi
    echo ""
fi

echo "=== Setup complete ==="
print_prefixes "final prefixes"
echo ""
echo "  Next steps:"
echo "    source activate.sh          # activate environment"
echo "    bash verify.sh [NP]         # verify at NP cores"
echo ""
echo "  The venv and all prefixes are persisted in .env_local."
echo "  'source activate.sh' restores them in any new shell."
