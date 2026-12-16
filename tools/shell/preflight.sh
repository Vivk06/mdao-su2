#!/usr/bin/env bash
# Sudo-free prerequisite checks for setup.sh. Source only; requires env_common.sh.

[ "${_ENV_COMMON_LOADED:-}" = "1" ] || { echo "ERROR: source env_common.sh first" >&2; exit 1; }

# check_tool NAME [PACKAGE_HINT]
# Returns 0 if the tool is on PATH, 1 otherwise. Accumulates into _MISSING_TOOLS.
_MISSING_TOOLS=()
_MISSING_PKGS=()
_MISSING_ADVICE=()
# Every prerequisite checked, for the full list in preflight_report.
_ALL_DEPS=()

check_tool() {
    local tool="$1"
    local pkg="${2:-$1}"
    _ALL_DEPS+=("$tool")
    if ! command -v "$tool" &>/dev/null; then
        _MISSING_TOOLS+=("$tool")
        _MISSING_PKGS+=("$pkg")
        return 1
    fi
    return 0
}

# check_header NAME [PACKAGE_HINT]
# Checks that the C compiler can resolve a header through its include path.
check_header() {
    local header="$1"
    local pkg="${2:-}"
    _ALL_DEPS+=("$header")
    if ! printf '#include <%s>\n' "$header" | gcc -E -x c - >/dev/null 2>&1; then
        if [ -n "$pkg" ]; then
            _MISSING_TOOLS+=("$header")
            _MISSING_PKGS+=("$pkg")
        fi
        return 1
    fi
    return 0
}

# preflight_base — tools needed for every setup.sh invocation.
preflight_base() {
    check_tool gcc || true
    check_tool g++ || true
    check_tool gfortran || true
    check_tool make || true
    check_tool git || true
    check_tool pkg-config pkg-config || true
    check_tool tar || true
    check_tool patch || true
    check_tool ldd libc-bin || true
    # wget or curl — at least one
    _ALL_DEPS+=("wget|curl")
    if ! command -v wget &>/dev/null && ! command -v curl &>/dev/null; then
        _MISSING_TOOLS+=("wget|curl")
        _MISSING_PKGS+=("wget")
    fi
    check_tool bzip2 || true
}

# Scan interpreter requirements together with the selected native prerequisites.
preflight_python() {
    local version include_dir tag
    _ALL_DEPS+=("Python 3.14 interpreter")
    if ! command -v "$PYTHON_EXE" &>/dev/null; then
        _MISSING_TOOLS+=("Python 3.14 interpreter")
        _MISSING_ADVICE+=("Install Python 3.14 (for example with pyenv), then pass --python /path/to/python3.14.")
        if [ "$WITH_PYTHON" -eq 1 ]; then
            _ALL_DEPS+=("venv and ensurepip")
            _MISSING_TOOLS+=("venv and ensurepip")
            _MISSING_ADVICE+=("Ensure the selected Python 3.14 includes venv and ensurepip; on Ubuntu install python3.14-venv if available.")
        fi
        if [ "$WITH_SU2" -eq 1 ]; then
            _ALL_DEPS+=("Python.h" "shared libpython")
            _MISSING_TOOLS+=("Python.h" "shared libpython")
            _MISSING_ADVICE+=("Install the Python 3.14 development headers and a shared-libpython build for SU2.")
        fi
        return 0
    fi
    version=$("$PYTHON_EXE" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null || echo unknown)
    if [[ "$version" != 3.14.* ]]; then
        _MISSING_TOOLS+=("Python 3.14 interpreter")
        _MISSING_ADVICE+=("Found Python $version. Select Python 3.14 with --python /path/to/python3.14.")
    elif [ "$version" != 3.14.4 ]; then
        warn "Python $version — the stack is built and tested on 3.14.4."
    fi
    if [ "$WITH_PYTHON" -eq 1 ]; then
        _ALL_DEPS+=("venv and ensurepip")
        if ! "$PYTHON_EXE" -c 'import venv, ensurepip' 2>/dev/null; then
            tag=$("$PYTHON_EXE" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || echo 3.14)
            _MISSING_TOOLS+=("venv and ensurepip")
            _MISSING_PKGS+=("python${tag}-venv")
        fi
    fi
    if [ "$WITH_SU2" -eq 1 ]; then
        include_dir=$("$PYTHON_EXE" -c 'import sysconfig; print(sysconfig.get_paths()["include"])' 2>/dev/null || true)
        _ALL_DEPS+=("Python.h" "shared libpython")
        if [ -z "$include_dir" ] || [ ! -f "$include_dir/Python.h" ]; then
            _MISSING_TOOLS+=("Python.h")
            _MISSING_ADVICE+=("Install development headers for $PYTHON_EXE (Ubuntu package python3.14-dev if available, or rebuild that interpreter with headers).")
        fi
        if ! "$PYTHON_EXE" -c "import sysconfig; assert sysconfig.get_config_var('Py_ENABLE_SHARED')" 2>/dev/null; then
            _MISSING_TOOLS+=("shared libpython")
            _MISSING_ADVICE+=("For pyenv: PYTHON_CONFIGURE_OPTS=--enable-shared pyenv install <3.14 version>; then pass --python /path/to/python3.14.")
        fi
    fi
    return 0
}

preflight_existing_openmpi() {
    local file libdir='' version
    for file in mpirun mpicc mpicxx mpifort ompi_info; do
        [ -x "$OPENMPI_PREFIX/bin/$file" ] || return 1
    done
    [ -f "$OPENMPI_PREFIX/include/mpi.h" ] || return 1
    for file in "$OPENMPI_PREFIX/lib" "$OPENMPI_PREFIX/lib64"; do
        if ls "$file"/libmpi.so* &>/dev/null; then libdir="$file"; break; fi
    done
    [ -n "$libdir" ] || return 1
    version=$(LD_LIBRARY_PATH="$libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        "$OPENMPI_PREFIX/bin/ompi_info" --parsable 2>/dev/null \
        | sed -n 's/^ompi:version:full://p' | head -1)
    if [ -z "$version" ]; then
        version=$(LD_LIBRARY_PATH="$libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
            "$OPENMPI_PREFIX/bin/mpirun" --version 2>/dev/null \
            | sed -n '1s/.*) \([0-9][0-9.]*\).*/\1/p')
    fi
    [ "$version" = "$OPENMPI_VERSION" ]
}

# preflight_ipopt — system libraries the IPOPT build (MUMPS) links for
# --with-ipopt: LAPACK, BLAS and METIS. Presence only, not versions.
preflight_ipopt() {
    local entry lib pkg cache
    # Read the cache once: grep -q closing a pipe early fails it under pipefail.
    cache="$(ldconfig -p 2>/dev/null || true)"
    for entry in lapack:liblapack-dev blas:libblas-dev metis:libmetis-dev; do
        lib="${entry%%:*}"; pkg="${entry#*:}"
        _ALL_DEPS+=("lib$lib.so")
        if ! grep -q "lib$lib\.so " <<< "$cache"; then
            _MISSING_TOOLS+=("lib$lib.so")
            _MISSING_PKGS+=("$pkg")
        fi
    done
    check_header metis.h libmetis-dev || true
}

# preflight_su2 — additional tools for --with-su2.
preflight_su2() {
    check_tool swig swig || true
    # swig version >= 3.0.11
    if command -v swig &>/dev/null; then
        local swig_ver
        swig_ver=$(swig -version 2>/dev/null | grep -oP 'SWIG Version \K[0-9.]+' || echo "0")
        local major minor patch
        IFS='.' read -r major minor patch <<< "$swig_ver"
        major=${major:-0}; minor=${minor:-0}; patch=${patch:-0}
        if [ "$major" -lt 3 ] || { [ "$major" -eq 3 ] && [ "$minor" -eq 0 ] && [ "${patch}" -lt 11 ]; }; then
            _ALL_DEPS+=("SWIG >= 3.0.11")
            _MISSING_TOOLS+=("SWIG >= 3.0.11")
            _MISSING_PKGS+=(swig)
        fi
    fi
    return 0
}

# preflight_report — print actionable summary. Returns 1 if anything is missing.
preflight_report() {
    if [ "${#_MISSING_TOOLS[@]}" -eq 0 ]; then
        return 0
    fi
    local d
    local -A missing
    for d in "${_MISSING_TOOLS[@]}"; do missing[$d]=1; done
    echo ""
    echo "All prerequisites checked:"
    for d in "${_ALL_DEPS[@]}"; do
        printf "  %-28s %s\n" "$d" "$([ -n "${missing[$d]+x}" ] && echo MISSING || echo found)"
    done
    echo ""
    echo "Missing prerequisites:"
    local i
    for i in "${!_MISSING_TOOLS[@]}"; do
        echo "  - ${_MISSING_TOOLS[$i]}"
    done
    # Deduplicate package names
    local -A seen
    local pkgs=()
    for p in "${_MISSING_PKGS[@]}"; do
        if [ -z "${seen[$p]+x}" ]; then
            seen[$p]=1
            pkgs+=("$p")
        fi
    done
    echo ""
    if [ "${#pkgs[@]}" -gt 0 ]; then
        echo "Install Ubuntu packages with:"
        echo "  sudo apt-get install -y ${pkgs[*]}"
    fi
    if [ "${#_MISSING_ADVICE[@]}" -gt 0 ]; then
        echo "Other actions:"
        printf '  - %s\n' "${_MISSING_ADVICE[@]}"
    fi
    echo ""
    return 1
}

# check_https URL
# Returns 1 when wget (or curl) reaches URL but cannot verify its certificate, the
# failure every native build's download would hit later. Network errors return 0;
# the download itself reports those. Prints the OpenSSL the tool loaded.
check_https() {
    local url="$1" tool rc=0 ssl
    if command -v wget &>/dev/null; then
        tool=wget
        wget -q --spider --timeout=20 --tries=1 "$url" &>/dev/null || rc=$?
        [ "$rc" -eq 5 ] || return 0          # 5: SSL verification failure
    else
        tool=curl
        curl -fsI --connect-timeout 20 -o /dev/null "$url" &>/dev/null || rc=$?
        [ "$rc" -eq 60 ] || [ "$rc" -eq 77 ] || return 0   # certificate / CA file
    fi
    ssl=$(ldd "$(command -v "$tool")" 2>/dev/null | awk '/libssl/ {print $3; exit}')
    echo ""
    echo "  $tool cannot verify the certificate of $url"
    echo "  $tool loads libssl from: ${ssl:-<unknown>}"
    echo "  If that is not a system path, a directory on LD_LIBRARY_PATH supplies it;"
    echo "  remove that directory where your shell startup files set it."
    echo "  Otherwise update the CA store: sudo apt-get install --reinstall ca-certificates"
    return 1
}

# check_disk_gb MIN_GB [PATH]
# Warns if fewer than MIN_GB are free at PATH (default /).
check_disk_gb() {
    local min_gb="$1"
    local mount="${2:-/}"
    local avail_kb
    avail_kb=$(df --output=avail "$mount" 2>/dev/null | tail -1 | tr -d '[:space:]')
    if [ -n "$avail_kb" ]; then
        local avail_gb=$(( avail_kb / 1048576 ))
        if [ "$avail_gb" -lt "$min_gb" ]; then
            warn "Only ${avail_gb} GB free at $mount (recommend ≥${min_gb} GB for a full build)"
            return 1
        fi
    fi
    return 0
}
