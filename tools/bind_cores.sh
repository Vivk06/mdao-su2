#!/bin/bash
# core_bind.sh — find the best free NUMA-local core block and print an mpirun prefix.
#
# Usage:
#   bash tools/bind_cores.sh <np>                    # auto-select best block
#   bash tools/bind_cores.sh <np> <start-end>        # validate a specific range
#   bash tools/bind_cores.sh <np> --taskset           # for scripts that spawn their own mpirun
#   bash tools/bind_cores.sh <np> --numa span|spread [--groups G]   # cross-NUMA selection
#   $(bash tools/bind_cores.sh 24) python run/task.py --config ...
#   $(bash tools/bind_cores.sh 8 --taskset) bash run.sh 8   # SU2 native scripts
#   $(bash tools/bind_cores.sh 160 --numa span --groups 2) python run/task.py ...
#
# Options:
#   --numa local   (default) all ranks on one NUMA node; error if no node has <np> free cores.
#   --numa span    as few NUMA nodes as possible: one node if it has <np> free cores,
#                  else nodes in order of most free cores (tie: higher average idle %),
#                  filling each node before the next.
#   --numa spread  <np> split as evenly as possible over all nodes that have free cores
#                  (remainder to the nodes with most free cores).
#   --groups G     (span or spread only; default 1) <np> must be divisible by G. Each block
#                  of np/G consecutive ranks (one OpenMDAO parallel point) lies wholly on one
#                  node. span fills the nodes with most free cores first; spread places the
#                  groups round-robin over the nodes with room.
#   --taskset      print 'taskset -c <cores>' instead of the mpirun prefix.
#
# Default output (mpirun mode, --numa local):
#   mpirun -np 24 --cpu-set 0,1,2,...,23 --bind-to core
# Cross-node output (--numa span|spread, or a range with --numa span): cores are listed in
# rank order, so rank i binds to the i-th listed CPU (Open MPI 5 / PRRTE pe-list:ordered):
#   mpirun -np 160 --map-by pe-list=0,1,...,96,97,...:ordered --bind-to core
# With --taskset (for SU2 shape_optimization.py which spawns its own mpirun):
#   taskset -c 0,1,2,...,7
#
# Range mode (<np> <start-end>): the range must be physical cores on one NUMA node, or, with
# --numa span, may cross nodes (output in the ordered form). --groups is not used with a range.
#
# Dry-run aid: set BIND_CORES_TOPOLOGY=<file> to read the "node N cpus: ..." lines from that
# file instead of `numactl --hardware`; every listed CPU counts as physical and idle (no
# mpstat sampling). This previews selections for another machine's topology, e.g.
#   BIND_CORES_TOPOLOGY=/tmp/topo.txt bash tools/bind_cores.sh 160 --numa span --groups 2
#
# On failure it prints `false` on stdout, so a `$(...)` prefix stops the command instead of running it without mpirun.
#
# Exit codes:
#   0  success (command printed to stdout)
#   1  not enough free cores / range validation failed / invalid options

set -euo pipefail

# Any non-zero exit (explicit `exit 1`, usage error, or a set -e failure) prints `false` on
# stdout, so `$(bash tools/bind_cores.sh N) cmd` becomes `false cmd` and starts nothing.
trap 'rc=$?; if [ "$rc" -ne 0 ]; then echo false; fi' EXIT

MODE="mpirun"  # default: emit mpirun prefix
NUMA_MODE="local"
GROUPS_N=1
GROUPS_GIVEN=false
REQUESTED_RANGE=""
args=()
usage() {
    echo "Usage: bash tools/bind_cores.sh <np> [start-end] [--taskset] [--numa local|span|spread] [--groups G]" >&2
    echo "  --taskset  emit 'taskset -c <cores>' instead of 'mpirun --cpu-set'" >&2
    echo "             (for scripts like SU2 shape_optimization.py that spawn their own mpirun)" >&2
    echo "  --numa     local (default, one node) | span (fewest nodes) | spread (even over nodes)" >&2
    echo "  --groups   with span/spread: keep each block of np/G consecutive ranks on one node" >&2
    exit 1
}
while [ $# -gt 0 ]; do
    case "$1" in
        --taskset) MODE="taskset" ;;  # for SU2 native scripts (they spawn their own mpirun)
        --numa)
            [ $# -ge 2 ] || usage
            NUMA_MODE="$2"; shift ;;
        --numa=*) NUMA_MODE="${1#--numa=}" ;;
        --groups)
            [ $# -ge 2 ] || usage
            GROUPS_N="$2"; GROUPS_GIVEN=true; shift ;;
        --groups=*) GROUPS_N="${1#--groups=}"; GROUPS_GIVEN=true ;;
        *) args+=("$1") ;;
    esac
    shift
done

if [ ${#args[@]} -lt 1 ] || ! [[ "${args[0]}" =~ ^[0-9]+$ ]]; then
    usage
fi
case "$NUMA_MODE" in
    local|span|spread) ;;
    *) echo "ERROR: --numa must be local, span or spread (got '$NUMA_MODE')" >&2; exit 1 ;;
esac
if ! [[ "$GROUPS_N" =~ ^[0-9]+$ ]] || [ "$GROUPS_N" -lt 1 ]; then
    echo "ERROR: --groups must be a positive integer (got '$GROUPS_N')" >&2
    exit 1
fi
if $GROUPS_GIVEN && [ "$GROUPS_N" -gt 1 ] && [ "$NUMA_MODE" = "local" ]; then
    echo "ERROR: --groups needs --numa span or --numa spread" >&2
    exit 1
fi

NP=${args[0]}
if [ ${#args[@]} -ge 2 ]; then
    if ! [[ "${args[1]}" =~ ^[0-9]+-[0-9]+$ ]]; then
        echo "ERROR: range must be start-end (e.g. 30-54)" >&2
        exit 1
    fi
    REQUESTED_RANGE="${args[1]}"
    if [ "$NUMA_MODE" = "spread" ] || [ "$GROUPS_N" -gt 1 ]; then
        echo "ERROR: a range works with --numa local or --numa span, without --groups" >&2
        exit 1
    fi
fi
if [ "$NP" -lt 1 ]; then
    echo "ERROR: np must be at least 1" >&2
    exit 1
fi
if [ $(( NP % GROUPS_N )) -ne 0 ]; then
    echo "ERROR: np=$NP is not divisible by --groups $GROUPS_N" >&2
    exit 1
fi
SAMPLE_SECS=2
IDLE_THRESHOLD=10  # cores with <10% usage are "free"

# --- Discover NUMA topology ---------------------------------------------------

TOPOLOGY_FILE="${BIND_CORES_TOPOLOGY:-}"
if [ -n "$TOPOLOGY_FILE" ]; then
    if [ ! -f "$TOPOLOGY_FILE" ]; then
        echo "ERROR: BIND_CORES_TOPOLOGY file not found: $TOPOLOGY_FILE" >&2
        exit 1
    fi
    echo "Topology from $TOPOLOGY_FILE (all CPUs physical and idle)" >&2
elif ! command -v numactl &>/dev/null; then
    echo "ERROR: numactl not found. Install with: sudo apt install numactl" >&2
    exit 1
fi

numa_lines() {
    if [ -n "$TOPOLOGY_FILE" ]; then
        grep "^node [0-9]* cpus:" "$TOPOLOGY_FILE" || true
    else
        numactl --hardware | grep "^node [0-9]* cpus:"
    fi
}

# Filter out SMT siblings — keep only physical cores.
# /sys/devices/system/cpu/cpuN/topology/thread_siblings_list gives e.g. "0,128"
# for a hyperthread pair. We keep only the lowest-numbered sibling.
declare -A PHYSICAL_CORES
if [ -n "$TOPOLOGY_FILE" ]; then
    while IFS= read -r line; do
        for c in $(echo "$line" | sed 's/^.*cpus: //'); do
            PHYSICAL_CORES[$c]=1
        done
    done < <(numa_lines)
else
    for cpu_dir in /sys/devices/system/cpu/cpu[0-9]*/; do
        cpu_id=$(basename "$cpu_dir" | sed 's/cpu//')
        siblings_file="$cpu_dir/topology/thread_siblings_list"
        if [ -f "$siblings_file" ]; then
            first=$(tr ',' '\n' < "$siblings_file" | sed 's/-.*//; s/^0*//' | sort -n | head -1)
            first=${first:-0}
            if [ "$cpu_id" -eq "$first" ]; then
                PHYSICAL_CORES[$cpu_id]=1
            fi
        else
            PHYSICAL_CORES[$cpu_id]=1
        fi
    done
fi

echo "Physical cores: ${#PHYSICAL_CORES[@]} (hyperthreads excluded)" >&2

declare -A NUMA_CORES
while IFS= read -r line; do
    node=$(echo "$line" | awk '{print $2}')
    all_cores=$(echo "$line" | sed 's/^.*cpus: //')
    phys_only=""
    for c in $all_cores; do
        if [[ -v PHYSICAL_CORES[$c] ]]; then
            phys_only+="$c "
        fi
    done
    NUMA_CORES[$node]="${phys_only% }"
done < <(numa_lines)

NUM_NODES=${#NUMA_CORES[@]}
echo "NUMA nodes: $NUM_NODES" >&2
for n in $(echo "${!NUMA_CORES[@]}" | tr ' ' '\n' | sort -n); do
    count=$(echo "${NUMA_CORES[$n]}" | wc -w)
    echo "  node $n: $count cores [${NUMA_CORES[$n]}]" >&2
done

# --- Sample CPU usage ---------------------------------------------------------

declare -A CORE_IDLE
if [ -n "$TOPOLOGY_FILE" ]; then
    echo "Skipping CPU sampling (BIND_CORES_TOPOLOGY: all cores idle)" >&2
else
    echo "Sampling CPU usage for ${SAMPLE_SECS}s..." >&2
    while IFS= read -r line; do
        core=$(echo "$line" | awk '{print $2}')
        idle=$(echo "$line" | awk '{print $NF}')
        CORE_IDLE[$core]="$idle"
    done < <(mpstat -P ALL "$SAMPLE_SECS" 1 | awk 'NR>3 && $2 ~ /^[0-9]+$/ {print}')
fi

# --- Helpers for ordered (cross-node) output ----------------------------------

emit_command() {  # $1 = comma list in rank order; $2 = "ordered" for the cross-node form
    if [ "$MODE" = "taskset" ]; then
        echo "taskset -c $1"
    elif [ "$2" = "ordered" ]; then
        echo "mpirun -np $NP --map-by pe-list=$1:ordered --bind-to core"
    else
        echo "mpirun -np $NP --cpu-set $1 --bind-to core"
    fi
}

# --- Validate requested range, or auto-select ---------------------------------

if [ -n "$REQUESTED_RANGE" ]; then
    range_start=${REQUESTED_RANGE%-*}
    range_end=${REQUESTED_RANGE#*-}
    range_count=$(( range_end - range_start + 1 ))

    if [ "$range_end" -le "$range_start" ]; then
        echo "ERROR: end must be greater than start ($REQUESTED_RANGE)" >&2
        exit 1
    fi
    if [ "$range_count" -lt "$NP" ]; then
        echo "ERROR: range $REQUESTED_RANGE has $range_count cores but np=$NP" >&2
        exit 1
    fi

    # Check: all cores are physical
    non_physical=()
    for (( c=range_start; c<=range_end; c++ )); do
        if ! [[ -v PHYSICAL_CORES[$c] ]]; then
            non_physical+=("$c")
        fi
    done
    if [ ${#non_physical[@]} -gt 0 ]; then
        echo "ERROR: range includes hyperthreads (not physical cores): ${non_physical[*]}" >&2
        exit 1
    fi

    # Check: all cores on the same NUMA node (--numa span lets a range cross nodes)
    range_node=""
    if [ "$NUMA_MODE" = "span" ]; then
        declare -A RANGE_TAKEN=()
        for (( c=range_start; c<=range_end; c++ )); do
            for n in "${!NUMA_CORES[@]}"; do
                if echo " ${NUMA_CORES[$n]} " | grep -q " $c "; then
                    RANGE_TAKEN[$n]=$(( ${RANGE_TAKEN[$n]:-0} + 1 ))
                fi
            done
        done
        range_node="span"
    else
    for n in $(echo "${!NUMA_CORES[@]}" | tr ' ' '\n' | sort -n); do
        match=true
        for (( c=range_start; c<=range_end; c++ )); do
            if ! echo " ${NUMA_CORES[$n]} " | grep -q " $c "; then
                match=false
                break
            fi
        done
        if $match; then
            range_node=$n
            break
        fi
    done
    fi
    if [ -z "$range_node" ]; then
        echo "ERROR: range $REQUESTED_RANGE spans multiple NUMA nodes" >&2
        for n in $(echo "${!NUMA_CORES[@]}" | tr ' ' '\n' | sort -n); do
            echo "  node $n: ${NUMA_CORES[$n]}" >&2
        done
        exit 1
    fi

    # Check: cores are free
    if [ "$range_node" = "span" ]; then
        echo "Cores $range_start-$range_end across NUMA nodes (--numa span)" >&2
    else
        echo "Cores $range_start-$range_end on NUMA node $range_node" >&2
    fi
    busy=()
    for (( c=range_start; c<=range_end; c++ )); do
        idle=${CORE_IDLE[$c]:-100}
        usage=$(awk "BEGIN {printf \"%.0f\", 100 - $idle}")
        if [ "$usage" -ge "$IDLE_THRESHOLD" ]; then
            busy+=("$c(${usage}%)")
        fi
    done
    if [ ${#busy[@]} -gt 0 ]; then
        echo "WARNING: busy cores in range: ${busy[*]}" >&2
    else
        echo "All cores in range are idle" >&2
    fi

    # Build the cpu-set from the first NP cores in the range
    selected=()
    for (( c=range_start; c<=range_end && ${#selected[@]}<NP; c++ )); do
        selected+=("$c")
    done
    cpu_set=$(IFS=,; echo "${selected[*]}")

    if [ "$range_node" = "span" ]; then
        declare -A SEL_TAKEN=()
        for c in "${selected[@]}"; do
            for n in "${!NUMA_CORES[@]}"; do
                if echo " ${NUMA_CORES[$n]} " | grep -q " $c "; then
                    SEL_TAKEN[$n]=$(( ${SEL_TAKEN[$n]:-0} + 1 ))
                fi
            done
        done
        echo "Validated: cores $cpu_set" >&2
        for n in $(echo "${!SEL_TAKEN[@]}" | tr ' ' '\n' | sort -n); do
            echo "  node $n: ${SEL_TAKEN[$n]} cores taken" >&2
        done
        emit_command "$cpu_set" ordered
    else
        echo "Validated: node $range_node, cores $cpu_set" >&2
        emit_command "$cpu_set" plain
    fi
    exit 0
fi

# --- Auto-select: find the best NUMA node -------------------------------------
# "Best" = the node with the most free cores (≥ NP). Among ties, pick the one
# with the highest average idle % (least contention on remaining cores).

best_node=-1
best_free=0
best_avg_idle=0
declare -A NODE_FREE_CORES

for n in $(echo "${!NUMA_CORES[@]}" | tr ' ' '\n' | sort -n); do
    free_list=()
    for c in ${NUMA_CORES[$n]}; do
        idle=${CORE_IDLE[$c]:-100}
        usage=$(awk "BEGIN {printf \"%.0f\", 100 - $idle}")
        if [ "$usage" -lt "$IDLE_THRESHOLD" ]; then
            free_list+=("$c")
        fi
    done

    free_count=${#free_list[@]}
    NODE_FREE_CORES[$n]="${free_list[*]}"
    echo "  node $n: $free_count free cores" >&2

    if [ "$free_count" -ge "$NP" ]; then
        avg_idle=0
        for c in "${free_list[@]}"; do
            avg_idle=$(awk "BEGIN {printf \"%.0f\", $avg_idle + ${CORE_IDLE[$c]:-100}}")
        done
        avg_idle=$((avg_idle / free_count))

        if [ "$free_count" -gt "$best_free" ] || \
           { [ "$free_count" -eq "$best_free" ] && [ "$avg_idle" -gt "$best_avg_idle" ]; }; then
            best_node=$n
            best_free=$free_count
            best_avg_idle=$avg_idle
        fi
    fi
done

if [ "$NUMA_MODE" != "local" ]; then
    # --- Cross-node selection (span / spread) ---------------------------------
    NODE_IDS=($(echo "${!NUMA_CORES[@]}" | tr ' ' '\n' | sort -n))
    declare -A NODE_FREE_N NODE_AVG NODE_PTR NODE_TAKEN
    total_free=0
    for n in "${NODE_IDS[@]}"; do
        NODE_FREE_N[$n]=$(echo "${NODE_FREE_CORES[$n]}" | wc -w)
        total_free=$(( total_free + NODE_FREE_N[$n] ))
        NODE_PTR[$n]=0
        NODE_TAKEN[$n]=0
        sum_idle=0
        for c in ${NODE_FREE_CORES[$n]}; do
            sum_idle=$(awk "BEGIN {printf \"%.0f\", $sum_idle + ${CORE_IDLE[$c]:-100}}")
        done
        if [ "${NODE_FREE_N[$n]}" -gt 0 ]; then
            NODE_AVG[$n]=$(( sum_idle / NODE_FREE_N[$n] ))
        else
            NODE_AVG[$n]=0
        fi
    done
    # Nodes ordered by most free cores, then higher average idle %, then node id
    NODE_ORDER=($(for n in "${NODE_IDS[@]}"; do echo "${NODE_FREE_N[$n]} ${NODE_AVG[$n]} $n"; done \
        | sort -k1,1nr -k2,2nr -k3,3n | awk '{print $3}'))

    SEL=()
    take_cores() {  # $1 = node, $2 = count: append the next free cores of that node to SEL
        local n=$1 k=$2 i off arr
        read -ra arr <<< "${NODE_FREE_CORES[$n]}"
        off=${NODE_PTR[$n]}
        for (( i=0; i<k; i++ )); do
            SEL+=("${arr[$((off + i))]}")
        done
        NODE_PTR[$n]=$(( off + k ))
        NODE_TAKEN[$n]=$(( NODE_TAKEN[$n] + k ))
    }
    free_summary() {
        echo "Free cores per node:" >&2
        for n in "${NODE_IDS[@]}"; do
            echo "  node $n: ${NODE_FREE_N[$n]} free" >&2
        done
    }

    if [ "$total_free" -lt "$NP" ]; then
        echo "ERROR: only $total_free free cores in total across all NUMA nodes, np=$NP." >&2
        free_summary
        echo "Reduce np or free up cores." >&2
        exit 1
    fi

    block=$(( NP / GROUPS_N ))
    GROUP_NODE=()
    if [ "$GROUPS_N" -eq 1 ]; then
        if [ "$NUMA_MODE" = "span" ]; then
            if [ "$best_node" -ge 0 ]; then
                take_cores "$best_node" "$NP"
            else
                remaining=$NP
                for n in "${NODE_ORDER[@]}"; do
                    [ "$remaining" -gt 0 ] || break
                    k=${NODE_FREE_N[$n]}
                    [ "$k" -le "$remaining" ] || k=$remaining
                    take_cores "$n" "$k"
                    remaining=$(( remaining - k ))
                done
            fi
        else
            active=()
            for n in "${NODE_ORDER[@]}"; do
                [ "${NODE_FREE_N[$n]}" -gt 0 ] && active+=("$n")
            done
            m=${#active[@]}
            base=$(( NP / m ))
            rem=$(( NP % m ))
            declare -A SHARE=()
            for (( i=0; i<m; i++ )); do
                n=${active[$i]}
                share=$base
                [ "$i" -lt "$rem" ] && share=$(( base + 1 ))
                if [ "$share" -gt "${NODE_FREE_N[$n]}" ]; then
                    echo "ERROR: --numa spread needs $share cores on node $n but only ${NODE_FREE_N[$n]} are free." >&2
                    free_summary
                    echo "Try --numa span, which fills nodes unevenly." >&2
                    exit 1
                fi
                SHARE[$n]=$share
            done
            for n in "${NODE_IDS[@]}"; do
                [ -n "${SHARE[$n]:-}" ] && take_cores "$n" "${SHARE[$n]}"
            done
        fi
    else
        declare -A CAP=() USED=()
        for n in "${NODE_IDS[@]}"; do
            CAP[$n]=$(( NODE_FREE_N[$n] / block ))
            USED[$n]=0
        done
        placed=0
        if [ "$NUMA_MODE" = "span" ]; then
            for n in "${NODE_ORDER[@]}"; do
                while [ "$placed" -lt "$GROUPS_N" ] && [ "${USED[$n]}" -lt "${CAP[$n]}" ]; do
                    GROUP_NODE+=("$n")
                    USED[$n]=$(( USED[$n] + 1 ))
                    placed=$(( placed + 1 ))
                done
            done
        else
            progress=true
            while [ "$placed" -lt "$GROUPS_N" ] && $progress; do
                progress=false
                for n in "${NODE_ORDER[@]}"; do
                    [ "$placed" -lt "$GROUPS_N" ] || break
                    if [ "${USED[$n]}" -lt "${CAP[$n]}" ]; then
                        GROUP_NODE+=("$n")
                        USED[$n]=$(( USED[$n] + 1 ))
                        placed=$(( placed + 1 ))
                        progress=true
                    fi
                done
            done
        fi
        if [ "$placed" -lt "$GROUPS_N" ]; then
            echo "ERROR: cannot place $GROUPS_N groups of $block ranks, each on one NUMA node (placed $placed)." >&2
            free_summary
            echo "Reduce np or --groups, or free up cores." >&2
            exit 1
        fi
        for g in "${GROUP_NODE[@]}"; do
            take_cores "$g" "$block"
        done
    fi

    cpu_set=$(IFS=,; echo "${SEL[*]}")
    echo "Selected (--numa $NUMA_MODE): ${#SEL[@]} cores, rank order $cpu_set" >&2
    for n in "${NODE_IDS[@]}"; do
        [ "${NODE_TAKEN[$n]}" -gt 0 ] && echo "  node $n: ${NODE_TAKEN[$n]} cores taken" >&2
    done
    if [ "$GROUPS_N" -gt 1 ]; then
        for (( g=0; g<GROUPS_N; g++ )); do
            echo "  group $g (ranks $(( g * block ))-$(( (g + 1) * block - 1 ))) -> node ${GROUP_NODE[$g]}" >&2
        done
    fi
    emit_command "$cpu_set" ordered
    exit 0
fi

if [ "$best_node" -lt 0 ]; then
    echo "ERROR: no single NUMA node has $NP free cores." >&2
    echo "Free cores per node:" >&2
    for n in $(echo "${!NUMA_CORES[@]}" | tr ' ' '\n' | sort -n); do
        echo "  node $n: $(echo "${NODE_FREE_CORES[$n]}" | wc -w) free" >&2
    done
    echo "Reduce np or free up cores, or use --numa span or --numa spread (with --groups G for parallel points)." >&2
    exit 1
fi

# Pick the first NP free cores from the best node (they're already sorted)
selected=(${NODE_FREE_CORES[$best_node]})
selected=("${selected[@]:0:$NP}")
cpu_set=$(IFS=,; echo "${selected[*]}")

echo "Selected: node $best_node, cores $cpu_set" >&2

# --- Print the command (stdout only) ------------------------------------------

emit_command "$cpu_set" plain
