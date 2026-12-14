# One NUMA node for every benchmark (team decision 2026-11-21: the model and the tools use one CPU
# socket and its memory). Source this file from a bench/*.sh script. It sets
#   pin              array: the command prefix that limits the CPUs and binds the memory
#   pin_note         one line for the run log
#   pin_mem_note     one line for the run log: free memory of the node ("" when not bound)
#   pin_mem_warning  "" or a warning that the node has less free memory than the model needs
#   CORES            the CPU list in use (filled in when it was not given)
#
#   NUMA_NODE=0        node whose CPUs and memory are used (devbox: node 0, where the GPUs attach)
#   CORES=0-11,24-35   CPUs for HybriMoE and the tools (taskset -c format); default: the CPUs of
#                      the node that this shell may use (all of them on devbox, the job's share
#                      under Slurm). CPUs outside the node are refused.
#   NUMA_NODE=none     no node binding, only CORES if set (the two-node reference runs of issue #3)
#   MODEL_MEM_MIB=24000  memory the model needs on the node; below it pin_mem_warning is set.
#                      DeepSeek-V2-Lite (Q4_K_M, cache 16) held 22673 MiB of node 0 after loading.
#
# taskset limits the CPUs; `numactl --membind` makes every new page come from the node, also for the
# tools, which inherit both. --membind is strict: when the node is full the kernel does not use
# another node, it reclaims file cache first (a slow load) and kills the process if that is not
# enough. So the free memory of the node goes into the run log.
# Without numactl only the CPUs are limited, and pin_note says so.
# On a machine with one NUMA node (laptop, WSL) there is nothing to bind: only CORES is applied.

pin_expand() {  # "0-3,8" -> one CPU number per line
    local part IFS=,
    for part in $1; do seq "${part%-*}" "${part#*-}"; done
}

pin_ranges() {  # sorted CPU numbers, one per line -> "0-3,8"
    awk 'NR == 1 {s = $1; p = $1; next}
         $1 == p + 1 {p = $1; next}
         {printf "%s%s", sep, (s == p ? s : s "-" p); sep = ","; s = $1; p = $1}
         END {if (NR) printf "%s%s\n", sep, (s == p ? s : s "-" p)}'
}

pin_affinity() {  # the CPUs this shell may use, as taskset prints them; "" if unknown
    taskset -cp $$ 2>/dev/null | sed -n 's/.*: *//p' || true
}

pin_require_on_node() {  # $1 = variable name for the message, $2 = CPU list; exits if a CPU is off the node
    [ -n "$pin_node_cpus" ] || return 0
    local bad
    bad="$(comm -23 <(pin_expand "$2" | sort -u) <(pin_expand "$pin_node_cpus" | sort -u) | sort -n | tr '\n' ' ')"
    [ -z "$bad" ] && return 0
    echo "$1=$2: CPUs ${bad}are not on NUMA node $pin_node ($pin_node_cpus)." >&2
    echo "Benchmarks use one NUMA node (decision 2026-11-21); NUMA_NODE=none switches this check off." >&2
    exit 1
}

pin_node_mem() {  # "free_mib file_cache_mib" of the node; nothing if the file cannot be read
    awk '$3 == "MemFree:" {f = $4} $3 == "FilePages:" {c = $4}
         END {if (f != "") printf "%d %d\n", f / 1024, c / 1024}' "$pin_sysfs/node$pin_node/meminfo" 2>/dev/null
}

pin=()
pin_note="not pinned"
pin_mem_note=""
pin_mem_warning=""
pin_node="${NUMA_NODE:-0}"
pin_node_cpus=""
pin_sysfs="${PIN_SYSFS_NODE_DIR:-/sys/devices/system/node}"     # the variable is for tests only
pin_node_count="$(ls -d "$pin_sysfs"/node[0-9]* 2>/dev/null | wc -l || true)"

if [ "$pin_node" != none ] && [ "${pin_node_count:-0}" -gt 1 ]; then
    if [ ! -r "$pin_sysfs/node$pin_node/cpulist" ]; then
        echo "NUMA_NODE=$pin_node: this machine has no such node" >&2
        exit 1
    fi
    pin_node_cpus="$(cat "$pin_sysfs/node$pin_node/cpulist")"
    if [ -z "${CORES:-}" ]; then
        # the node's CPUs that this shell may use: under Slurm a job can hold only part of a node
        pin_allowed="${PIN_AFFINITY:-$(pin_affinity)}"     # the variable is for tests only
        if [ -n "$pin_allowed" ]; then
            CORES="$(comm -12 <(pin_expand "$pin_node_cpus" | sort -u) <(pin_expand "$pin_allowed" | sort -u) | sort -n | pin_ranges)"
            if [ -z "$CORES" ]; then
                echo "NUMA_NODE=$pin_node: this shell may use CPUs $pin_allowed, none of them on the node ($pin_node_cpus)" >&2
                exit 1
            fi
        else
            CORES="$pin_node_cpus"
        fi
    fi
    pin_require_on_node CORES "$CORES"
    if command -v numactl >/dev/null 2>&1; then
        pin=(taskset -c "$CORES" numactl --membind="$pin_node")
        pin_note="CPUs $CORES, memory bound to NUMA node $pin_node"
        read -r pin_free_mib pin_file_mib < <(pin_node_mem) || true
        if [ -n "${pin_free_mib:-}" ]; then
            pin_mem_note="NUMA node $pin_node before loading: $pin_free_mib MiB free, $pin_file_mib MiB file cache"
            if [ "$pin_free_mib" -lt "${MODEL_MEM_MIB:-24000}" ]; then
                pin_mem_warning="warning: NUMA node $pin_node has $pin_free_mib MiB free, the model needs about ${MODEL_MEM_MIB:-24000} MiB. The memory is bound to this node, so loading has to reclaim file cache first (slow) and the run is killed if that is not enough."
                echo "$pin_mem_warning" >&2
            fi
        fi
    else
        pin=(taskset -c "$CORES")
        pin_note="CPUs $CORES, memory NOT bound (numactl not found)"
        echo "warning: numactl not found, so memory can still come from another NUMA node" >&2
    fi
elif [ -n "${CORES:-}" ]; then
    pin=(taskset -c "$CORES")
    pin_note="CPUs $CORES, memory not bound (one NUMA node, or NUMA_NODE=none)"
fi
