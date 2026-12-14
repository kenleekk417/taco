#!/usr/bin/env bash
# R1, 12/02: read-only probe of what R5's server offers for isolating a tool from the decode main thread
# (#105, rebuttal plan): Intel RDT (CAT for the last-level cache, MBA for memory bandwidth), SMT siblings,
# CPU frequency control, perf counters. Changes nothing on the machine; never asks for a password.
# Usage: bash bench/rdt_probe.sh            (about 10 s; prints everything, also to $JOB_DIR/rdt_probe.txt)
out=${JOB_DIR:-.}/rdt_probe.txt
{
sec() { echo; echo "=== $*"; }
sec "kernel, user"; uname -r; id
sec "lscpu"; lscpu
sec "RDT CPU flags (rdt_a = allocation, cat_l3 = L3 CAT, cdp_l3, mba = memory bandwidth allocation, cqm_* / mbm = monitoring)"
grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' | grep -E '^(rdt_a|cat_l3|cat_l2|cdp_l3|cdp_l2|mba|cqm|cqm_llc|cqm_occup_llc|cqm_mbm_total|cqm_mbm_local)$' | sort -u
sec "kernel resctrl support"; grep -E 'CONFIG_X86_CPU_RESCTRL|CONFIG_INTEL_RDT' "/boot/config-$(uname -r)" 2>&1; grep resctrl /proc/filesystems 2>&1
sec "resctrl mounted?"; mount | grep resctrl || echo "not mounted"
for f in /sys/fs/resctrl/info/L3/cbm_mask /sys/fs/resctrl/info/L3/num_closids /sys/fs/resctrl/info/L3/shareable_bits \
         /sys/fs/resctrl/info/MB/min_bandwidth /sys/fs/resctrl/info/MB/bandwidth_gran /sys/fs/resctrl/info/MB/num_closids \
         /sys/fs/resctrl/schemata; do [ -e "$f" ] && echo "$f: $(cat "$f")"; done
sec "privileges: passwordless sudo? (sudo -n never prompts)"; if sudo -n true 2>/dev/null; then echo SUDO_OK; else echo NO_SUDO; fi
sec "tools"; for t in pqos perf numactl cpupower turbostat; do printf '%s: %s\n' "$t" "$(command -v $t || echo missing)"; done
sec "perf_event_paranoid"; cat /proc/sys/kernel/perf_event_paranoid
sec "SMT"; cat /sys/devices/system/cpu/smt/active 2>&1
for c in $(seq 0 9); do echo "cpu$c siblings: $(cat /sys/devices/system/cpu/cpu$c/topology/thread_siblings_list)"; done
sec "frequency"; for f in scaling_driver scaling_governor scaling_min_freq scaling_max_freq cpuinfo_max_freq; do
  echo "cpu0 $f: $(cat /sys/devices/system/cpu/cpu0/cpufreq/$f 2>&1)"; done
echo "no_turbo: $(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>&1)"
grep MHz /proc/cpuinfo | head -20
} 2>&1 | tee "$out"
exit 0
