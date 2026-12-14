#!/usr/bin/env bash
# Run a queue of experiments, one after another, on the measurement machine (issue #50). Only one
# person can log in there, so every experiment is prepared and dry-run elsewhere, listed in a queue
# file, and started here with one command:
#
#   bash bench/run_queue.sh bench/queue/2026-11-27.txt            # run it
#   bash bench/run_queue.sh --dry-run bench/queue/2026-11-27.txt  # check the file, run nothing
#   bash bench/run_queue.sh --rerun bench/queue/2026-11-27.txt    # also rerun jobs that passed
#   bash bench/run_queue.sh --stop-on-fail bench/queue/...        # stop at the first failed job
#
# Queue file (format and an example: bench/queue/README.md):
#   commit <sha or branch>          once, before the first job: the code every job runs
#   env KEY=VALUE                   for the jobs below it (taken literally, no $ expansion)
#   <name> | <timeout> | <command>  one job; timeout as for timeout(1): 90s, 30m, 2h
#
# What it does:
# - checks out the commit in its own worktree ($WORK/queue_src/<sha>), so this checkout and the
#   queue file can change while the queue runs, and every job runs exactly the code that was asked for;
# - runs each job from that worktree under bench/pin.sh (one NUMA node, decision 2026-11-21), with
#   NUMA_NODE and CORES exported so the job's own pin.sh picks the same CPUs;
# - stops a job that runs past its timeout (TERM, KILL 60 s later), and goes on with the next one;
# - writes everything to results/<queue name>/ in this checkout: the queue file, machine facts,
#   one folder per job (output.txt, job.txt, any file the job wrote under results/ or $JOB_DIR) and
#   summary.tsv / summary.md;
# - every job starts from a clean copy of the commit (git checkout -f + git clean -fdx), because
#   some jobs edit and build files in place;
# - rerunning the same queue skips the jobs that already passed with the same commit and command,
#   so a fixed job can be added and the queue started again.
# Only one queue runs at a time on the machine (lock file). Exit code: 0 when every job passed.
#
# Environment: WORK (default $HOME/taco-work) for the worktrees, MACHINE (default: hostname) for the
# records, RUN_QUEUE_LOCK to move the lock file. $WORK/hybrimoe_env.sh is sourced if it exists.
# Each job sees JOB_DIR (its result folder), QUEUE_COMMIT, MACHINE, NUMA_NODE and CORES.
# With `env MACHINE_CONFIG=r5` in the queue, NUMA_NODE, CORES, CUDA_DEVICE_ORDER, CUDA_VISIBLE_DEVICES, MACHINE and WORK
# come from configs/machines/r5.yaml (scripts/machine_config.py); the queue's own env lines still win.
set -euo pipefail

usage() { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }

dry=0; rerun=0; stop_on_fail=0; queue=""
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) dry=1 ;;
        --rerun) rerun=1 ;;
        --stop-on-fail) stop_on_fail=1 ;;
        -h|--help) usage ;;
        -*) echo "unknown option $1" >&2; usage ;;
        *) [ -z "$queue" ] || usage; queue="$1" ;;
    esac
    shift
done
[ -n "$queue" ] || usage
[ -f "$queue" ] || { echo "no queue file $queue" >&2; exit 2; }

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
USER="${USER:-$(id -un)}"
WORK="${WORK:-$HOME/taco-work}"
MACHINE="${MACHINE:-$(hostname -s 2>/dev/null || hostname)}"
qname="$(basename "$queue")"; qname="${qname%.txt}"
out="$REPO_DIR/results/$qname"

die() { echo "$queue: $*" >&2; exit 2; }
trim() { local s="$1"; s="${s#"${s%%[![:space:]]*}"}"; printf '%s' "${s%"${s##*[![:space:]]}"}"; }

# ---- parse the whole file first: a typo on line 30 must not show up after five hours ----
commit_ref=""; env_now=""
names=(); tmos=(); cmds=(); envs=()
n=0
while IFS= read -r raw || [ -n "$raw" ]; do
    n=$((n + 1))
    line="$(trim "$raw")"
    if [ -z "$line" ] || [ "${line:0:1}" = "#" ]; then continue; fi   # only whole-line comments: commands may contain #
    case "$line" in
        commit\ *)
            [ -z "$commit_ref" ] || die "line $n: a second commit line"
            [ ${#names[@]} -eq 0 ] || die "line $n: commit must come before the first job"
            commit_ref="$(trim "${line#commit }")"
            ;;
        env\ *)
            kv="$(trim "${line#env }")"
            [[ "$kv" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] || die "line $n: expected env KEY=VALUE"
            env_now="${env_now}${kv}"$'\n'
            ;;
        *"|"*)
            IFS='|' read -r name tmo cmd <<<"$line"
            name="$(trim "$name")"; tmo="$(trim "$tmo")"; cmd="$(trim "$cmd")"
            [[ "$name" =~ ^[A-Za-z0-9_.-]+$ ]] || die "line $n: job name '$name' (letters, digits, . _ - only)"
            [[ "$tmo" =~ ^[0-9]+(\.[0-9]+)?[smhd]?$ ]] || die "line $n: timeout '$tmo' (e.g. 90s, 30m, 2h)"
            [ -n "$cmd" ] || die "line $n: empty command"
            for x in ${names[@]+"${names[@]}"}; do [ "$x" != "$name" ] || die "line $n: job name '$name' used twice"; done
            names+=("$name"); tmos+=("$tmo"); cmds+=("$cmd"); envs+=("$env_now")
            ;;
        *) die "line $n: not a commit, env or job line: $line" ;;
    esac
done <"$queue"
[ -n "$commit_ref" ] || die "no commit line (commit <sha or branch>)"
[ ${#names[@]} -gt 0 ] || die "no jobs"

# a branch name means what is pushed now (origin/<branch>), not a stale local copy; a sha is taken as is
resolve() { git -C "$REPO_DIR" rev-parse --verify --quiet "$1^{commit}" 2>/dev/null; }
if git -C "$REPO_DIR" remote get-url origin >/dev/null 2>&1; then
    git -C "$REPO_DIR" fetch -q origin 2>/dev/null || echo "warning: git fetch failed; using what is here" >&2
fi
sha="$(resolve "origin/$commit_ref" || resolve "$commit_ref" || true)"
[ -n "$sha" ] || die "commit '$commit_ref' not found (pushed? try git fetch)"
short="${sha:0:12}"

if [ "$dry" = 1 ]; then
    echo "queue $qname: ${#names[@]} jobs at commit $short ($commit_ref), results -> $out"
    for i in "${!names[@]}"; do
        printf '%02d %-24s %6s  %s\n' $((i + 1)) "${names[$i]}" "${tmos[$i]}" "${cmds[$i]}"
        [ -z "${envs[$i]}" ] || printf '   env: %s\n' "$(printf '%s' "${envs[$i]}" | tr '\n' ' ')"
    done
    [ -f "$out/summary.tsv" ] && echo "(results/$qname exists: jobs that passed are skipped unless --rerun)"
    exit 0
fi

command -v timeout >/dev/null || { echo "timeout(1) not found (GNU coreutils)" >&2; exit 2; }

# ---- one queue at a time on this machine ----
lock="${RUN_QUEUE_LOCK:-${TMPDIR:-/tmp}/taco_run_queue.$(id -u).lock}"
if command -v flock >/dev/null; then
    exec 9>"$lock"
    flock -n 9 || { echo "another queue is running (lock $lock): $(cat "$lock.who" 2>/dev/null)" >&2; exit 3; }
else
    mkdir "$lock.d" 2>/dev/null || { echo "another queue is running (lock $lock.d): $(cat "$lock.who" 2>/dev/null)" >&2; exit 3; }
    trap 'rmdir "$lock.d" 2>/dev/null' EXIT
fi
echo "$qname since $(date '+%F %T'), pid $$" >"$lock.who"

# ---- the code to run: its own worktree at the commit ----
src="$WORK/queue_src/$short"
mkdir -p "$WORK/queue_src" || { echo "cannot create $WORK/queue_src: set WORK to a writable folder" >&2; exit 2; }
if [ ! -d "$src" ]; then
    git -C "$REPO_DIR" worktree add -q --detach "$src" "$sha"
fi
[ "$(git -C "$src" rev-parse HEAD)" = "$sha" ] || { echo "$src is not at $short; remove it (git worktree remove)" >&2; exit 2; }
[ -f "$src/bench/pin.sh" ] || { echo "commit $short has no bench/pin.sh" >&2; exit 2; }

# the HybriMoE env (conda: python, torch, and numactl on R5's server); jobs inherit its PATH
if [ -z "${CONDA_PREFIX:-}" ]; then
    if [ -f "$WORK/hybrimoe_env.sh" ]; then
        # shellcheck disable=SC1091
        source "$WORK/hybrimoe_env.sh"
        set -u
    else
        echo "warning: no $WORK/hybrimoe_env.sh and no active conda env; set WORK to the setup folder" >&2
    fi
fi
command -v numactl >/dev/null || echo "warning: numactl not found: jobs get their CPUs limited but memory is NOT bound to the node" >&2

mkdir -p "$out"
cp "$queue" "$out/queue.txt"
{
    echo "queue      : $qname ($(sha256sum "$queue" 2>/dev/null | cut -c1-16))"
    echo "commit     : $sha ($commit_ref)"
    echo "machine    : $MACHINE ($(hostname))"
    echo "started    : $(date -Iseconds)"
    echo "user       : $USER, $(who 2>/dev/null | wc -l) sessions logged in"
    echo "affinity   : $(taskset -cp $$ 2>/dev/null | sed 's/.*: //')"
    echo "load       : $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null)"
    echo; lscpu 2>/dev/null | grep -E '^(Model name|Socket|Core|Thread|NUMA|CPU\(s\))' || true
    echo; numactl --hardware 2>/dev/null | head -12 || true
    echo; free -g 2>/dev/null || true
    echo; timeout 30 nvidia-smi --query-gpu=index,name,pci.bus_id,memory.used,memory.total,utilization.gpu --format=csv 2>/dev/null \
        || echo "nvidia-smi: not available or no answer in 30 s"
} >"$out/machine.txt"

summary="$out/summary.tsv"
[ -f "$summary" ] || printf 'job\tname\tstatus\texit\tseconds\tstart\tend\tload_before\tload_after\tcommit\tcommand\n' >"$summary"
# a job counts as passed only with the same commit and the same command
passed_before() {
    awk -F'\t' -v j="$1" -v c="$short" -v cmd="$2" '$1 == j && $10 == c && $11 == cmd { s = $3 } END { exit s != "ok" }' "$summary"
}
load1() { cut -d' ' -f1 /proc/loadavg 2>/dev/null || echo "?"; }

current=""
on_int() {
    echo; echo "interrupted during ${current:-setup}; rerun the same command to continue" >&2
    exit 130
}
trap on_int INT TERM

failed=0; ran=0; skipped=0
for i in "${!names[@]}"; do
    job="$(printf '%02d_%s' $((i + 1)) "${names[$i]}")"
    if [ "$rerun" = 0 ] && passed_before "$job" "${cmds[$i]}"; then
        echo "== $job: passed before at this commit, skipped"
        skipped=$((skipped + 1)); continue
    fi
    jd="$out/$job"
    if [ -d "$jd" ]; then rm -rf "$jd.prev"; mv "$jd" "$jd.prev"; fi
    mkdir -p "$jd"
    current="$job"
    {
        echo "name    : ${names[$i]}"
        echo "command : ${cmds[$i]}"
        echo "timeout : ${tmos[$i]}"
        echo "commit  : $sha"
        echo "env     : $(printf '%s' "${envs[$i]}" | tr '\n' ' ')"
    } >"$jd/job.txt"
    echo "== $job (timeout ${tmos[$i]}): ${cmds[$i]}"
    # every job starts from a clean copy of the commit (some jobs edit and build files in place)
    git -C "$src" checkout -q -f "$sha" && git -C "$src" clean -qfdx
    lb="$(load1)"; t0="$(date +%s)"; start="$(date '+%F %T')"
    set +e
    (
        exec 9>&-                                    # the lock stays with this script, not the job
        cd "$src"
        while IFS= read -r kv; do [ -n "$kv" ] && export "${kv?}"; done <<<"${envs[$i]}"
        if [ -n "${MACHINE_CONFIG:-}" ]; then    # configs/machines/<name>.yaml: node, CPUs, GPU; env lines still win
            menv="$("${PYTHON:-python3}" scripts/machine_config.py env "$MACHINE_CONFIG")" || exit 2
            eval "$menv"
            echo "machine : $MACHINE_CONFIG" >>"$jd/job.txt"
            while IFS= read -r kv; do [ -n "$kv" ] && export "${kv?}"; done <<<"${envs[$i]}"
        fi
        export JOB_DIR="$jd" QUEUE_COMMIT="$sha" MACHINE
        # shellcheck disable=SC1091
        source bench/pin.sh                          # exits here (job fails) if CORES is off the node
        export NUMA_NODE="${NUMA_NODE:-0}" CORES="${CORES:-}"
        echo "pin     : $pin_note" >>"$jd/job.txt"
        exec timeout --kill-after=60 "${tmos[$i]}" ${pin[@]+"${pin[@]}"} bash -c "${cmds[$i]}"
    ) >"$jd/output.txt" 2>&1 </dev/null
    rc=$?
    set -e
    t1="$(date +%s)"; la="$(load1)"
    case "$rc" in
        0) status=ok ;;
        124|137) status=timeout ;;
        *) status=fail ;;
    esac
    # files the job wrote into the worktree's results/ belong to this job; move them next to its output
    while IFS= read -r f; do
        [ -n "$f" ] || continue
        mkdir -p "$jd/files/$(dirname "${f#results/}")"
        mv "$src/$f" "$jd/files/${f#results/}"
    done < <(git -C "$src" ls-files --others -- results/ 2>/dev/null)
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$job" "${names[$i]}" "$status" "$rc" $((t1 - t0)) \
        "$start" "$(date '+%F %T')" "$lb" "$la" "$short" "${cmds[$i]}" >>"$summary"
    echo "   $status (exit $rc) after $((t1 - t0)) s; output: results/$qname/$job/output.txt"
    ran=$((ran + 1))
    if [ "$status" != ok ]; then
        failed=$((failed + 1))
        echo "   last lines:"; tail -n 5 "$jd/output.txt" | sed 's/^/     /'
        [ "$stop_on_fail" = 0 ] || { echo "stopping (--stop-on-fail)"; break; }
    fi
done
current=""

# ---- summary: the latest result of every job, ready to paste into the issue ----
{
    echo "### Queue \`$qname\` on $MACHINE, commit \`$short\`"
    echo
    echo "| Job | Status | Exit | Time | Load before / after |"
    echo "|---|---|---|---|---|"
    for i in "${!names[@]}"; do
        job="$(printf '%02d_%s' $((i + 1)) "${names[$i]}")"
        awk -F'\t' -v j="$job" '$1 == j { r = $0 } END {
            if (r == "") { print "| " j " | not run | | | |"; exit }
            split(r, a, "\t"); m = int(a[5] / 60); s = a[5] % 60
            printf "| %s | %s | %s | %dm%02ds | %s / %s |\n", a[1], a[3], a[4], m, s, a[8], a[9] }' "$summary"
    done
    echo
    echo "Ran $ran, skipped $skipped (passed before), failed $failed. Finished $(date '+%F %T')."
    echo "Outputs: \`results/$qname/<job>/output.txt\`; machine facts: \`results/$qname/machine.txt\`."
} >"$out/summary.md"
echo
cat "$out/summary.md"
[ "$failed" = 0 ]
