#!/usr/bin/env bash
# The one command on the measurement machine (issue #50). R5 runs only this, inside tmux:
#
#   bash bench/r5_run.sh --dry-run   # pull main, check push access, show what would run
#   bash bench/r5_run.sh             # run every pending queue, then publish each one
#
# The channel, so nobody has to read a comment thread:
#   request  a queue file in bench/queue/pending/<YYYY-MM-DD>[_<name>].txt, merged to main by PR
#            (format: bench/queue/README.md). Nothing else is needed from R5's side.
#   run      this script runs each pending queue with bench/run_queue.sh, oldest first.
#   result   for each queue, a branch results/<queue> with results/<queue>/ (summary, one folder per
#            job) and the queue file moved to bench/queue/done/, pushed, and a PR "results: <queue>"
#            with summary.md as its text (if gh is logged in; else the script prints the link).
#            The owner of each job reads its folder in that PR; R4 merges it.
# Before running anything it checks that it can push to the remote, so a missing login shows up at
# the start, not after a night of runs. A queue that ran but could not be published (results/<queue>/
# exists, not in git) is published on the next start without running it again. A published queue
# (results/.published/<queue>/) is skipped: to rerun failed jobs, put a new queue file (same lines,
# new name) in pending/.
#
# Settings: WORK (as for run_queue.sh), R5_RUN_REMOTE (default origin), R5_RUN_MAX_MB (files larger
# than this, default 50, stay on the machine and are listed in the PR), RUN_QUEUE and R5_RUN_NO_GH
# (tests only).
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
dry=0
for a in "$@"; do
    case "$a" in
        --dry-run) dry=1 ;;
        *) echo "usage: bash bench/r5_run.sh [--dry-run]" >&2; exit 2 ;;
    esac
done
remote="${R5_RUN_REMOTE:-origin}"
max_mb="${R5_RUN_MAX_MB:-50}"
runq="${RUN_QUEUE:-bash $REPO_DIR/bench/run_queue.sh}"

[ -z "$(git status --porcelain --untracked-files=no)" ] || {
    echo "this checkout has local changes; run_queue needs a clean main (git stash or git checkout .)" >&2; exit 2; }
git fetch -q "$remote"
git checkout -q main
git merge -q --ff-only "$remote/main" || { echo "main cannot fast-forward to $remote/main" >&2; exit 2; }

git worktree prune

# Push access first: a login problem must show up now, not after the night's runs.
if ! GIT_TERMINAL_PROMPT=0 git push --dry-run -q "$remote" "HEAD:refs/heads/results/_r5_check" >/dev/null 2>&1; then
    echo "cannot push to '$remote' ($(git remote get-url "$remote")). Fix this first:" >&2
    echo "  gh auth login && gh auth setup-git     (or an SSH key on GitHub and an ssh:// remote)" >&2
    exit 2
fi
gh_ok=0
if [ -z "${R5_RUN_NO_GH:-}" ] && command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then gh_ok=1; fi
[ "$gh_ok" = 1 ] || [ -n "${R5_RUN_NO_GH:-}" ] || \
    echo "note: gh is not logged in; results are pushed and the PR link is printed for you to open"

shopt -s nullglob
LC_ALL=C    # byte order of file names on every machine (r1 before r1b), R4 in #64
pending=(bench/queue/pending/*.txt)
todo=(); unpublished=()
for q in "${pending[@]}"; do
    n="$(basename "$q" .txt)"
    if [ -f "results/.published/$n/summary.md" ]; then
        echo "skip $n: already run and published"
    elif [ -f "results/$n/summary.md" ]; then
        if git ls-files --error-unmatch "results/$n/summary.md" >/dev/null 2>&1; then
            echo "skip $n: results already on main"
        else unpublished+=("$q"); fi
    else todo+=("$q"); fi
done
if [ ${#todo[@]} -eq 0 ] && [ ${#unpublished[@]} -eq 0 ]; then echo "nothing pending in bench/queue/pending/"; exit 0; fi
[ ${#unpublished[@]} -eq 0 ] || echo "ran but not published yet (publish only): ${unpublished[*]}"
[ ${#todo[@]} -eq 0 ] || echo "pending: ${todo[*]}"
if [ "$dry" = 1 ]; then
    [ ${#todo[@]} -eq 0 ] || for q in "${todo[@]}"; do $runq --dry-run "$q"; done
    exit 0
fi
if [ -t 1 ] && [ -z "${TMUX:-}" ] && [ -z "${STY:-}" ]; then
    echo "WARNING: not inside tmux; if this SSH session closes, the runs stop." >&2
    echo "  Better: tmux new -s run 'bash bench/r5_run.sh'   (detach: Ctrl-b d; back: tmux attach -t run)" >&2
fi

publish() {   # publish <queue file> <name> <exit code text>; returns 1 if the push failed
    local q="$1" n="$2" rc="$3" branch="results/$2" tmp big=() f rel body
    echo "=== $n: publishing"
    tmp="$(mktemp -d)"
    git worktree add -q -B "$branch" "$tmp/wt" "$remote/main"
    mkdir -p "$tmp/wt/results/$n" "$tmp/wt/bench/queue/done"
    while IFS= read -r -d '' f; do
        rel="${f#results/$n/}"
        if [ "$(wc -c <"$f")" -gt $((max_mb * 1024 * 1024)) ]; then big+=("$rel"); continue; fi
        mkdir -p "$tmp/wt/results/$n/$(dirname "$rel")"
        cp -p "$f" "$tmp/wt/results/$n/$rel"
    done < <(find "results/$n" -type f -print0)
    if [ -f "$tmp/wt/$q" ]; then git -C "$tmp/wt" mv "$q" "bench/queue/done/$n.txt"; fi
    body="$tmp/body.md"
    {
        echo "Results of \`$q\` (run by \`bench/r5_run.sh\`, $rc)."
        echo
        cat "results/$n/summary.md"
        if [ ${#big[@]} -gt 0 ]; then
            echo
            echo "Files over $max_mb MB, kept on the machine under results/.published/$n/: ${big[*]}"
        fi
    } >"$body"
    cp "$body" "$tmp/wt/results/$n/PR.md"
    git -C "$tmp/wt" add -A -f "results/$n" bench/queue
    git -C "$tmp/wt" commit -q -m "results: $n" -m "$(head -c 60000 "$body")"
    if ! GIT_TERMINAL_PROMPT=0 git -C "$tmp/wt" push -q -f "$remote" "$branch"; then
        echo "$n: push failed. The results stay in results/$n; fix the login and run" >&2
        echo "  bash bench/r5_run.sh again: it publishes them without running the queue again." >&2
        git worktree remove --force "$tmp/wt"; rm -rf "$tmp"
        return 1
    fi
    if [ "$gh_ok" = 1 ]; then
        gh pr create --head "$branch" --base main --title "results: $n" --body-file "$body" 2>/dev/null \
            || echo "PR for $branch exists already or could not be opened; branch pushed"
    else
        echo "pushed $branch; open the PR at: $(git remote get-url "$remote" | sed 's/\.git$//')/pull/new/$branch"
    fi
    git worktree remove --force "$tmp/wt"
    rm -rf "$tmp"
    # out of the way of the next pull, which brings results/$n from the merged PR
    mkdir -p results/.published && rm -rf "results/.published/$n" && mv "results/$n" "results/.published/$n"
}

rc_all=0
if [ ${#unpublished[@]} -gt 0 ]; then
    for q in "${unpublished[@]}"; do publish "$q" "$(basename "$q" .txt)" "run earlier, published now" || rc_all=1; done
fi
if [ ${#todo[@]} -gt 0 ]; then
    for q in "${todo[@]}"; do
        n="$(basename "$q" .txt)"
        echo "=== $n: running"
        set +e; $runq "$q"; rc=$?; set -e
        [ "$rc" -eq 0 ] || rc_all=1
        [ -f "results/$n/summary.md" ] || { echo "$n: no summary written (exit $rc); not published" >&2; rc_all=1; continue; }
        publish "$q" "$n" "exit $rc" || rc_all=1
    done
fi
exit $rc_all
