# Run queues: the only way to run on R5's server

Only R5 can log in to the measurement machine (#50). **A run request is a PR, a result is a PR.**
No requests in comments, no results pasted by hand, no waiting for replies.

| Step | Who | How |
|---|---|---|
| 1. Make the experiment one command, with a `--smoke` mode of a few minutes; dry-run it where you can | owner | PR to `main` |
| 2. Request a run: add `bench/queue/pending/<YYYY-MM-DD>_<name>.txt` (format below), check it with `bash bench/run_queue.sh --dry-run <file>` | owner | PR to `main`; R4 reviews and merges |
| 3. Run everything pending, in the evening, inside tmux | R5 | `bash bench/r5_run.sh` |
| 4. Results: branch `results/<queue>` and a PR `results: <queue>` with the summary; the queue file moves to `bench/queue/done/` | the script | automatic |
| 5. Read your job's folder in that PR. A failed job: fix it by PR, then request it again in a new queue file | owner | PR |
| 6. Merge the results PR | R4 | GitHub |

Pending queues run oldest first (by file name). Whatever is merged into `pending/` before R5 starts
runs that night, so check the total time of everything pending.

## R5: once, before the first run
1. A clean clone of this repo on the server, on `main`, that can push: `gh auth login`, then `gh auth setup-git`.
2. `$WORK/hybrimoe_env.sh` exists (`scripts/setup_hybrimoe.sh`) and sets `TOOL_BUILD_DIR` (the `tools` step makes it).
3. `bash bench/r5_run.sh --dry-run` prints the pending jobs and no error. It stops with "cannot push" if step 1 is missing.

## R5: each evening
```bash
tmux new -s run 'bash bench/r5_run.sh'     # detach: Ctrl-b d; check later: tmux attach -t run
```
Keep GPU 3 free of other jobs while it runs. Nothing else to do: the results PRs open themselves.
If a push fails at the end, the results stay on the machine; fix the login and run it again,
it publishes them without running the queue again.

## Owners: rules for a job
- Leave everything needed to debug it in `$JOB_DIR` (logs, config, the error), so a failure never needs a question to R5.
- Files over 50 MB stay on the machine and are listed in the results PR.
- A queue that ran is not run again (`results/<queue>/` or `results/.published/<queue>/` exists): request a rerun with a new file name.

`bash bench/run_queue.sh <file>` runs one queue file directly (what `r5_run.sh` calls).

## Format

```
# 2026-11-27: setup checks on R5's server. Comments only on their own line, starting with #
commit 1a2b3c4d

env MACHINE_CONFIG=r5
golden      | 30m | python scripts/generate_tokens.py < tests/golden/prompts.jsonl > $JOB_DIR/outputs.jsonl && python scripts/compare_tokens.py tests/golden/outputs.jsonl $JOB_DIR/outputs.jsonl
pytest      | 20m | python -m pytest -q

env CORES=0-7,20-27
cost_model  | 2h  | bash bench/cost_model.sh
```

| Line | Meaning |
|---|---|
| `commit <sha or branch>` | Once, before the first job. Every job runs this code, checked out in its own worktree (`$WORK/queue_src/<sha>`). A branch name means what is on GitHub now; a sha is safer for a queue that may run twice |
| `env KEY=VALUE` | Set for every job below it. Taken literally (no `$` expansion). A later `env` of the same key replaces it |
| `env MACHINE_CONFIG=r5` | Takes `NUMA_NODE`, `CORES`, `CUDA_DEVICE_ORDER`, `CUDA_VISIBLE_DEVICES`, `MACHINE` and `WORK` from `configs/machines/r5.yaml` for the jobs below it; the queue's own `env` lines still win. See `configs/machines/README.md` |
| `<name> \| <timeout> \| <command>` | One job. Name: letters, digits, `.`, `_`, `-`, unique in the file. Timeout as for `timeout(1)`: `90s`, `30m`, `2h`. The command runs in `bash -c` from the repository root of that commit |

Each job:
- starts from a clean copy of the commit (`git checkout -f` and `git clean -fdx`: some jobs edit and
  build files in place);
- runs under `bench/pin.sh`: one NUMA node (`NUMA_NODE`, default 0) and `CORES` (default: every CPU of
  that node). Both are exported, so the job's own `pin.sh` uses the same CPUs;
- sees `JOB_DIR` (its result folder; write extra files there), `QUEUE_COMMIT` and `MACHINE`;
- is stopped at its timeout (TERM, then KILL 60 s later); the queue goes on with the next job, unless
  `--stop-on-fail`.

## Output

Everything goes to `results/<queue name>/` in the checkout the queue was started from:

| File | Contents |
|---|---|
| `queue.txt` | The queue file as run |
| `machine.txt` | Commit, machine, logged-in users, load, CPUs, NUMA nodes, memory, GPUs at the start |
| `<NN>_<name>/output.txt` | Everything the job printed |
| `<NN>_<name>/job.txt` | Command, timeout, commit, env, CPUs and memory binding |
| `<NN>_<name>/files/` | Files the job wrote under `results/` (for example a sweep's CSV) |
| `summary.tsv` | One row per attempt: status (`ok`, `fail`, `timeout`), exit code, seconds, load before and after, commit, command |
| `summary.md` | The latest attempt of every job as a table (the text of the results PR) |

Rerunning the same queue skips jobs that already passed with the same commit and command (`--rerun`
runs them again; the old output moves to `<NN>_<name>.prev/`). Only one queue runs at a time on the
machine. Exit code 0 means every job passed.
