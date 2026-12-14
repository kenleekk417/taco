# Agent tool workloads (R5)

Agent sessions alternate between model turns and tool calls. The tools here are
real CPU work (build, test, search) so the scheduler has something to share
cores with.

## Layout

| Path | What |
|---|---|
| `toy_repos/c_proj/` | Tiny C project with one planted bug (`>=` should be `>` in `count_above`). Smoke test for the driver. |
| `traces/toy_c.json` | 5-turn session on the toy repo: build, test (fails), grep, fix + rebuild, test (passes). |
| `manybugs/` | Scripts to build real C bug scenarios from ManyBugs as Docker images and time them. |
| `results/tool_times.csv` | Measured tool times. Rows from `desktop-wsl` are trial runs only; paper numbers come from devbox. |

## Trace format

```json
{
  "session": "toy_c",
  "repo": "bench/toy_repos/c_proj",
  "turns": [
    {"user": "...", "tool": {"cmd": "make -j4", "cwd": "bench/toy_repos/c_proj", "est_seconds": 2.1}}
  ]
}
```

- `tool` may be `null` for a turn with no tool call.
- `cwd` is relative to the repo root.
- `est_seconds` is a measured time on devbox (placeholder until measured). The
  scheduler may use it or ignore it.
- Every `user` message must be long (aim for 25+ words). Prompts under 24 tokens
  after the chat template make the model output token id 0 (tests/golden README).

## ManyBugs scenarios

Source: ManyBugs (Le Goues et al., TSE 2015) via the BugZoo Docker recipes,
https://github.com/squaresLab/ManyBugs. We do not vendor it; clone it next to
this repo.

```bash
git clone --depth 1 https://github.com/squaresLab/ManyBugs.git ~/ManyBugs
bash bench/manybugs/build_scenario.sh gzip-bug1       # ~10-30 min first time (builds Perl)
bash bench/manybugs/build_scenario.sh libtiff-bug1
MACHINE=devbox CPUS=0-11 bash bench/manybugs/measure.sh libtiff-bug1 3 1 4 8 >> bench/results/tool_times.csv
```

Our one change to the upstream recipe: the scenario tarball is downloaded on the
host and `COPY`ed in, because the old Ubuntu in the container rejects the UMass
site's current TLS certificate. `build_scenario.sh` writes a patched copy of
`Dockerfile.bug`; the ManyBugs clone is left untouched.

Scenarios are listed in `manybugs/scenarios.csv`. To add one, take `scenario`
(and `perl`, if any) from `<project>/<project>.bugzoo.yml` in the clone.

## Trial numbers (desktop, not devbox)

| Scenario | make -j1 | make -j4 |
|---|---|---|
| gzip-bug1 | 0.9 s | 0.3 s |
| libtiff-bug1 | 6.3 s | 2.1 s |

Both scale about 3x from 1 to 4 cores. Both are still short; a 10-60 s tool
needs a larger project (e.g. ManyBugs python or php).
