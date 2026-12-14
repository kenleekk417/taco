# c_build: a mid-size C project for traces with long tools

toy_c builds and tests in about 2 s, a few percent of a session's decode time, so a tool-aware
scheduler has almost nothing to act on there. This project has the same kind of bug
(`count_above` uses `>=`), but its tools run for about a minute each:

- `make -j4`: generates `FILES` modules (`tools/gen.py`, deterministic, not committed) and
  compiles them at -O2, like a full build of a mid-size C project.
- `make test`: `SHARDS` test processes at once. Each streams three `MB`-MiB arrays `REPS` times,
  which is memory-bandwidth heavy: the kind of tool that slows CPU experts most (issue #3). Then
  the unit tests run.

`FILES` and `REPS` (make variables or environment) set the tool length, so the same trace can be
replayed with short or long tools. Measured times: `bench/measure_tools.py`.
