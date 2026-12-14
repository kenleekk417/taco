# c_proj (toy repo for agent traces)

Small C library with one deliberate bug: `count_above` in `src/stats.c`
uses `>=` instead of `>`, so `make test` fails one check.
`src/work*.c` are filler units so `make -j` has parallel compile work.

Used by `bench/traces/toy_c.json`. Run every trace from a clean clone.
