# Mid-size C project for agent traces with long tools (bench/traces/build_c.json).
#   make -j4    full build: generates FILES modules (tools/gen.py) and compiles them at -O2
#   make -j4 test  SHARDS test processes (one make target each, so -jN runs N at once, like
#               `make -j check` or `ctest -j`), each a memory-bandwidth-heavy triad (MB, REPS)
#               followed by the unit tests. The -jN in the command is how a tool-aware scheduler
#               sees how many cores the tool uses (r1b, #79: a bare `make test` got 1 core).
# FILES and REPS set how long the tools run. Measure with bench/measure_tools.py.
CC      ?= gcc
CFLAGS  ?= -O2 -Wall
FILES   ?= 160
SHARDS  ?= 4
MB      ?= 256
REPS    ?= 400
PYTHON  ?= python3

GEN     := $(shell $(PYTHON) tools/gen.py $(FILES))
OBJS    := $(GEN:.c=.o) src/stats.o

all: test_main

src/gen/%.o: src/gen/%.c
	$(CC) $(CFLAGS) -c $< -o $@

# stats.c is the file the agent edits: always recompile it and relink (one small file and a link),
# so an edit made in the same second as the last build is never missed (make compares whole-second
# times on some systems).
src/stats.o: src/stats.c src/stats.h FORCE
	$(CC) $(CFLAGS) -c $< -o $@

test_main: $(OBJS) tests/test_main.c FORCE
	$(CC) $(CFLAGS) $(filter-out FORCE,$^) -o $@

SHARD_IDS := $(shell seq 0 $$(($(SHARDS) - 1)))

test: $(addprefix shard-,$(SHARD_IDS))

shard-%: test_main
	@MB=$(MB) REPS=$(REPS) ./test_main $*

clean:
	rm -rf src/gen src/*.o test_main

FORCE:

# shard-N is not .PHONY: make skips pattern rules for phony targets; no file shard-N ever exists.
.PHONY: all test clean FORCE
