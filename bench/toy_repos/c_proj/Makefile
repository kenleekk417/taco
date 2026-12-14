CC      ?= gcc
CFLAGS  ?= -O2 -Wall
SRCS    := $(wildcard src/*.c)
OBJS    := $(SRCS:.c=.o)

all: test_stats

src/%.o: src/%.c src/stats.h
	$(CC) $(CFLAGS) -c $< -o $@

test_stats: $(OBJS) tests/test_stats.c
	$(CC) $(CFLAGS) $^ -o $@ -lm

test: test_stats
	./test_stats

clean:
	rm -f src/*.o test_stats

.PHONY: all test clean
