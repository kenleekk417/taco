#!/usr/bin/env python3
"""Write src/gen/: FILES modules of generated arithmetic that take a while to compile at -O2
(an agent's full build of a mid-size C project), plus all.c and gen.h that tie them together.

    python3 tools/gen.py 160     # called by the Makefile; prints the .c files to compile

Deterministic: the same FILES gives the same files. A file is written only when its content
changes, so make rebuilds only what changed.
"""
import os
import sys

FUNCS, TERMS = 32, 60


def write(path: str, text: str) -> None:
    try:
        with open(path) as fh:
            if fh.read() == text:
                return
    except FileNotFoundError:
        pass
    with open(path, "w") as fh:
        fh.write(text)


def module(m: int) -> str:
    out = ['#include "gen.h"']
    for f in range(FUNCS):
        body = []
        for t in range(TERMS):
            a, b, c = (m * 7 + f * 13 + t * 3) % 29 + 1, (f + t) % 17 + 2, (m + t) % 11 + 1
            body.append(f"    x = (x * {a}u + (x >> {c % 7 + 1}) ^ {b * 2654435761 % 4294967291}u)"
                        f" + (y += x % {b}u);")
        out.append(f"static unsigned f{f}(unsigned x, unsigned y) {{\n" + "\n".join(body)
                   + "\n    return x ^ y;\n}")
    calls = " + ".join(f"f{f}(s + {f}u, {m}u)" for f in range(FUNCS))
    out.append(f"unsigned mod_{m:04d}(unsigned s) {{ return {calls}; }}")
    return "\n".join(out) + "\n"


def main() -> None:
    files = int(sys.argv[1]) if len(sys.argv) > 1 else 160
    os.makedirs("src/gen", exist_ok=True)
    paths = []
    for m in range(files):
        path = f"src/gen/mod_{m:04d}.c"
        if not os.path.exists(path):
            write(path, module(m))
        paths.append(path)
    write("src/gen/gen.h", "unsigned gen_all(unsigned s);\n")
    write("src/gen/all.c", '#include "gen.h"\n'
          + "".join(f"unsigned mod_{m:04d}(unsigned);\n" for m in range(files))
          + "unsigned gen_all(unsigned s) {\n    unsigned r = 0;\n"
          + "".join(f"    r ^= mod_{m:04d}(s);\n" for m in range(files)) + "    return r;\n}\n")
    print(" ".join(["src/gen/all.c"] + paths))


if __name__ == "__main__":
    main()
