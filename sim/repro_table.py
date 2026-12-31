"""Appendix D. For every lesson: the program, the seeds of its random number generators and
the listings it runs, read from the programs themselves, and the versions of the software
that ran them. Run it after the lesson programs:  python sim/repro_table.py
"""
import platform
import re
from pathlib import Path

import numpy as np
import PIL
import scipy

from otutil import CODE, DATA, Numbers

SIM = Path(__file__).resolve().parent


def tex(s):
    return s.replace("_", r"\_")


def runs_of(seeds, least=4):
    """Seeds in increasing order, with a run of `least` or more in a row written 'a to b'."""
    seeds, out, i = sorted(set(map(int, seeds))), [], 0
    while i < len(seeds):
        j = i
        while j + 1 < len(seeds) and seeds[j + 1] == seeds[j] + 1:
            j += 1
        out += [f"{seeds[i]} to {seeds[j]}"] if j - i + 1 >= least else [str(s) for s in seeds[i:j + 1]]
        i = j + 1
    return ", ".join(out)


# seeds that a program hands to its own functions, where the pattern below cannot see them
PASSED = {"l20_train.py": ([5, 6, 2002, 2003], []), "l21_flowmatch.py": ([], ["2120"])}

rows = []
for f in sorted(SIM.glob("l[0-9][0-9]_*.py")):
    src = f.read_text()
    found = [e.strip() for e in re.findall(r"default_rng\(([^)]*)\)", src)]
    fixed = [e for e in found if e.isdigit()]
    derived = [e.split("+")[0].strip() for e in found if "+" in e]      # one seed for each case, from here on
    derived += [m for m in re.findall(r"default_rng\(\[(\d+), ", src)]     # a pair of numbers: this one and the case
    more = PASSED.get(f.name, ([], []))
    fixed, derived = fixed + more[0], sorted(derived + more[1])
    seeds = runs_of(fixed) + "".join(f", {s}$^{{+}}$" for s in derived)
    listings = list(dict.fromkeys(re.findall(r'run_snippet\("(\w+)"\)', src)))
    names = ", ".join(rf"\code{{{tex(x)}}}" for x in listings) if listings else "--"
    rows.append(f"{int(f.name[1:3])} & \\code{{{tex(f.name)}}} & {names} & {seeds or '--'}\\\\")
(DATA / "repro_rows.tex").write_text("\n".join(rows) + "\n")

own = [f"{p.stem}: {', '.join(re.findall(r'default_rng[(]([0-9]+)[)]', p.read_text()))}" for p in sorted(CODE.glob("*.py"))]
num = Numbers("repro")
num.set("python", platform.python_version())
num.set("numpy", np.__version__)
num.set("scipy", scipy.__version__)
num.set("pillow", PIL.__version__)
num.set("bitgen", type(np.random.default_rng(0).bit_generator).__name__)
num.set("programs", len(rows), "d")
num.set("listings", len(own), "d")
num.write()
print("\n".join(rows))
print("\n".join(own))
