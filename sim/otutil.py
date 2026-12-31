"""Shared helpers for the programs of the book Optimal Transport.

Each program writes plain-text tables to ../data (read by the figures) and a file
of quoted numbers, ../data/num_lNN.tex (read by the text), so that every number
printed in the book comes from a run with a fixed seed.
"""
from pathlib import Path
import contextlib
import io
import runpy

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CODE = ROOT / "code"
DATA.mkdir(exist_ok=True)
CODE.mkdir(exist_ok=True)


def table(name, **cols):
    """Write equal-length columns to data/<name>.dat with a header row."""
    keys = list(cols)
    arr = np.column_stack([np.asarray(cols[k], dtype=float) for k in keys])
    with open(DATA / f"{name}.dat", "w", newline="\n") as f:
        f.write(" ".join(keys) + "\n")
        for row in arr:
            f.write(" ".join(f"{v:.6g}" for v in row) + "\n")


def hist(name, x, bins, lo, hi, weights=None):
    """Density histogram for a step plot: columns x (bin edges) and y.

    Heights are relative to ALL samples, including any outside [lo, hi], so the
    steps can be compared directly with a density curve.
    """
    h, edges = np.histogram(x, bins=bins, range=(lo, hi), weights=weights)
    total = len(x) if weights is None else np.sum(weights)
    dens = h / (total * (edges[1] - edges[0]))
    table(name, x=edges, y=np.append(dens, dens[-1]))


def sci(x, digits=2):
    """LaTeX scientific notation, for example 3.2\\times10^{-5}."""
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    m = round(x / 10.0**e, digits - 1)
    if abs(m) >= 10:
        m, e = m / 10, e + 1
    return f"{m:.{digits-1}f}\\times10^{{{e}}}"


def grouped(n):
    """Integer with thin-space separators, for example 12\\,400 (none below 10 000)."""
    n = int(round(n))
    return str(n) if abs(n) < 10000 else f"{n:,}".replace(",", "\\,")


class Numbers:
    """Collects the numbers a lesson quotes and writes them as LaTeX macros."""

    def __init__(self, tag):
        self.tag, self.items = tag, {}

    def set(self, key, value, fmt=".4g"):
        s = value if isinstance(value, str) else format(value, fmt)
        if s.startswith("-") and not s.strip("-0."):
            s = s[1:]                                     # no minus sign on a rounded zero
        self.items[f"{self.tag}.{key}"] = s
        return s

    def write(self):
        with open(DATA / f"num_{self.tag}.tex", "w", newline="\n") as f:
            for k, v in self.items.items():
                f.write(f"\\otset{{{k}}}{{{v}}}\n")
        print(self.tag, "; ".join(f"{k.split('.', 1)[1]}={v}" for k, v in self.items.items()))


def run_snippet(name):
    """Run code/<name>.py, save what it prints to code/<name>.out, return it."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        runpy.run_path(str(CODE / f"{name}.py"), run_name="__main__")
    out = buf.getvalue()
    (CODE / f"{name}.out").write_text(out, newline="\n")
    return out


def mean_se(x):
    """An average and its standard error."""
    x = np.asarray(x, dtype=float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


RAMP = np.array([[255, 255, 255], [205, 228, 226], [122, 182, 178], [23, 115, 110], [18, 58, 82], [10, 24, 46]], float)


def heat(name, M, top=None, power=1.0, scale=4):
    """Save the table M (values >= 0) as a picture: white for 0, dark blue for the largest value."""
    from PIL import Image
    v = np.clip(np.asarray(M, float) / (M.max() if top is None else top), 0, 1)**power * (len(RAMP) - 1)
    k = np.minimum(v.astype(int), len(RAMP) - 2)
    rgb = RAMP[k] + (v - k)[..., None] * (RAMP[k + 1] - RAMP[k])
    im = Image.fromarray(np.round(rgb).astype(np.uint8))
    im.resize((im.width * scale, im.height * scale), Image.NEAREST).save(DATA / f"{name}.png")
