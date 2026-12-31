"""Lesson 7. Moving halfway, averaging, and matching the brightness of pictures."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.stats import norm
from otutil import DATA, Numbers, table

num = Numbers("l07")
x = np.linspace(-6, 7, 261)
P = lambda m, s: norm.pdf(x, m, s)
mix, mov = {}, {}
for k, t in enumerate((0, 0.25, 0.5, 0.75, 1.0)):
    mix[f"t{k}"] = (1 - t) * P(-3, 0.6) + t * P(3, 1.0)
    mov[f"t{k}"] = P(-3 + 6 * t, 0.6 + 0.4 * t)
table("l07_mix", x=x, **mix); table("l07_move", x=x, **mov)
num.set("half.mixsd", np.sqrt(0.5 * (9 + 0.36) + 0.5 * (9 + 1)), ".2f")

# ---- three stations: arrival times in the morning
t = np.linspace(5.5, 11.5, 301)
m, s = np.array([7.0, 8.0, 9.5]), np.array([0.3, 0.5, 0.4])
D = [norm.pdf(t, *v) for v in zip(m, s)]
table("l07_stations", t=t, a=D[0], b=D[1], c=D[2], mix=np.mean(D, axis=0), bary=norm.pdf(t, m.mean(), s.mean()))
num.set("st.mean", m.mean(), ".2f"); num.set("st.sd", s.mean(), ".1f")
num.set("st.mixsd", np.sqrt(np.mean(s**2) + m.var()), ".2f")

# ---- a dull picture and a bright one, both made by formula
rng = np.random.default_rng(701)
h, w = 150, 225
yy, xx = np.mgrid[0:h, 0:w] / h


def ridge(level, rough, seed_sigma):
    r = gaussian_filter(rng.standard_normal(w), seed_sigma, mode="wrap")
    return level + rough * r / r.std()


def scene(sky, hills, sun):
    img = sky + 0.10 * yy
    img = img + sun * np.exp(-((xx - 1.05)**2 + (yy - 0.24)**2) / (2 * 0.07**2))
    for (lev, rough, sig, val) in hills:
        r = ridge(lev, rough, sig)
        img = np.where(yy > r[None, :], val + 0.10 * (yy - r[None, :]), img)
    tex = gaussian_filter(rng.standard_normal((h, w)), 1.2)
    return img + 0.012 * tex / tex.std()


bright = np.clip(scene(0.70, [(0.50, 0.05, 14, 0.45), (0.68, 0.05, 9, 0.24), (0.86, 0.03, 6, 0.06)], 0.25), 0, 1)
rng = np.random.default_rng(702)
dull = np.clip(0.40 + 0.22 * (scene(0.62, [(0.55, 0.06, 18, 0.48), (0.72, 0.04, 8, 0.30), (0.88, 0.03, 5, 0.12)], 0.35) - 0.4), 0, 1)


def match(src, ref):
    """Send the k-th darkest pixel of src to the brightness of the k-th darkest pixel of ref."""
    out = np.empty(src.size)
    out[np.argsort(src.ravel(), kind="stable")] = np.sort(ref.ravel())
    return out.reshape(src.shape)


moved = match(dull, bright)
assert np.unique(dull).size == dull.size      # no ties in the dull picture before rounding, as its caption says
for name, im in (("dull", dull), ("bright", bright), ("moved", moved)):
    Image.fromarray(np.round(255 * im).astype(np.uint8)).resize((3 * w, 3 * h), Image.NEAREST).save(DATA / f"l07_{name}.png")
    H, e = np.histogram(im, bins=50, range=(0, 1), density=True)
    table(f"l07_h{name}", x=e, y=np.append(H, H[-1]))
s0, s1 = np.sort(dull.ravel()), np.sort(bright.ravel())
num.set("pic.w1", np.mean(np.abs(s0 - s1)), ".3f")
num.set("pic.lo", s0[int(0.05 * s0.size)], ".2f"); num.set("pic.hi", s0[int(0.95 * s0.size)], ".2f")
num.set("pic.blo", s1[int(0.05 * s1.size)], ".2f"); num.set("pic.bhi", s1[int(0.95 * s1.size)], ".2f")
num.write()
