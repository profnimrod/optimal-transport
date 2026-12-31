# Optimal Transport: programs and data

The programs behind every simulated number and every figure made from data in

> Kurt A. Richardson, *Optimal Transport: From Piles of Sand to Generative AI*.
> The Shape of Chance, Volume IV. Emergent Publications, 2027.
> ISBN 979-8-955605-07-4 (paperback), 979-8-955605-08-1 (e-book).

The book explains the ideas. This repository lets a reader run the programs, change them and check
the results. It does not contain the text of the book.

## Getting started

Python 3.12 or later is needed. The published files were made with Python 3.13.18, NumPy 2.5.3,
SciPy 1.18.1 and Pillow 13.0.0. No graphics processor is used, and no special library for optimal
transport.

```
git clone https://github.com/profnimrod/optimal-transport.git
cd optimal-transport

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python code/sinkhorn.py            # a short listing, as printed in the book
python sim/l13_sinkhorn.py         # everything behind Lesson 13
python run_all.py                  # every program, about 16 minutes
python run_all.py --check          # the same in a temporary copy, compared with the files here
python sim/checks.py               # independent checks, a few seconds
```

`--check` shows that the numbers can be reproduced. It cannot show that they are right, since a wrong
program gives the same wrong answer every time. `sim/checks.py` therefore works out many of them again by
another route (a formula, a full list of possibilities, an integral to high precision), without using the
lesson programs, and compares the results with the numbers printed in the book.

Every random number comes from a generator with a fixed seed. With the versions above, on the same
kind of processor, the files are reproduced exactly. With others the numbers may differ slightly.
The networks of Lessons 20 and 21 are the most sensitive, because training repeats many thousands
of steps and small differences grow. Compare averages over several seeds, not single networks (see
Appendix D). `data/l21_runs.dat` holds the score of every single run of Lesson 21. The programs run
on a single processor core, whatever the computer has, so that the number of cores makes no difference.

## Where to start if you came for the generative models

[`code/tiny_flow.py`](code/tiny_flow.py) is a complete flow-matching model in about sixty lines of
NumPy: it learns the two moons and draws them from noise.
[`sim/l21_flowmatch.py`](sim/l21_flowmatch.py) trains eight more networks, half with random pairs of
noise and data and half with pairs chosen by optimal transport within each batch, measures how
many steps each needs, and tests whether they cover the data.
[`code/tiny_generator.py`](code/tiny_generator.py) trains a one-step generator with the sliced distance.

## What is here

| folder | contents |
|---|---|
| `sim/` | one program for each lesson; the independent checks (`checks.py`); two files that the programs share, `otutil.py` (writing tables and numbers) and `otnet.py` (the two moons, and a small network with its training rule); `title_motif.py` (the picture on the title page); and `repro_table.py` (the table of seeds) |
| `code/` | the short listings printed in the book (`.py`), each with the output it printed (`.out`) |
| `data/` | everything the programs wrote |
| `MANIFEST.md` | for every figure and every table of simulated numbers in the book: the program that made it and the file that holds the numbers |

In `data/`:

- `lNN_*.dat` are the tables behind the figures of Lesson NN: plain text, columns separated by spaces, names in the first line.
- `num_lNN.tex` hold the numbers quoted in the text, each as `\otset{name}{value}`. They are written for LaTeX, but can be read as they are.
- `*.png` are the pictures in Lessons 7, 13, 15 and 23. All of them were drawn by the programs.
- `repro_rows.tex` is the table of seeds in Appendix D, written by `sim/repro_table.py`.

## Lesson by lesson

| lesson | title | program | listings |
|---|---|---|---|
| 1 | A Pile of Sand and a Hole | [`l01_sand.py`](sim/l01_sand.py) |  |
| 2 | Matching Suppliers to Customers | [`l02_match.py`](sim/l02_match.py) | [`assign.py`](code/assign.py) |
| 3 | The Probability We Need | [`l03_probability.py`](sim/l03_probability.py) |  |
| 4 | Prices: The Other Side of the Problem | [`l04_prices.py`](sim/l04_prices.py) |  |
| 5 | Sorting Solves It | [`l05_sort.py`](sim/l05_sort.py) | [`sort_match.py`](code/sort_match.py) |
| 6 | A Distance between Distributions | [`l06_distance.py`](sim/l06_distance.py) | [`line_distance.py`](code/line_distance.py) |
| 7 | Moving Halfway | [`l07_halfway.py`](sim/l07_halfway.py) |  |
| 8 | Arrows, Landscapes and Area | [`l08_plane.py`](sim/l08_plane.py) |  |
| 9 | The Best Map Is a Gradient | [`l09_gradient.py`](sim/l09_gradient.py) |  |
| 10 | Bell Curves in the Plane | [`l10_bells.py`](sim/l10_bells.py) | [`bell_distance.py`](code/bell_distance.py) |
| 11 | Dividing a City among Its Shops | [`l11_city.py`](sim/l11_city.py) | [`city.py`](code/city.py) |
| 12 | Exact Methods | [`l12_exact.py`](sim/l12_exact.py) | [`auction.py`](code/auction.py) |
| 13 | A Little Blur Goes a Long Way | [`l13_sinkhorn.py`](sim/l13_sinkhorn.py) | [`sinkhorn.py`](code/sinkhorn.py) |
| 14 | Making the Sinkhorn Method Behave | [`l14_behave.py`](sim/l14_behave.py) | [`sinkhorn_log.py`](code/sinkhorn_log.py) |
| 15 | The Average of Several Shapes | [`l15_average.py`](sim/l15_average.py) | [`average_shapes.py`](code/average_shapes.py) |
| 16 | Samples, Dimensions and Slices | [`l16_samples.py`](sim/l16_samples.py) | [`sliced.py`](code/sliced.py) |
| 17 | When the Totals Do Not Match | [`l17_unequal.py`](sim/l17_unequal.py) | [`unequal.py`](code/unequal.py) |
| 18 | Transport as a Flow | [`l18_flow.py`](sim/l18_flow.py) | [`straight_flow.py`](code/straight_flow.py) |
| 19 | The Heat Equation Rolls Downhill | [`l19_downhill.py`](sim/l19_downhill.py) | [`falling_heat.py`](code/falling_heat.py) |
| 20 | Teaching a Generator | [`l20_train.py`](sim/l20_train.py) | [`tiny_generator.py`](code/tiny_generator.py) |
| 21 | Straight Roads from Noise to Data | [`l21_flowmatch.py`](sim/l21_flowmatch.py) | [`tiny_flow.py`](code/tiny_flow.py) |
| 22 | Comparing Data Sets | [`l22_datasets.py`](sim/l22_datasets.py) | [`two_samples.py`](code/two_samples.py) |
| 23 | Elsewhere | [`l23_elsewhere.py`](sim/l23_elsewhere.py) |  |
| 24 | Choosing and Checking | [`l24_case.py`](sim/l24_case.py) |  |

## Licence

MIT (see `LICENSE`). The text and figures of the book are not covered by it.
