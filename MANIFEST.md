# Where every figure and every table of simulated numbers comes from

The names in the last column of the second table are the names in the file, without the `lNN.` in front.
Numbers in the running text are in the same files. Lesson 21 also saves the score of every single training
run in `data/l21_runs.dat`. `sim/checks.py` works out many of these numbers again by another route.

## Figures

| figure | drawn from | program | data |
|---|---|---|---|
| 1.1 | `l01_pile` | [`l01_sand.py`](sim/l01_sand.py) | `data/l01_pile.dat`, `data/l01_slicep.dat`, `data/l01_sliceq.dat` |
| 1.2 | `l01_plans` | no data: drawn by hand or from a formula |  |
| 1.3 | `l01_cross` | [`l01_sand.py`](sim/l01_sand.py) | `data/l01_cross.dat` |
| 1.4 | `l01_random` | [`l01_sand.py`](sim/l01_sand.py) | `data/l01_random.dat`, `data/num_l01.tex` |
| 2.1 | `l02_trio` | no data: drawn by hand or from a formula |  |
| 2.2 | `l02_table` | no data: drawn by hand or from a formula |  |
| 2.3 | `l02_tree` | no data: drawn by hand or from a formula |  |
| 3.1 | `l03_cdf` | [`l03_probability.py`](sim/l03_probability.py) | `data/l03_exp.dat`, `data/l03_expq.dat` |
| 3.2 | `l03_pairs` | [`l03_probability.py`](sim/l03_probability.py) | `data/l03_pairs.dat` |
| 4.1 | `l04_prices` | no data: drawn by hand or from a formula |  |
| 4.2 | `l04_shift` | [`l04_prices.py`](sim/l04_prices.py) | `data/l04_shift.dat` |
| 5.1 | `l05_uncross` | no data: drawn by hand or from a formula |  |
| 5.2 | `l05_cdfs` | [`l05_sort.py`](sim/l05_sort.py) | `data/l05_dens.dat`, `data/l05_map.dat` |
| 6.1 | `l06_blocks` | [`l06_distance.py`](sim/l06_distance.py) | `data/l06_blocks.dat` |
| 6.2 | `l06_two` | [`l06_distance.py`](sim/l06_distance.py) | `data/l06_narrow.dat`, `data/l06_wide.dat` |
| 7.1 | `l07_paths` | [`l07_halfway.py`](sim/l07_halfway.py) | `data/l07_mix.dat`, `data/l07_move.dat` |
| 7.2 | `l07_stations` | [`l07_halfway.py`](sim/l07_halfway.py) | `data/l07_stations.dat` |
| 7.3 | `l07_pictures` | [`l07_halfway.py`](sim/l07_halfway.py) | `data/l07_bright.png`, `data/l07_dull.png`, `data/l07_hbright.dat`, `data/l07_hdull.dat`, `data/l07_hmoved.dat`, `data/l07_moved.png` |
| 8.1 | `l08_vectors` | no data: drawn by hand or from a formula |  |
| 8.2 | `l08_landscape` | [`l08_plane.py`](sim/l08_plane.py) | `data/l08_arrows.dat` |
| 8.3 | `l08_matrix` | [`l08_plane.py`](sim/l08_plane.py) | `data/l08_square.dat` |
| 9.1 | `l09_match` | [`l09_gradient.py`](sim/l09_gradient.py) | `data/l09_match.dat`, `data/l09_random.dat` |
| 9.2 | `l09_lines` | no data: drawn by hand or from a formula |  |
| 9.3 | `l09_ellipse` | [`l09_gradient.py`](sim/l09_gradient.py) | `data/l09_ellipse.dat` |
| 10.1 | `l10_path` | no data: drawn by hand or from a formula |  |
| 10.2 | `l10_ring` | [`l10_bells.py`](sim/l10_bells.py) | `data/l10_ring.dat` |
| 11.1 | `l11_city` | [`l11_city.py`](sim/l11_city.py) | `data/l11_fair.tex`, `data/l11_near.tex` |
| 12.1 | `l12_loops` | no data: drawn by hand or from a formula |  |
| 13.1 | `l13_jump` | [`l13_sinkhorn.py`](sim/l13_sinkhorn.py) | `data/l13_jump.dat` |
| 13.2 | `l13_plans` | [`l05_sort.py`](sim/l05_sort.py), [`l13_sinkhorn.py`](sim/l13_sinkhorn.py) | `data/l05_map.dat`, `data/l13_plan_a.png`, `data/l13_plan_b.png`, `data/l13_plan_c.png` |
| 14.1 | `l14_bias` | [`l14_behave.py`](sim/l14_behave.py) | `data/l14_bias.dat`, `data/num_l14.tex` |
| 14.2 | `l14_three` | no data: drawn by hand or from a formula |  |
| 15.1 | `l15_row` | [`l15_average.py`](sim/l15_average.py) | `data/l15_ot0.png`, `data/l15_ot1.png`, `data/l15_ot2.png`, `data/l15_ot3.png`, `data/l15_ot4.png`, `data/l15_px0.png`, `data/l15_px1.png`, `data/l15_px2.png`, `data/l15_px3.png`, `data/l15_px4.png` |
| 15.2 | `l15_three` | [`l15_average.py`](sim/l15_average.py) | `data/l15_s0.png`, `data/l15_s1.png`, `data/l15_s2.png`, `data/l15_three.png`, `data/l15_threepx.png` |
| 16.1 | `l16_rates` | [`l16_samples.py`](sim/l16_samples.py) | `data/l16_rates.dat` |
| 16.2 | `l16_slices` | [`l16_samples.py`](sim/l16_samples.py) | `data/l16_clouds.dat`, `data/l16_slice*.dat` |
| 16.3 | `l16_shadows` | no data: drawn by hand or from a formula |  |
| 17.1 | `l17_shift` | [`l17_unequal.py`](sim/l17_unequal.py) | `data/l17_full.dat`, `data/l17_left.dat`, `data/l17_leftb.dat`, `data/l17_part.dat` |
| 17.2 | `l17_limit` | [`l17_unequal.py`](sim/l17_unequal.py) | `data/l17_limit.dat` |
| 18.1 | `l18_cell` | no data: drawn by hand or from a formula |  |
| 18.2 | `l18_paths` | [`l18_flow.py`](sim/l18_flow.py) | `data/l18_straight.dat`, `data/l18_wavy.dat`, `data/num_l18.tex` |
| 18.3 | `l18_fade` | [`l18_flow.py`](sim/l18_flow.py) | `data/l18_fade.dat` |
| 19.1 | `l19_heat` | [`l19_downhill.py`](sim/l19_downhill.py) | `data/l19_heat.dat` |
| 19.2 | `l19_well` | [`l19_downhill.py`](sim/l19_downhill.py) | `data/l19_energy.dat`, `data/l19_well.dat`, `data/num_l19.tex` |
| 20.1 | `l20_critic` | [`l20_train.py`](sim/l20_train.py) | `data/l20_critic.dat` |
| 20.2 | `l20_moons` | [`l20_train.py`](sim/l20_train.py) | `data/l20_gen0.dat`, `data/l20_gen1.dat`, `data/l20_gen2.dat`, `data/l20_gen3.dat`, `data/l20_real.dat`, `data/l20_small10.dat` |
| 21.1 | `l21_two` | [`l21_flowmatch.py`](sim/l21_flowmatch.py) | `data/l21_bent.dat`, `data/l21_roads.dat`, `data/l21_straight.dat` |
| 21.2 | `l21_cover` | [`l21_flowmatch.py`](sim/l21_flowmatch.py) | `data/l21_cover_a.dat`, `data/l21_cover_b.dat`, `data/l21_cover_p.dat` |
| 21.3 | `l21_moons` | [`l21_flowmatch.py`](sim/l21_flowmatch.py) | `data/l21_ot_1.dat`, `data/l21_ot_2.dat`, `data/l21_ot_8.dat`, `data/l21_ot_paths.dat`, `data/l21_rand_1.dat`, `data/l21_rand_2.dat`, `data/l21_rand_8.dat`, `data/l21_rand_paths.dat` |
| 22.1 | `l22_null` | [`l22_datasets.py`](sim/l22_datasets.py) | `data/l22_null.dat`, `data/num_l22.tex` |
| 22.2 | `l22_design` | no data: drawn by hand or from a formula |  |
| 22.3 | `l22_labels` | [`l22_datasets.py`](sim/l22_datasets.py) | `data/l22_bal_moved0.dat`, `data/l22_bal_moved1.dat`, `data/l22_bal_new0.dat`, `data/l22_bal_new1.dat`, `data/l22_bal_old0.dat`, `data/l22_bal_old1.dat`, `data/l22_turn_moved0.dat`, `data/l22_turn_moved1.dat`, `data/l22_turn_new0.dat`, `data/l22_turn_new1.dat` |
| 23.1 | `l23_echo` | [`l23_elsewhere.py`](sim/l23_elsewhere.py) | `data/l23_misfit.dat`, `data/l23_pulse.dat` |
| 23.2 | `l23_cells` | [`l23_elsewhere.py`](sim/l23_elsewhere.py) | `data/l23_cells_bal.dat`, `data/l23_cells_unb.dat`, `data/l23_monday.dat`, `data/l23_wednesday.dat` |
| 23.3 | `l23_colour` | [`l23_elsewhere.py`](sim/l23_elsewhere.py) | `data/l23_*.png` |
| 23.4 | `l23_shapes` | no data: drawn by hand or from a formula |  |
| 24.1 | `l24_chart` | no data: drawn by hand or from a formula |  |

## Tables of simulated or computed numbers

| section | program | file | names |
|---|---|---|---|
| 3.5 | [`l03_probability.py`](sim/l03_probability.py) | `data/num_l03.tex` | `pair.ind`, `pair.ord`, `pair.rev` |
| 6.4 | [`l06_distance.py`](sim/l06_distance.py) | `data/num_l06.tex` | `bell.kl1`, `bell.kl2`, `bell.kl3`, `bell.tv1`, `bell.tv2`, `bell.tv3` |
| 9.1 | [`l09_gradient.py`](sim/l09_gradient.py) | `data/num_l09.tex` | `dist.cross`, `dist.md`, `dist.msq`, `rand.cross`, `rand.md`, `rand.msq` ... |
| 12.3 | [`l12_exact.py`](sim/l12_exact.py) | `data/num_l12.tex` | `mem1000`, `mem10000`, `mem100000` |
| 14.3 | [`l14_behave.py`](sim/l14_behave.py) | `data/num_l14.tex` | `cold1`, `cold2`, `cold3`, `cold4`, `cold5`, `warm1` ... |
| 14.6 | [`l14_behave.py`](sim/l14_behave.py) | `data/num_l14.tex` | `one.div`, `one.ot`, `one.otqq`, `one.travel`, `one.travelqq` |
| 15.4 | [`l15_average.py`](sim/l15_average.py) | `data/num_l15.tex` | `chk.f1`, `chk.f2`, `chk.f3`, `chk.r1`, `chk.r2`, `chk.r3` ... |
| 16.1 | [`l16_samples.py`](sim/l16_samples.py) | `data/num_l16.tex` | `first1`, `first10`, `first2`, `first3`, `first5`, `last1` ... |
| 16.3 | [`l16_samples.py`](sim/l16_samples.py) | `data/num_l16.tex` | `ten.diff100`, `ten.diff1000`, `ten.same100`, `ten.same1000` |
| 17.2 | [`l17_unequal.py`](sim/l17_unequal.py) | `data/num_l17.tex` | `pen10.cost`, `pen10.sent`, `pen24.cost`, `pen24.sent`, `pen30.cost`, `pen30.sent` |
| 17.3 | [`l17_unequal.py`](sim/l17_unequal.py) | `data/num_l17.tex` | `full.bad`, `full.rms`, `full.used`, `full.x`, `full.y`, `long.bad` ... |
| 19.5 | [`l19_downhill.py`](sim/l19_downhill.py) | `data/num_l19.tex` | `dt1`, `dt2`, `dt3`, `dt4`, `law100`, `law200` ... |
| 21.7 | [`l21_flowmatch.py`](sim/l21_flowmatch.py) | `data/num_l21.tex` | `fool.ot1.cov`, `fool.ot1.near`, `fool.ot1.sd`, `fool.ot1.up`, `fool.point.cov`, `fool.point.near` ... |
| 21.8 | [`l21_flowmatch.py`](sim/l21_flowmatch.py) | `data/num_l21.tex` | `ot.bend`, `ot.w1`, `ot.w16`, `ot.w16se`, `ot.w1se`, `ot.w2` ... |
| 22.5 | [`l22_datasets.py`](sim/l22_datasets.py) | `data/num_l22.tex` | `large.each`, `large.exact`, `large.mean`, `large.sliced`, `same.each`, `same.exact` ... |
| 22.6 | [`l22_datasets.py`](sim/l22_datasets.py) | `data/num_l22.tex` | `bal.bell`, `bal.ideal`, `bal.known`, `bal.none`, `bal.soft`, `odd.bell` ... |
| 22.6 | [`l22_datasets.py`](sim/l22_datasets.py) | `data/num_l22.tex` | `odd.bell`, `odd.bell.r0`, `odd.bell.r1`, `odd.known`, `odd.known.r0`, `odd.known.r1` ... |
| 24.5 | [`l24_case.py`](sim/l24_case.py) | `data/num_l24.tex` | `case.hi`, `case.lo`, `case.new`, `case.p`, `case.phi`, `case.plo` ... |
