# measurements

Each table is printed by a seeded script in `bench/`. `python bench/run_all.py` runs all of them
except the real arm, `bench/figure.py` and `bench/ring.py` draw the pictures in the README. The
simulated camera has 0.05 deg / 0.5 mm of noise unless it says otherwise.

## spread of the rotation axes

12 shots, 150 trials per row. (`bench/conditioning.py`)

```
axis cone  spread  condition  residual eR2  true rot err  true t err
deg          0..1                      deg           deg          mm
60          0.824        1.6        0.0731        0.0264       0.368
20          0.689        1.7        0.0735        0.0274       0.341
5           0.301        3.1        0.0739        0.0317       0.407
2           0.118        5.1        0.0744        0.0400       0.539
1           0.044        9.3        0.0747        0.0520       0.732
0.5         0.014       18.8        0.0750        0.0608       1.236
0.2         0.003       49.1        0.0751        0.0755       2.862
```

## one shared axis

8 shots, 12 seeds, no noise at all. (`bench/degeneracy.py`)

```
method         rot median  rot worst  |dt| along  |dt| perp  residual
                      deg        deg          mm         mm   max |r|
tsai              99.0333     161.51        23.9   3.86e+01  2.49e-01
tsai_filtered     99.0333     161.51        23.9   2.27e+01  2.51e-01
park              94.6828     161.77        23.9   3.46e+01  2.20e-01
horaud           112.5355     162.90        23.9   4.99e+01  2.44e-01
andreff            0.0000       0.00        23.9   9.12e-14  9.55e-16
daniilidis         0.0000       0.00      1228.4   7.54e-13  1.93e-15
```

Andreff and Daniilidis return the exact rotation and lose only the translation along the axis. What
the others return does not satisfy the equation. Park's rotation and the 1228 mm are decided by
rounding, another machine prints other numbers there.

Dornaika and Horaud's method needs the quaternion signs sorted out first. Without that it returns
`R_X` 180 deg out on 181 of 200 clean 12-shot sessions. Li's puts rotations and lengths into one least
squares, where the length unit acts as a weight, and breaks down once the lengths are inflated by 1e9.
(`tests/test_pose_solvers.py`)

## error bar

15 shots, 400 runs, and 0.02 deg / 0.1 mm of noise on the robot. (`bench/covariance.py`)

```
case                            NEES      claimed   actual    understated  verdict
                                target 6  1-sig mm  1-sig mm           by
AX=ZB   sigma as given             13.09     0.194     0.298        1.54x  overconfident
AX=ZB   sigma transported           5.85     0.252     0.247        0.98x     consistent
AX=XB   sigma as given            210.28     0.050     0.297        5.93x  overconfident
AX=XB   transported, (J'WJ)^-1     44.17     0.093     0.247        2.65x  overconfident
AX=XB   transported, sandwich       5.83     0.252     0.247        0.98x     consistent
```

## broken sessions

A valid motion turns through the same angle on both sides whatever the mount is, so `check` compares
the two pose streams without solving anything. (`bench/faults.py`)

```
                   angle rms  of expected  check says
                         deg
clean                  0.071         1.0x                  -
one flipped shot       5.956        84.2x  screw_incongruent
two shots swapped     30.919       437.3x  screw_incongruent
one frame dropped     67.488       954.4x  screw_incongruent
```

The last row is the common one: `glob()` sorts `img_10` before `img_2`, and the poses and the
images go out of step.

After the solve, the residuals are held against the noise you stated:

```
                            chi2/dof  trustworthy
right noise, clean shots         1.2         True
noise stated 10x too small     118.4        False
one flipped shot              8997.6        False
wrong mount flag            122440.1        False
```

## flipped boards

When the detector picks the wrong one of a checkerboard's two poses, the board turns by 48 deg here
and moves by 0.0000 mm. `pnp.solve_planar_pnp` returns both poses with the ratio of their errors.
(`bench/outliers.py`)

```
outliers  least sq  msac   better by  caught  false alarm
                mm     mm
0%           0.310  0.295       1.1x       -           2%
10%         34.872  0.302     115.5x    100%           1%
20%         63.597  0.325     195.7x    100%           2%
30%         73.106  0.361     202.7x    100%           2%
40%         86.790  0.419     206.9x    100%           5%
50%         95.328  0.432     220.5x    100%           5%
```

The threshold is a chi-square quantile under your stated noise. `relabel_flips` goes over the shots and
swaps in the mirror pose where the two pose streams agree better with it.

## held-out shots

`metrics.holdout` fits on some shots and predicts the camera pose on the others. 40 sessions, five
folds each. (`bench/holdout.py`)

```
shots  rot in   rot out  gap     t in    t out   gap     gap>1
           deg      deg       x      mm      mm       x
10     0.07115  0.09436  1.3299  0.7475  1.0158  1.3583  40/40
20     0.08193  0.09328  1.1383  0.8100  0.9353  1.1545  40/40
40     0.08437  0.08969  1.0630  0.8421  0.9013  1.0706  40/40
```

On the 88 real shots the gap is 1.01x in rotation and 1.06x in translation, at 0.35 deg and 4.3 mm.
(`bench/real_arm.py`)

## the next shot

`planning.greedy_plan` ranks candidate views by the log-determinant of the Fisher information.
Against random shots, 8 out of a pool of 100, it won 27 of 40 trials. (`bench/planning.py`)

```
                 rotation  translation
                      deg           mm
planned  median   0.02974       0.4126
random   median   0.03842       0.5264
ratio               0.774        0.784
```

One planned shot added to a ten-shot turntable without noise, three seeds:

```
seed  rank now  rank after  condition after
          of 6        of 6
0            5           6             4.23
3            5           6             5.37
7            5           6             4.94
```

## the real arm

```bash
pip install opencv-python-headless    # to find the corners, once
python bench/usda.py                  # 37 MB into bench/data
python bench/real_arm.py
```

At the default 0.05 deg / 0.5 mm `solve` warns that the residuals are larger than the noise explains.
They fit 4.4 times that, 0.22 deg / 2.2 mm. Two calibrations from 20 different shots each, 40 pairs:

```
case                            NEES      claimed   actual    understated
                                target 6  1-sig mm  1-sig mm           by
AX=ZB   sigma as given              26.6      7.08     13.59        1.92x
AX=ZB   sigma transported            9.8      6.98      6.16        0.88x
AX=XB   sigma as given             647.7      1.56     12.61        8.06x
AX=XB   transported, (J'WJ)^-1      97.5      2.21      6.16        2.79x
AX=XB   transported, sandwich        9.8      6.98      6.16        0.88x
AX=ZB   one sigma per axis           7.2      6.54      6.17        0.94x
AX=ZB   no sigma given               4.4     15.30      8.57        0.56x
```

The camera's error is 0.30, 0.17 and 0.04 deg about the board's x, y and z. The sixth row takes one
sigma per axis from the residuals and passes them as `cam_cov`. In the last row no noise is stated and
`solve` takes it from the residuals of each set of 20 shots.

How far apart the two calibrations land, rms:

```
                              20 shots        40 shots
                                   deg    mm       deg    mm
tsai                             0.379  21.6     0.261  15.8
park                             0.379  21.6     0.260  15.8
horaud                           0.624  22.9     0.402  17.7
andreff                          0.347  27.7     0.238  20.1
daniilidis                       0.453  25.6     0.282  16.6
shah                             0.379  20.4     0.261  14.9
li                               0.357  21.1     0.246  14.2
dornaika                         0.379  20.4     0.261  14.9
rigcal.solve, noise stated       0.296  15.1     0.222  12.0
rigcal.solve, no noise given     0.391  21.0     0.259  14.3
```

Shots picked by `greedy_plan` from one half of the session against random ones from the same half,
as distance to the calibration from the other half:

```
shots  planned    random     planned won
       median mm  median mm
5           14.5       26.4        33/40
8           11.2       21.3        30/40
12          10.1       13.9        28/40
```

The same 88 images with the corners found in three ways, `cornerSubPix` with a half window of 7 or
5 px and `findChessboardCornersSB`:

```
corners   median  worst         focal       x      y     z
              px            px          px     mm    mm    mm
subpix 7   0.120  0.18 image24   1082 +- 9   -8.6  -1.2  -1.4
subpix 5   0.123  1.45 image56  1080 +- 14  -11.1   0.5   1.3
sector     0.080  0.14 image54   1059 +- 6  -18.6  -6.8  39.3
```

In the middle row two corners under the clip of the clipboard landed 8 px out in image56, and `msac`
throws that shot out.

Against the table in [Tabb and Ahmad Yousef's paper](https://arxiv.org/abs/1907.12425), Shah's method
leaves 0.297 deg of rotation residual here and 0.332 there, Li's 0.305 and 0.348. Dornaika and
Horaud's leaves 0.297 here and 19.5 there. With the quaternion signs as Eigen's conversion returns
them it leaves 24.7 here.
