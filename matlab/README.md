# CRISP-RF MATLAB tree

MATLAB reference implementation of CRISP-RF (Clean Receiver-function Imaging
using SParse Radon Filters), the method of Olugboji, Zhang, Carr, Ekmekci &
Cetin (2023), *Geophys. J. Int.* 236, 748–763, doi:10.1093/gji/ggad447, and of
the crustal extension of Zhang & Olugboji (2024), *BSSA*,
doi:10.1785/0120230254.

This tree is the public MATLAB code reorganised so that it runs without the
nine CREWES routines and ships only the third-party functions the kept examples
call. Tested with MATLAB R2022a (9.12.0.1927505) on macOS.

## Folders

| folder | holds |
|---|---|
| `functions/` | lab-written functions: preprocessing, deconvolution, masks, SRTIS/SRTFISTA solvers, migration, plotting helpers, and the `crisprf_*` replacements for the CREWES routines |
| `workflow/` | the a0 → a1 → b1 → b2 → b3 station workflow and its wrapper |
| `examples/` | the MATLAB twins of Python notebooks 01, 02 and 03 (Supplementary Figures 12 to 15 of the Mosaic study) |
| `figures/` | figure scripts from the papers |
| `third_party/<source>/` | third-party files, unchanged, with a `NOTE.md` giving the licence; see `LICENSES.md` |
| `tests/` | `run_tests.m`, `dependency_check.m`, and the stored goldens in `tests/data/` |

## Python counterparts

The Python package ports this tree module by module. The table names the
MATLAB source of each Python module, so a reader can compare the two.

| MATLAB | Python module |
|---|---|
| `functions/MTCRF*.m`, `costaper.m`, `stackwithovlpRFs.m` | `crisprf.decon` |
| `functions/sac2matv3.m`, `dataresample.m`, `shftwndo.m`, `rotateWaveforms.m`, `psvrotate.m`, `lqtrotate.m` | `crisprf.preprocess` |
| `functions/getEqData.m`, `matchEvents.m`, `fetchSingleStaData.m` (Java `irisFetch`) | `crisprf.fetch` (ObsPy replaces `irisFetch`) |
| the bin section of `MTCRF_ET.m` | `crisprf.bins` |
| `functions/KdiagMask.m`, `KdiagMask2.m` | `crisprf.mask` |
| `functions/sparse_inverse_radon_*.m`, `srtis*.m`, `fistaTrace.m` | `crisprf.sparse` |
| `functions/pick_trough_by_penalty.m` | `crisprf.sparse` |
| `functions/synthRF.m`, `gjiNoise.m` | `crisprf.synth` |
| `functions/width_along_streak.m`, `fit_crust_from_multiples.m` | the same names in notebooks 02 and 03 |
| `functions/migrateAndStackRF.m`, `pws_stack.m`, `migPWS.m` | `crisprf.migrate` |

Two example notebooks are new in the Python package: notebook 00 rebuilds the
published Figures 3, 4 and S7 from `figures/Fig3_RadonForward.m` and the
paper's parameters, and notebook 06 runs raw waveforms through preprocessing,
bins and extended-time deconvolution.

## Requirements

MATLAB R2022a or later. Toolboxes used (from
`matlab.codetools.requiredFilesAndProducts`, checked by `tests/dependency_check.m`):

- Signal Processing Toolbox (`highpass`, `spectrogram`, `hilbert`)
- Wavelet Toolbox (`wthresh`)
- Statistics and Machine Learning Toolbox (`nanmedian`)
- Mapping Toolbox (`deg2km`)
- Parallel Computing Toolbox (the parallel branch of jLab `sleptap`, and optional
  in two of the examples)

The static checker also reports Deep Learning Toolbox, Robust Control Toolbox
and Polyspace Bug Finder; no call to a function from those products exists in
the tree, so those are over-reports from name collisions in `irisFetch.m` and
`sleptap.m`.

## Running the tests

```
cd matlab
matlab -batch "run('tests/run_tests.m')"
matlab -batch "run('tests/dependency_check.m')"
```

`run_tests.m` checks every solver, both forward-Radon modes, migration, the
phase-weighted stack, every deconvolution variant and the clean-room
replacements against the goldens in `tests/data/`. It prints the maximum
relative error for each case and exits with an error if any case fails. The
tree adds no path outside `matlab/`.

Tolerances: `1e-10` for the exact linear operators, `1e-6` for FFT-based and
iterative steps, `1e-12` for elementwise arithmetic, and `3e-3` for the
resampler (see below). The default forward mode is checked against goldens
made by SeismicLab's own `forward_radon_freq` (`tests/data/seismiclab_forward_*.mat`,
`1e-12`). The SeismicLab file itself is not shipped: the upstream repository
(msacchi/SeismicLab, checked 2026-12-27) has no licence file, so the MIT
statement in its file headers is all the licence text there is.

## Running the examples

Each script reads the data of its Python twin in `../python/examples/data/`,
calls only functions of this tree, draws one figure into `examples/out/`, and
ends with a table that compares the result with the study. It stops with an
error if a value is out of range.

| script | what it shows | time |
|---|---|---|
| `example_01_synthetic_70km_thin_crust.m` | a 70-km discontinuity and a null model, at 20 penalties and in ten noise draws | about 50 minutes |
| `example_02_srtis_step_by_step_KMBL.m` | one station with SRTIS and with SRTFISTA | about 5 minutes |
| `example_03_shallow_real_KOM_PSA00_SRDT.m` | a negative arrival near 70 km at three stations | about 35 minutes |

```
matlab -batch "run('examples/example_02_srtis_step_by_step_KMBL.m')"
```

Scripts 01 and 03 run four fits at the same time if the Parallel Computing
Toolbox is installed, and one by one if it is not. Change `workers` at the top.
Each fit needs up to 5 GB of memory. The names start with `example_` because
MATLAB cannot run a script whose name starts with a digit.

## Running the station workflow

`workflow/a0_setupparameters.m` reads the base data folder from the environment
variable `CRISPRF_BASE`; if it is unset it uses the parent of this `matlab/`
folder. The data subfolders (`2_Data/...`, `MTCRF/`) are relative to that base.
No host name, server path or personal path is stored in the tree.

## The nine CREWES routines are replaced

`stat`, `fftrl`, `ifftrl`, `filtspec`, `gauss`, `hilbm`, `mwindow`, `padpow2`
and `interpbl` are not shipped. Their callers use:

| CREWES | replacement | note |
|---|---|---|
| `stat` | `crisprf_tshift` | band-limited fractional shift; matches the reference to 3e-16 |
| `fftrl`, `ifftrl` | `crisprf_rfft`, `crisprf_irfft` | one-sided spectrum, exact round trip |
| `padpow2` | `crisprf_padpow2` | power-of-two zero pad |
| `gauss` | `crisprf_gauss` | exact |
| `interpbl` | `crisprf_resample` | general interpolator; differs from the reference by about 0.26 %, which is inside the 0.3 % allowed |

`filtspec`, `hilbm` and `mwindow` are only reached inside `stat`; the band-pass
and taper they build are part of `crisprf_tshift`.

## Known faults (documented, not changed)

1. **An indexing slip in the inverse FFT of the forward Radon routine.** The
   original `forward_radon_freq_umd` (kept unchanged under
   `third_party/sacchi/`) writes the mirror of the zero-frequency row one row
   past the padded length when `flow = 0`. MATLAB adds the row without a
   warning and the inverse FFT runs on `L + 1` points instead of `L`. The Radon
   models are not affected. The rebuilt receiver functions are, and the effect
   grows with time into the trace (largest difference at any one sample 0.48 of
   the corrected peak, 0.53 of the `as_run` peak, on the stored 70-km synthetic). The lab function
   `functions/forward_radon_freq.m` takes an optional last argument `mode`:
   `'corrected'` (default) pads to `4*2^nextpow2(nt)` and mirrors in a separate
   loop, following SeismicLab's current `forward_radon_freq` (M.D. Sacchi, MIT
   licence), so no row is written past the padded length; `'as_run'` keeps the
   older padding and the slip and reproduces published results. Both names
   match the Python package. Above `flow = 0` the slip is absent, so the modes
   then differ only by the padding (the lower band edge lands on a slightly
   different frequency).
   `figures/Fig3_RadonForward.m` has one `mode` switch: the default
   `'corrected'` gives the standard forward, `'as_run'` gives the published
   figure.
2. **Standard `MTCRF` damping depends on data units.** `MTCRF_se` adds `So`,
   the complex noise spectrum of the last taper (an amplitude), to `SZZ` (a
   power). Scaling all inputs by a constant therefore changes the result, and
   for data in counts the method is nearly undamped. Reproduced as run; see the
   `mtc` method docstring in the Python package.
3. **The P-to-s extended-time core has no noise term.** `MTCRF_ET_se`
   accumulates the noise spectrum `So` over windows and tapers and then resets
   it to zero before the denominator, so `HR = SZR ./ SZZ`. Reproduced as run;
   the damped variants `MTCRF_ET_damped` and `MTCRF_ET_se_damped` keep the
   noise power and add it (`S0 = nscale * sum_k |So_k|^2`).

## What does not run as shipped

- `figures/Fig3_RadonForward.m` needs six lab helpers that are absent from the
  public repo (`ricker`, `gauswvlet`, `phsrot`, `get_q_m_t`, `plot_data`,
  `stacks`). They are not in the tree and were not rebuilt. The script is kept
  for reference; its Radon synthesis and plotting are otherwise complete.
- `workflow/a2_visualizeData.m` needs jLab `mspec` for its Z-R coherence panel.
  `mspec` is not shipped (its closure is about 15 jLab plotting files); the
  panel is skipped with a warning when `mspec` is absent.
- `third_party/other/Matlab_TauP.m` calls four TauP helpers that are not
  shipped, and `irisFetch.m` is a Java class that needs the IRIS Java library.
  The Python port uses `obspy.taup` and ObsPy FDSN instead.

## Licence

The lab-written MATLAB code in this folder is free software under the GNU
General Public License, version 3 or later (`LICENSE`). Copyright (c) 2023-2026
Olugboji Lab, University of Rochester. Several solvers call the GPL-licensed
Sacchi Radon operators. `figures/Fig3_RadonForward.m` keeps the permission
notice in its header. Files under `third_party/` keep their own licences; see
`LICENSES.md`. The Python package in `../python/` is separate and MIT licensed.
