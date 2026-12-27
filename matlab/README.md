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
| `figures/` | figure drivers from the papers |
| `third_party/<source>/` | third-party files, unchanged, with a `NOTE.md` giving the licence; see `LICENSES.md` |
| `tests/` | `run_tests.m`, `dependency_check.m`, and the stored goldens in `tests/data/` |

## Requirements

MATLAB R2022a or later. Toolboxes used (from
`matlab.codetools.requiredFilesAndProducts`, checked by `tests/dependency_check.m`):

- Signal Processing Toolbox (`highpass`, `spectrogram`, `hilbert`)
- Wavelet Toolbox (`wthresh`)
- Statistics and Machine Learning Toolbox (`nanmedian`)
- Mapping Toolbox (`deg2km`)
- Parallel Computing Toolbox (only the parallel branch of jLab `sleptap`)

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
resampler (see below).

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

1. **Forward Radon with a zero lower band edge.** The original
   `forward_radon_freq_umd` (kept unchanged under `third_party/sacchi/`) writes
   the Hermitian mirror of the DC row one row past the padded length when
   `flow = 0`. MATLAB grows the spectrum, the inverse FFT runs on `L + 1`
   points and the rebuilt receiver functions are distorted (max relative
   difference 0.53 against the corrected form on the stored case). The new lab
   function `functions/forward_radon_freq.m` takes an optional last argument
   `mode`: `'corrected'` (default) is the clean form; `'as_run'` reproduces the
   growth and the as-run result. Both names match the Python package. The two
   modes agree when `flow > 0`.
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
