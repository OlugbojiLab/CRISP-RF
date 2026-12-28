# Third-party licences in the MATLAB tree

One row per third-party file shipped under `third_party/` (15 files, plus the jLab licence file). The file header is
authoritative; this table records what the header says and, for files with no
licence statement, says so. Full licence texts: GPL-3.0
<https://www.gnu.org/licenses/gpl-3.0.txt>.

| file | source | licence (as stated in the file) | citation | why kept |
|---|---|---|---|---|
| `jlab/sleptap.m` | jLab (J.M. Lilly) | MIT (jLab v1.7.3, `jlab/jlab_license.m`) | Lilly, J.M. (2015–2023), jLab, doi:10.5281/zenodo.4547006 | multitaper tapers for every deconvolution |
| `jlab/anyany.m` | jLab (J.M. Lilly) | MIT (jLab v1.7.3) | Lilly, J.M., jLab | leaf helper of `sleptap` |
| `jlab/frac.m` | jLab (J.M. Lilly) | MIT (jLab v1.7.3) | Lilly, J.M., jLab | leaf helper of `sleptap` |
| `jlab/squared.m` | jLab (J.M. Lilly) | MIT (jLab v1.7.3) | Lilly, J.M., jLab | leaf helper of `sleptap` |
| `sacchi/radon3d_forward.m` | SAIG, M.D. Sacchi | GPL-3.0 or later (header) | Hampson (1986), J. CSEG 22, 44–55; Sacchi, SeismicLab | forward Radon operator used by SRTIS |
| `sacchi/radon3d_forward_adjoint.m` | SAIG, M.D. Sacchi | none stated in the file; same SAIG code family as `radon3d_forward.m`, treated as GPL-3.0 or later | Hampson (1986); Sacchi, SeismicLab | adjoint operator used by SRTFISTA |
| `sacchi/forward_radon_freq_umd.m` | SAIG, M.D. Sacchi | GPL-3.0 or later (header) | Hampson (1986); Sacchi, SeismicLab | as-run forward used by the Fig. 3 example and the forward golden |
| `sacchi/seismic.m` | SAIG, M.D. Sacchi | GPL-3.0 or later (header) | Sacchi, SeismicLab | blue-white-red colour map in Radon plots |
| `other/Matlab_TauP.m` | wrapper around TauP | none stated in the file; TauP is LGPL-3.0 | Crotwell, Owens & Ritsema (1999), TauP | event/phase matching in preprocessing |
| `other/irisFetch.m` | IRIS DMC | none stated in the file | IRIS DMC irisFetch | SAC/station download (Java class) |
| `other/readsac.m` | SAC/LLNL lineage | none stated in the file | SAC manual, LLNL | reads SAC files in preprocessing |
| `other/psvrotate.m` | lab/third party | none stated in the file | Rondenay (2009), Eq. 3 | P-SV rotation in preprocessing |
| `other/lqtrotate.m` | lab/third party | none stated in the file | Rondenay (2009), Eq. 3 | LQT rotation in preprocessing |
| `other/f_pws.m` | Vilhelm, Fischer, Alexa & Valenta (2022) | none stated in the file | Schimmel & Paulssen (1997), GJI 130, 497–505 | phase-weighted stack in `RFWigglePlot` |
| `other/jbfill.m` | MATLAB File Exchange lineage | none stated in the file | none in file | filled positive/negative wiggles |

## Replaced, not shipped

The nine CREWES files (`fftrl ifftrl filtspec gauss hilbm interpbl mwindow
padpow2 stat`) are not in this tree. Their behaviour is reproduced by the
`crisprf_*` functions in `functions/`, written from the equations, because the
CREWES header forbids redistribution and translation. The replacements match
the reference output to machine precision, except the resampler, which is a
general interpolator and differs by about 0.26 % (see `tests/run_tests.m`).

## Used to make goldens, not shipped

SeismicLab's current `forward_radon_freq.m` (M.D. Sacchi, SAIG; its header says
"SeismicLab is licensed under the MIT License") is the standard the default
`'corrected'` mode of `functions/forward_radon_freq.m` follows. The file is not
shipped: the upstream repository (msacchi/SeismicLab, checked 2026-12-27) has
no licence file, so the header statement is the only licence text available.
Its output on stored inputs is kept as `tests/data/seismiclab_forward_70km.mat`
and `tests/data/seismiclab_forward_oddnt.mat`, and both the MATLAB and the
Python tests compare against those goldens.

## Lab files that link GPL code

The lab-written code is GPL-3.0-or-later (`LICENSE`). These lab files call one
of the GPL-licensed Sacchi operators:
`functions/sparse_inverse_radon_data.m`, `functions/sparse_inverse_radon_fista.m`,
`functions/fistaTrace.m`, `functions/RadonPlot.m`, `workflow/b3_runCRISPRF.m`,
`figures/Fig3_RadonForward.m`.

## Lab files formerly filed as third-party

`functions/radon3d_pinv.m` was once grouped with the Sacchi files,
but its header says "Author: Tolulope Olugboji" and it has no licence
statement, so it is lab code and lives in `functions/`.

## Licence headers in lab files

`workflow/a0_setupparameters.m` and the files written for this release carry a
GPL-3.0-or-later notice. `figures/Fig3_RadonForward.m` carries an MIT-style
permission notice, which is kept. Lab files without a header are covered by
`LICENSE`.
