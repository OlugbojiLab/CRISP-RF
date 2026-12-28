# Changelog

All notable changes to the `crisp-rf` package are recorded here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - unreleased

First release candidate for the v0.1 Python package. It ports the validated
MATLAB reference of the sparse Radon workflow for Ps receiver functions.

### Added

- `crisprf.decon`: multitaper Ps deconvolution with the named methods `mtc`,
  `mtc_kmbl`, `etmt`, `etmt_damped`, `mtc_damped`, the single-event cores, the
  Slepian tapers, the cosine low-pass and the overlapping-bin stack.
- `crisprf.preprocess`: `Gather`, detrend, resample, high-pass, SNR, window
  shift, ZNE to ZRT rotation, P-SV and LQT rotation, trace selection and the
  `_allComp` reader and writer.
- `crisprf.fetch`: an ObsPy FDSN client for events, stations and
  three-component waveforms, with the event and arrival selection of the
  reference workflow.
- `crisprf.bins`: distance edges, slowness at the edges, event counts and the
  `BinTable` used by the deconvolution.
- `crisprf.mask`: the diagonal curvature mask (`kdiag_mask`), with the GJI
  band (`-50, +50`) as default and the Mosaic as-run band
  (`-10, +300`) through `crisprf.presets`.
- `crisprf.radon`: the parabolic Radon operators `forward`, `adjoint`,
  `normal`, `least_squares` and the time-domain forward `forward_radon_freq`,
  plus the row-addressable `parabolic_kernel`.
- `crisprf.sparse`: SRTIS (`srtis`, `srtis_trace`), SRTFISTA (`fista`,
  `fista_trace`), the shrink steps and the `lambda_scan` post-processing.
- `crisprf.migrate`: moveout correction and stacking (`migrate_and_stack_rf`),
  phase-weighted stacking (`pws_stack`) and the migrated PWS panel (`mig_pws`).
- `crisprf.synth`: `synth_rf`, the GJI 2023 noise model `gji_noise` and the
  Gaussian weight `gauss`.
- `crisprf.times`: `get_q_t`, `travel_times_appx`, `calculate_arrival_times`
  (ObsPy TauP), `rayp_to_epi_dist` and `depth_conversion`.
- `crisprf.plot`: `wiggle_plot`, `radon_image` and `stack_panel`.
- `crisprf.presets`: per-paper parameter records with their evidence.
- Five example notebooks: the rebuilt GJI Figures 3, 4 and S7; the 70-km
  synthetic; AU.KMBL step by step; three stations with a negative arrival near
  70 km; and raw waveforms through to a receiver function.
- The `fetch` extra installs ObsPy for `crisprf.fetch`.
- Tests against MATLAB R2022a goldens in `tests/data`, one file per core
  function.

### Notes

- `forward_radon_freq` defaults to `mode="corrected"`, which follows
  SeismicLab's current `forward_radon_freq` (M.D. Sacchi, MIT): padding to
  `4 * 2**ceil(log2(nt))` and a separate mirror loop, so no row is written past
  the padded length. The `"as_run"` mode keeps the older padding and an
  indexing slip in the inverse FFT of the original MATLAB routine and
  reproduces published results made with a lower band edge of 0 Hz.
- `lambda_scan` takes the same `mode` argument, with the same default.
- The version is read from `src/crisprf/_version.py`; `pyproject.toml` and
  `crisprf.__version__` both take it from there.

### Not yet included

- A PyPI release and a published container image.
- The full station data behind the published single-station examples; the
  notebooks use cut-down gathers that keep the same processing chain.
