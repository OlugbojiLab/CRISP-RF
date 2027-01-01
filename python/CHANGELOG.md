# Changelog

All notable changes to the `crisp-rf` package are recorded here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - unreleased

First release candidate for the v0.1 Python package. It ports the validated
MATLAB reference of the sparse Radon workflow for Ps receiver functions.

### Added

- `crisprf.decon`: multitaper Ps deconvolution with the named methods `mtc`,
  `mtc_p4_k3`, `etmt`, `etmt_damped`, `mtc_damped`, the single-event cores, the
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
  band (`-50, +50`) as default and the band of the Mosaic study
  (`-10, +300`) through `crisprf.presets`.
- `crisprf.radon`: the parabolic Radon operators `forward`, `adjoint`,
  `normal`, `least_squares` and the time-domain forward `forward_radon_freq`,
  plus the row-addressable `parabolic_kernel`.
- `crisprf.sparse`: SRTIS (`srtis`, `srtis_trace`), SRTFISTA (`fista`,
  `fista_trace`), the shrink steps and `pick_trough_by_penalty` (also `lambda_scan`).
- `crisprf.migrate`: moveout correction and stacking (`migrate_and_stack_rf`),
  phase-weighted stacking (`pws_stack`) and the migrated PWS panel (`mig_pws`).
- `crisprf.synth`: `synth_rf`, the GJI 2023 noise model `gji_noise` and the
  Gaussian weight `gauss`.
- `crisprf.times`: `get_q_t`, `travel_times_appx`, `calculate_arrival_times`
  (ObsPy TauP), `rayp_to_epi_dist` and `depth_conversion`.
- `crisprf.plot`: `wiggle_plot`, `radon_image` and `stack_panel`.
- `crisprf.presets`: per-paper parameter records with their evidence.
- The `mosaic` preset holds every setting of the Mosaic study. `filter_rf` and
  `crisprf run` take `station`, which looks up the penalty of that station. A
  preset setting that is not established raises an error that names it.
- MATLAB twins of notebooks 01, 02 and 03 in `matlab/examples/`.
- Five example notebooks: the rebuilt GJI Figures 3, 4 and S7; the 70-km
  synthetic; AU.KMBL step by step; three stations with a negative arrival near
  70 km; and raw waveforms through to a receiver function.
- The `fetch` extra installs ObsPy for `crisprf.fetch`.
- Tests against MATLAB R2022a goldens in `tests/data`, one file per core
  function.

### Fixed

Found in the review of the release candidate.

- `kdiag_mask` stops if `target` is not the deepest interface of the model. It
  kept the whole model before. The SRTIS comparison of notebook 08 was affected
  and has been run again: SRTIS has a trough at 16.6 s, but three are larger.
- `gather_from_stream` rotates with the true sensor azimuths. It exchanged the
  horizontals when the first azimuth was the larger number, for example 358 and
  88 degrees.
- `fetch_station_events` gets the sensor azimuths from the station service and
  writes them into the SAC headers. Channels 1 and 2 without one are not used.
- Events with different sample rates are brought to one sample interval, and the
  three components are read at the same absolute times.
- The download cache has one folder per station and request. Two stations that
  shared a `cache_dir` could read each other's records.
- `crisprf run` writes its record also when a download fails.

### Changed

- `crisprf run` and `filter_rf` rebuild receiver functions with `corrected` by
  default. Presets of published runs and the CN.ULM example keep `as_run`.

### Notes

- With SRTFISTA, the sign test of the mask reads the sparse model. It read the
  starting model before, whose cells can have the other sign.
- The data files of the examples have names that say what they hold; see
  `examples/data/README.md`.
- The deconvolution method `mtc_kmbl` is now `mtc_p4_k3`, because the AU.KMBL
  gather was made with `P = 2.5`, `K = 2`.
- `forward_radon_freq` defaults to `mode="corrected"`, which follows
  SeismicLab's current `forward_radon_freq` (M.D. Sacchi, MIT): padding to
  `4 * 2**ceil(log2(nt))` and a separate mirror loop, so no row is written past
  the padded length. The `"as_run"` mode keeps the older padding and an
  indexing slip in the inverse FFT of the original MATLAB routine and
  reproduces published results made with a lower band edge of 0 Hz.
- `pick_trough_by_penalty` takes the same `mode` argument, with the same default.
- The version is read from `src/crisprf/_version.py`; `pyproject.toml` and
  `crisprf.__version__` both take it from there.

### Not yet included

- A PyPI release and a published container image.
- The full station data behind the published single-station examples; the
  notebooks use cut-down gathers that keep the same processing chain.
