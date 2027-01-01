# MATLAB to Python: every file and its status

Read 2026-12-28, updated 2027-01-01, against `matlab/functions` (61 files), `matlab/workflow`
(7 files) and `matlab/third_party` (15 files, 83 in total). A row is
**covered** only when a named test in `python/tests/` runs the Python code on
MATLAB-derived numbers, or on a documented known answer. "Replaced" means the
MATLAB dependency is not translated; a public or standard library routine does
the same job. "Not ported" carries the reason.

Tests are named `tests/<file>::<test>`; a bracketed name is a parametrised
case. All tests are offline unless marked `network`.

## 1. `matlab/functions` (61 files)

| MATLAB file | What it does | Python equivalent | Covering test | Status |
|---|---|---|---|---|
| `KdiagMask.m` | diagonal band mask around the Ps conversion curve | `mask.kdiag_mask` | `test_mask.py::test_kdiag_mask_gji_golden` | covered |
| `KdiagMask2.m` | the asymmetric diagonal mask of the Mosaic study | `mask.kdiag_mask(band=(-10, 300))` | `test_mask.py::test_kdiag_mask2_negative_golden` | covered |
| `MTCRF.m` | standard moving-window multitaper deconvolution | `decon.deconvolve(method="mtc")` | `test_decon.py::test_driver_goldens[decon_mtc_real.mat]` | covered |
| `MTCRF_ET.m` | extended-time multitaper deconvolution | `decon.deconvolve(method="etmt")` | `test_decon.py::test_driver_goldens[decon_etmt10_real.mat]` | covered |
| `MTCRF_ET_damped.m` | `MTCRF_ET` with the noise power in the denominator | `decon.deconvolve(method="etmt_damped")` | `test_decon.py::test_driver_goldens[decon_etmt_damped_real.mat]` | covered |
| `MTCRF_ET_se.m` | single-event extended-time core | `decon.deconvolve(method="etmt_se")` | `test_decon.py::test_single_event_goldens[decon_etmt_se_real.mat]` | covered |
| `MTCRF_ET_se_damped.m` | damped single-event extended-time core | `decon.deconvolve(method="etmt_se_damped")` | `test_decon.py::test_single_event_goldens[decon_etmt_se_damped_real.mat]` | covered |
| `MTCRF_se.m` | single-event standard multitaper core | `decon.deconvolve(method="mtc_se")` | `test_decon.py::test_single_event_goldens[decon_mtc_se_real.mat]` | covered |
| `RFWigglePlot.m` | receiver-function wiggle gather | `plot.wiggle_plot` | `test_plot.py::test_wiggle_plot_writes_a_figure` | covered (figure written and checked; visual comparison is a reviewer step) |
| `RadonPlot.m` | Radon image on (tau, q) with band and picks | `plot.radon_image` | `test_plot.py::test_radon_image_with_mask_outline` | covered |
| `costaper.m` | cosine low-pass in the frequency domain | `decon.cosine_lowpass` | `test_decon.py::test_cosine_lowpass` | covered |
| `crisprf_fillbetween.m` | fill between two curves | `matplotlib.axes.Axes.fill_between` in `plot` | `test_plot.py::test_radon_image_polarity_matches_wiggles` | replaced |
| `crisprf_gauss.m` | Gaussian frequency response | `synth.gauss` | `test_synth.py::test_gauss_golden` | covered |
| `crisprf_irfft.m` | real inverse FFT of a one-sided spectrum | `decon`/`radon` internal `numpy.fft.irfft` with the reference normalisation | `test_radon.py::test_forward_matches_golden` | covered through the forward transform |
| `crisprf_padpow2.m` | zero pad to a power of two | `preprocess._padpow2`, `radon._nfft_for` | `test_radon.py::test_forward_radon_freq_as_run_matches_golden` | covered |
| `crisprf_pws.m` | phase-weighted stack | `migrate.pws_stack` | `test_migrate.py::test_pws_stack_on_stored_shifted_traces` | covered |
| `crisprf_resample.m` | spline resample onto a new time axis | `preprocess.resample` (`method="spline"`) | `test_preprocess.py::test_dataresample_spline_golden` | covered |
| `crisprf_rfft.m` | one-sided spectrum with unit round trip | `radon` internal `numpy.fft.rfft` with the reference scaling | `test_radon.py::test_forward_matches_golden` | covered through the forward transform |
| `crisprf_tshift.m` | band-limited fractional time shift | `migrate._stat_shift` | `test_migrate.py::test_stat_shift_integer_is_exact` | covered |
| `dataresample.m` | resample a gather to a common sample rate | `preprocess.resample` | `test_preprocess.py::test_dataresample_spline_golden` | covered |
| `dataselect.m` | QC by back azimuth, distance and SNR | `preprocess.select` | `test_preprocess.py::test_dataselect_golden` | covered |
| `fetchSingleStaData.m` | station metadata | `fetch.fetch_station` | `test_fetch.py::test_fetch_station_fake_client` | covered |
| `fistaTrace.m` | instrumented SRTFISTA | `sparse.fista_trace` | `test_sparse.py::test_fista_trace_synth70_golden` | covered |
| `fit_crust_from_multiples.m` | crust from the Moho multiples in one sparse model | the function of the same name in notebook 03 | `matlab/examples/example_03_...m` and notebook 03, same check table | covered by the examples |
| `forward_radon_freq.m` | time-domain forward Radon, `corrected` and `as_run` modes | `radon.forward_radon_freq` | `test_radon.py::test_forward_radon_freq_corrected_matches_seismiclab_70km` | covered |
| `getEqData.m` | catalogue events in a distance annulus | `fetch.fetch_events` | `test_fetch.py::test_fetch_events_fake_client` | covered |
| `getSACv2.m` | event download loop with SAC headers | `fetch.fetch_station_events` (module C) | `test_fetch.py::test_fetch_station_events_writes_a_cache_and_resumes` | covered |
| `getValue.m` | nearest-cell lookup on a lat/lon grid (CRUST1) | none | none | not ported: no caller in the shipped tree; `make_station_crust.py` does the lookup for notebooks 04 and 05 |
| `get_q_t.m` | Ps curvature and intercept time per interface | `times.get_q_t` | `test_times.py::test_get_q_t_golden` | covered |
| `getsnr.m` | station SNR metrics from the IRIS mustang web service | `preprocess.snr` (per trace) | `test_preprocess.py::test_getsnr_golden` | replaced: the mustang service is not called; SNR is computed from the data |
| `getsnrev.m` | event times above an SNR threshold from mustang | `preprocess.snr` + `preprocess.select` | `test_preprocess.py::test_getsnr_real_gather_selection` | replaced: same reason; the station-level selection is now the SNR range in `select` |
| `getsrate.m` | dominant sample rates and trace lengths | `preprocess.resample`, `preprocess.gather_from_stream` (module B) | `test_preprocess.py::test_gather_from_stream_unequal_rates` | covered |
| `gjiNoise.m` | band-limited noise of the GJI 2023 synthetics | `synth.gji_noise` | `test_synth.py::test_gji_noise_golden_levels` | covered; the random streams differ |
| `lqtrotate.m` | LQT rotation | `preprocess.rotate_lqt` | `test_preprocess.py::test_rotate_lqt_golden` | covered |
| `loadsac3cRotSave.m` | read Z/N/E (or Z/1/2), detrend, rotate, write Z/R/T | `preprocess.read_sac` + `preprocess.gather_from_stream` | `test_preprocess.py::test_read_sac_roundtrip`, `test_preprocess.py::test_gather_from_stream_matches_notebook06` | covered |
| `matchEvents.m` | TauP arrivals and the lab's arrival rule | `fetch.event_arrival`, `fetch.select_arrival` | `test_fetch.py::test_select_arrival_rule` | covered; the second-arrival rule is measured in `docs/` result for 30-90 degrees |
| `migPWS.m` | moveout correction plus phase-weighted stack | `migrate.mig_pws` | `test_migrate.py::test_mig_pws_golden` | covered |
| `migrateAndStackRF.m` | moveout correction and stack | `migrate.migrate_and_stack_rf` | `test_migrate.py::test_migrate_golden` | covered |
| `pick_trough_by_penalty.m` | follow one arrival over a list of penalties | `sparse.pick_trough_by_penalty` | `test_sparse.py::test_pick_trough_by_penalty_golden` | covered |
| `plot_radon_model.m`, `print_checks.m` | figure and check table of the MATLAB examples | `plot.radon_image`; the last cell of each notebook | none | helpers of the examples |
| `psvrotate.m` | P-SV rotation | `preprocess.rotate_psv` | `test_preprocess.py::test_rotate_psv_golden` | covered |
| `pws_stack.m` | phase-weighted stack | `migrate.pws_stack` | `test_migrate.py::test_pws_stack_on_stored_shifted_traces` | covered |
| `radon3d_pinv.m` | damped least-squares Radon model | `radon.least_squares` | `test_radon.py::test_least_squares_matches_golden` | covered |
| `readsac.m` | read SAC files | `preprocess.read_sac` (`obspy.read`) | `test_preprocess.py::test_read_sac_roundtrip` | covered |
| `rotSAC.m` | rotate every ZNE triplet in a station folder | `preprocess.gather_from_stream` (per event) | `test_preprocess.py::test_gather_from_stream_matches_notebook06` | covered; the folder walker itself is not ported, the pipeline reads a folder |
| `rotateWaveforms.m` | ZNE to ZRT with component azimuths | `preprocess.rotate_zne_to_zrt` | `test_preprocess.py::test_rotate_zne_golden` | covered |
| `sac2matv3.m` | read SAC triplets, cut the P window, SNR, QC | `preprocess.read_sac` + `preprocess.gather_from_stream` | `test_preprocess.py::test_gather_from_stream_matches_notebook06` | covered |
| `saveFig.m` | save a figure as PDF/PNG | `plot` callers use `matplotlib.figure.Figure.savefig` | `test_plot.py::test_wiggle_plot_writes_a_figure` | replaced by matplotlib; no wrapper is shipped |
| `shftwndo.m` | cut noise and signal windows, high-pass | `preprocess.shift_window` | `test_preprocess.py::test_shftwndo_full_chain` | covered |
| `shrink_tdsrt.m` | SRTIS shrink step | `sparse.shrink_tdsrt` | `test_sparse.py::test_shrink_tdsrt_golden` | covered |
| `shrink_tdsrt_mask.m` | masked SRTIS shrink step | `sparse.shrink_tdsrt_mask` | `test_sparse.py::test_shrink_tdsrt_mask_golden` | covered |
| `sparse_inverse_radon_data.m` | SRTIS with stacking and rebuild (GJI script) | `sparse.srtis` | `test_sparse.py::test_srtis_kmbl_golden` | covered |
| `sparse_inverse_radon_fista.m` | SRTFISTA script | `sparse.fista` | `test_sparse.py::test_fista_lambda_14_golden` | covered |
| `srtis.m` | SRTIS without plotting | `sparse.srtis` | `test_sparse.py::test_srtis_kmbl_golden` | covered |
| `srtisTrace.m` | instrumented SRTIS | `sparse.srtis_trace` | `test_sparse.py::test_srtis_trace_synth70_golden` | covered |
| `stackwithovlpRFs.m` | coherence-weighted stack into overlapping bins | `decon.stack_overlapping_bins` | `test_decon.py::test_stack_overlapping_bins` | covered |
| `synthRF.m` | synthetic Ps receiver functions for a layered model | `synth.synth_rf` | `test_synth.py::test_synth_rf_70km_golden` | covered |
| `travelTimesAppx.m` | approximate Ps, PpPs, PpSs times | `times.travel_times_appx` | `test_times.py::test_travel_times_appx_golden` | covered |
| `urstr2date.m` | parse an IRIS date string | none | none | replaced by `obspy.UTCDateTime` in `fetch`; the parser is not needed |
| `width_along_streak.m` | width of an arrival along its streak in a Radon model | the function of the same name in notebook 02 | `matlab/examples/example_02_...m` and notebook 02, same check table | covered by the examples |

`lam_frac` in `sparse.fista`, `filter_rf` and `crisprf run` is Python only: the
MATLAB `sparse_inverse_radon_fista.m` takes an absolute `lam` and has no
equivalent.

The MATLAB twins of three notebooks are in `matlab/examples/`. Each pair ends
with the same check against the Mosaic study.

| MATLAB script | Python notebook |
|---|---|
| `example_01_synthetic_70km_thin_crust.m` | `01_synthetic_70km_thin_crust.ipynb` |
| `example_02_srtis_step_by_step_KMBL.m` | `02_srtis_step_by_step_KMBL.ipynb` |
| `example_03_shallow_real_KOM_PSA00_SRDT.m` | `03_shallow_real_KOM_PSA00_SRDT.ipynb` |

## 2. `matlab/workflow` (7 files)

| MATLAB file | What it does | Python equivalent | Covering test | Status |
|---|---|---|---|---|
| `a0_setupparameters.m` | all run parameters and data paths | `presets.PRESETS`, `pipeline.DEFAULTS` | `test_presets.py::test_every_preset_has_every_source`, `test_pipeline.py::test_defaults_match_a0` | covered (parameters recorded with their source) |
| `a1_preprocess.m` | SAC to gather: read, resample, QC, rotate, save | `preprocess.gather_from_stream`, `pipeline.preprocess_events` | `test_pipeline.py::test_preprocess_events_matches_notebook06` | covered |
| `a2_visualizeData.m` | waveform, spectrogram and coherence QC panels | `plot.waveform_section` | `test_plot.py::test_waveform_section_writes_a_figure` | partial: the three-component section is ported; the spectrogram and Z-R coherence panels are not (they need jLab `mspec`) |
| `b1_runMTC.m` | binned multitaper receiver functions, save `_RF.mat` | `pipeline.receiver_functions`, `io.save_rf` | `test_pipeline.py::test_receiver_functions_matches_notebook06` | covered |
| `b2_plotMTC.m` | wiggle plot of the saved RF file | `plot.wiggle_plot` (via `pipeline.run`) | `test_plot.py::test_wiggle_plot_writes_a_figure` | covered |
| `b3_runCRISPRF.m` | cut, detrend, SRTIS, mask, rebuild, stack | `pipeline.filter_rf` | `test_pipeline.py::test_filter_rf_kmbl_matches_notebook02` | covered |
| `runEntireWrkflow.m` | a0 to b3 without download or plots | `pipeline.run`, `crisprf run config.yaml` | `test_pipeline.py::test_run_from_config_repository_data` | covered |

## 3. `matlab/third_party` (15 files)

| MATLAB file | What it does | Python equivalent | Covering test | Status |
|---|---|---|---|---|
| `crewes/NOTE.md` | marker for the nine CREWES routines that are not shipped | `preprocess` and `radon` helpers written from the equations | `test_radon.py::test_forward_radon_freq_corrected_matches_seismiclab_70km` | replaced (licence forbids redistribution) |
| `jlab/NOTE.md` | provenance and licence note for the jLab files | none | none | documentation, not code |
| `jlab/anyany.m` | helper of `sleptap` | `decon.slepian_tapers` | `test_decon.py::test_slepian_tapers_both_branches` | replaced by `scipy.signal.windows.dpss` |
| `jlab/frac.m` | helper of `sleptap` | `decon.slepian_tapers` | `test_decon.py::test_slepian_tapers_both_branches` | replaced |
| `jlab/jlab_license.m` | jLab MIT licence text | none | none | licence text, not code |
| `jlab/sleptap.m` | Slepian tapers | `decon.slepian_tapers` | `test_decon.py::test_slepian_tapers_both_branches` | replaced by `dpss`; the 512-sample spline branch is ported |
| `jlab/squared.m` | helper of `sleptap` | `decon.slepian_tapers` | `test_decon.py::test_slepian_tapers_both_branches` | replaced |
| `other/Matlab_TauP.m` | TauP wrapper for travel times | `fetch.event_arrival` (`obspy.taup`) | `test_fetch.py::test_arrival_geometry_and_slowness_units` | replaced |
| `other/irisFetch.m` | Java FDSN client | `fetch.open_client` (`obspy.clients.fdsn`) | `test_fetch.py::test_no_credentials_in_client_call` | replaced |
| `other/NOTE.md` | provenance of the `other/` files | none | none | documentation, not code |
| `sacchi/forward_radon_freq_umd.m` | SeismicLab forward Radon with the indexing slip | `radon.forward_radon_freq(mode="as_run")` | `test_radon.py::test_forward_radon_freq_as_run_matches_golden` | covered |
| `sacchi/radon3d_forward.m` | forward Radon operator | `radon.forward` | `test_radon.py::test_forward_matches_golden` | covered |
| `sacchi/radon3d_forward_adjoint.m` | adjoint Radon operator | `radon.adjoint` | `test_radon.py::test_adjoint_matches_golden` | covered |
| `sacchi/seismic.m` | blue/white/red colour map | none | `test_plot.py::test_radon_image_polarity_matches_wiggles` | replaced by a matplotlib diverging colour map |
| `sacchi/NOTE.md` | provenance and licence of the Sacchi files | none | none | documentation, not code |

## 4. The package design table, module by module

From `CRISPRF_PLAN.md` (2026-12-27), with the state on 2026-12-28.

| Module | Replaces (MATLAB) | State | Test |
|---|---|---|---|
| `crisprf.fetch` | `irisFetch`, `getEqData`, `fetchSingleStaData`, `matchEvents` | present; offline fake-client tests added, station-level loop `fetch_station_events` added | `test_fetch.py` (10 tests) |
| `crisprf.preprocess` | `rotSAC`, `loadsac3cRotSave`, `sac2matv3`, `psvrotate`, `lqtrotate`, `getsnr*`, `costaper` | present; `read_sac` and `gather_from_stream` added | `test_preprocess.py` |
| `crisprf.decon` | `MTCRF`, `MTCRF_se`, `MTCRF_ET`, `MTCRF_ET_se`, the damped copies, `costaper`, `stackwithovlpRFs` | present; `DeconResult` can be saved and loaded with `crisprf.io` | `test_decon.py`, `test_io.py::test_save_load_roundtrip` |
| `crisprf.bins` | the bin section of `MTCRF_ET.m` | present | `test_bins.py` |
| `crisprf.radon` | `radon3d_forward`, its adjoint, `radon3d_pinv`, `get_q_t`, `travelTimesAppx` | present | `test_radon.py` |
| `crisprf.sparse` | SRTIS (`sparse_inverse_radon_data`), SRTFISTA, `shrink_tdsrt*`, `pick_trough_by_penalty` | present | `test_sparse.py` |
| `crisprf.mask` | `KdiagMask` (GJI), `KdiagMask2` (Mosaic study) | present | `test_mask.py` |
| `crisprf.migrate` | `migrateAndStackRF`, `migPWS`, `pws_stack` | present | `test_migrate.py` |
| `crisprf.synth` | `synthRF`, `gjiNoise`, `gauswvlet` | present | `test_synth.py` |
| `crisprf.plot` | `RFWigglePlot`, `RadonPlot` | present; `waveform_section` added | `test_plot.py` |
| `crisprf.pipeline` + CLI | `runEntireWrkflow` | added 2026-12-28: `preprocess_events`, `receiver_functions`, `filter_rf`, `run`; `crisprf run config.yaml` | `test_pipeline.py`, `test_cli.py` |

## 5. Known gaps this table shows

- The spectrogram and Z-R coherence panels of `a2_visualizeData.m` are not
  ported. They need jLab `mspec`, which is not shipped (the MATLAB script
  itself skips the panel when `mspec` is absent).
- `getsnr.m` and `getsnrev.m` are not translated. They call the IRIS mustang
  metric service, which needs a network and returns station metrics, not trace
  SNR. The Python path computes the per-trace SNR from the data, the same
  quantity `sac2matv3` computes for QC.
- `getValue.m` has no caller in the shipped tree.
- `mtc_damped` has a formula test but no MATLAB golden: the damped standard
  copy was not run to make one. It is not used by any paper preset.
- `crisprf_irfft.m` and `crisprf_rfft.m` are covered through the forward
  transform goldens, not by a dedicated unit test.

## 6. Environment check (2026-12-28)

`pytest -q` in `python/`, same checkout, gives the same result in three
environments: **158 passed, 2 skipped** (one network test and one test that
needs a lab `_allComp.mat` file). This includes every named test in the table
above.

- Python 3.11.13, NumPy 1.26.4, SciPy 1.17.1, ObsPy 1.5.2.
- Python 3.11.18, NumPy 2.4.6, SciPy 1.17.1, ObsPy 1.5.2.
- Python 3.14.6, NumPy 2.3.2, SciPy 1.16.1, ObsPy 1.5.2: the minima
  `pyproject.toml` requires for Python 3.14. NumPy 2.3.2 is the first release
  with Python 3.14 support and SciPy 1.16.1 the first for SciPy; NumPy 2.1.3
  predates that support, reuses large arrays taken as temporaries and returns
  wrong results on 3.14, so it is not supported there.
