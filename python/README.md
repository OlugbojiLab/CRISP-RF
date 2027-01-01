# crisp-rf: CRISP-RF in Python

CRISP-RF (Clean Receiver-function Imaging using SParse Radon Filters)
decomposes a Ps receiver-function gather into direct conversions, crustal
multiples and noise with a sparse parabolic Radon transform, then keeps the
moveout band of a direct conversion with a diagonal mask and rebuilds the
receiver functions from the surviving model (Olugboji et al., 2024). The
masked, rebuilt gather is what the method stacks and interprets. This package
is the Python port of the lab's validated MATLAB reference, and the core
functions are tested against outputs of that reference.

The package also covers the steps on either side of the Radon filter:
multitaper deconvolution (`crisprf.decon`), waveform preprocessing and
rotation (`crisprf.preprocess`), FDSN download (`crisprf.fetch`) and distance
bins (`crisprf.bins`). A new analysis can therefore start from raw
three-component waveforms and end at a filtered receiver-function stack.

## Install

The package is not on PyPI yet; install it from a checkout of the repository:

```bash
git clone https://github.com/OlugbojiLab/CRISP-RF
cd CRISP-RF
python -m pip install "./python[examples]"
```

`[examples]` adds matplotlib and Jupyter for the notebooks. From inside
`python/`, an editable install with the test tools is
`python -m pip install -e ".[dev]"`.

Optional extras:

- `[fetch]` adds ObsPy for the FDSN client in `crisprf.fetch`.
- `[io]` adds h5py, needed for MATLAB v7.3 `.mat` files.
- `[plot]` adds matplotlib for `crisprf.plot`.

The test suite runs with `[test]`, which includes h5py.

## A 15-line example

A 70-km discontinuity under a 20-km crust, one negative Ps conversion. The
script makes the synthetic gather, inverts it with SRTFISTA, masks the model
and rebuilds the stack. It prints a trough at 7.83 s, the exact arrival time:

```python
import numpy as np
from crisprf import fista, forward_radon_freq, kdiag_mask, synth_rf

dt = 0.025
t = np.arange(0.0, 40.0, dt)
p = np.linspace(0.042, 0.080, 60)
H, Vp, Vs = [20.0, 50.0, 0.0], [6.3, 8.1, 7.9], [3.6, 4.5, 4.275]
tx, _ = synth_rf(H, Vp, Vs, [[0, 0, 0], [-0.05, 0, 0]], p, t, 0.5)
qs = np.linspace(-400.0, 400.0, 401)
m = fista(tx.T, dt, p, qs, flow=0, fhigh=10, lam=0.8, maxiter=20, seed=1)
K, _ = kdiag_mask(m.T, t, qs, H, Vp, Vs, target=2)
d = forward_radon_freq((m.T * K).T, dt, p, qs, flow=0, fhigh=10)
w = (t > 5) & (t < 12)
trough = t[w][np.argmin(d.mean(axis=1)[w])]
print("Ps trough at %.2f s" % trough)
```

## Notebooks

| notebook | what it shows |
|---|---|
| `examples/00_gji_figures_3_4.ipynb` | rebuilds the published Figures 3, 4 and S7 from the paper's model and noise model |
| `examples/01_synthetic_70km_thin_crust.ipynb` | a 70-km conversion and a null model through the whole chain, with the penalty scan |
| `examples/02_srtis_step_by_step_KMBL.ipynb` | one real station, SRTIS iteration by iteration against SRTFISTA, mask and migrated stack |
| `examples/03_shallow_real_KOM_PSA00_SRDT.ipynb` | three stations with a negative arrival near 70 km, each with its own time axis |
| `examples/04_mask_robustness.ipynb` | the Ps curve of a realistic crust and mantle at 676 stations, compared with the mask |
| `examples/05_crustal_multiples_and_the_mask.ipynb` | the distance of the crustal multiples from the mask at the same 676 stations |
| `examples/06_waveforms_to_receiver_function.ipynb` | raw three-component waveforms through preprocessing, binning and extended-time deconvolution |
| `examples/07_srtis_vs_srtfista.ipynb` | SRTIS and SRTFISTA on the same synthetic, with the ten-draw comparison behind the penalty choice |
| `examples/08_cn_ulm_waveforms_to_filtered_rf.ipynb` | CN.ULM from 249 public events to a filtered receiver function, with the tests that bound the result |

Run them from `python/examples/` after installing the package; each reads the
small input files in `examples/data/`. Start with notebook 00, which rebuilds the
figures of the method paper, then notebook 01, which follows one conversion
through every step and states the equations.

## Functions by module

| module | contents | MATLAB reference |
|---|---|---|
| `crisprf.decon` | `deconvolve`, `DeconResult`, `slepian_tapers`, `cosine_lowpass`, `stack_overlapping_bins`; methods `mtc`, `mtc_p4_k3`, `etmt`, `etmt_damped`, `mtc_damped` and the single-event cores | `MTCRF`, `MTCRF_se`, `MTCRF_ET`, `MTCRF_ET_se`, the damped copies, `costaper`, `stackwithovlpRFs` |
| `crisprf.preprocess` | `Gather`, `detrend_traces`, `resample`, `highpass`, `snr`, `shift_window`, `rotate_zne_to_zrt`, `rotate_psv`, `rotate_lqt`, `select`, `read_allcomp`, `write_allcomp` | `sac2matv3`, `dataresample`, `shftwndo`, `rotateWaveforms`, `psvrotate`, `lqtrotate` |
| `crisprf.fetch` | `open_client`, `fetch_station`, `fetch_events`, `event_arrival`, `select_arrival`, `fetch_waveforms`, `fetch_waveforms_bulk` | `getEqData`, `matchEvents`, `fetchSingleStaData` (ObsPy replaces `irisFetch`) |
| `crisprf.bins` | `BinTable`, `distance_edges`, `bin_counts`, `slowness_at_edges`, `make_bins` | the bin section of `MTCRF_ET.m` |
| `crisprf.mask` | `kdiag_mask`, one diagonal-band mask with a band parameter | `KdiagMask`, `KdiagMask2` |
| `crisprf.radon` | `parabolic_kernel`, `forward`, `adjoint`, `normal`, `least_squares`, `forward_radon_freq` | `radon3d_forward`, `radon3d_pinv`, `forward_radon_freq_umd` |
| `crisprf.sparse` | `srtis`, `srtis_trace`, `fista` (SRTFISTA), `fista_trace`, `shrink_tdsrt`, `shrink_tdsrt_mask`, `pick_trough_by_penalty` | `sparse_inverse_radon_data`, `sparse_inverse_radon_fista`, `pick_trough_by_penalty` |
| `crisprf.migrate` | `migrate_and_stack_rf`, `pws_stack`, `mig_pws` | `migrateAndStackRF`, `pws_stack`, `migPWS` |
| `crisprf.synth` | `synth_rf`, `gji_noise`, `gauss` | `synthRF`, `gjiNoise`, `gauss` |
| `crisprf.times` | `get_q_t`, `travel_times_appx`, `calculate_arrival_times`, `rayp_to_epi_dist`, `depth_conversion` | `get_q_t`, `travelTimesAppx`, `calculateArrivalTimes`, `raypToEpiDist` |
| `crisprf.plot` | `wiggle_plot`, `radon_image`, `stack_panel` | `RFWigglePlot`, `RadonPlot` |
| `crisprf.presets` | `PRESETS`, `get_preset`, per-paper parameter records with their evidence | none |

## The two forward modes

`forward_radon_freq` rebuilds receiver functions from a Radon model, and it
defaults to `mode="corrected"`. That mode follows SeismicLab's current
`forward_radon_freq` (M.D. Sacchi, MIT licence): the model is padded to
`nfft = 4 * 2**ceil(log2(nt))`, the positive rows are filled inside the band,
and a separate loop mirrors rows `nfft/2+2 .. nfft` from rows `nfft/2 .. 2`, so
no row is written past `nfft`. SeismicLab normalises its offsets by their
maximum before squaring; this package uses ray parameters in s/km unscaled, so
the same kernel is SeismicLab's with `q * max(abs(p))**2` as its ray-parameter
argument.

`mode="as_run"` keeps the older padding, `2 * 2**ceil(log2(nt))`, and an
indexing slip in the inverse FFT of the original MATLAB routine,
`forward_radon_freq_umd`, so that published results can be reproduced. When the
lower band edge is 0 Hz, which is the setting in the published runs we could
check, that routine writes the mirror of the zero-frequency row one row past
the end of the spectrum. MATLAB adds the row without a warning, and the inverse
FFT then runs on `L + 1` points instead of `L`. Above 0 Hz the slip is absent,
so the modes then differ only by the padding: on the stored 70-km case at a
lower band edge of 1 Hz the traces differ by 13% of the peak (the edge lands on
0.94 Hz against 0.98 Hz), against 48% at 0 Hz.

The Radon equation and the sparse Radon models are not affected. Only the
receiver functions rebuilt from a model are. The effect grows with time into the
trace. For a single pulse with a known arrival on a 29-s trace that starts at
6 s, the old routine places the trough 0.025 s early at 8.55 s and 0.175 s early
at 28.55 s, where it also loses 27% of the amplitude and adds a false lobe of
the opposite sign (18%). The corrected mode returns the exact time and
amplitude. On rebuilt traces the largest difference at any one sample is 47.8%
of the peak on the stored 70-km synthetic golden
(`tests/data/synth70_forward_radon_freq_umd.mat`) and 23% on the rebuilt
AU.KMBL gather (SRTFISTA, penalty 0.8). Those are not errors in the picked times, which are listed
below. Use `corrected` for new analyses and `as_run` to reproduce the papers.

Trough times in the two modes, from the notebooks:

| case | `as_run` | `corrected` |
|---|---|---|
| AU.KMBL, migrated stack, SRTFISTA penalty 0.8 | 12.45 s | 12.575 s |
| AU.KMBL, migrated stack, SRTFISTA penalty 1.4 | 12.475 s | 12.55 s |
| MY.KOM, penalty 0.9 | 7.350 s | 7.350 s |
| AU.PSA00, penalty 0.9 | 7.275 s | 7.325 s |
| TM.SRDT, penalty 1.0 | 7.308 s | 7.326 s |

## Deconvolution methods

`deconvolve` takes one method per call and returns the stacked receiver
functions, their time axis and the per-bin records. The methods are the ones
that made the published receiver functions, and damped variants, each with its own test:

| method | what it is |
|---|---|
| `mtc` | standard moving-window multitaper correlation, `P = 2.5`, `K = 2` |
| `mtc_p4_k3` | the same with `P = 4`, `K = 3`; no paper setting uses it |
| `etmt` | extended-time multitaper correlation, overlapping taper windows |
| `etmt_damped` | `etmt` with the noise power added to the denominator |
| `mtc_damped` | standard method with the damping of the lab's original C++ code |

The single-event cores (`mtc_se`, `mtc_se_damped`, `etmt_se`,
`etmt_se_damped`) return the complex frequency-domain receiver functions
before stacking and the cosine taper. See the module docstring for the known
faults reproduced as run, in particular that `mtc` adds a noise amplitude to a
signal power and therefore depends on the units of the data.

## What is not included

- The package is not on PyPI; install it from a checkout.
- A Docker image is built from the `Dockerfile` at the top of the repository; it
  is not published to a registry. See `docs/docker.md`.
- The published single-station examples need station data that is not bundled.
  The notebooks use cut-down gathers that keep the same processing chain.
- `crisprf.presets` records each paper's mask, solver and deconvolution choice
  with its evidence. It does not harmonise them. Where a paper leaves a setting
  open, the run stops and names it.

## Citation

See `CITATION.cff`. The method paper is:

> Olugboji, T., Zhang, Z., Carr, S., Ekmekci, C. & Cetin, M. (2024). On the
> detection of upper mantle discontinuities with radon-transformed receiver
> functions (CRISP-RF). *Geophysical Journal International* 236(2), 748–763.
> doi:10.1093/gji/ggad447

Five more papers use CRISP-RF: BSSA 2024 (doi:10.1785/0120230254), JGR Solid
Earth 2024 (doi:10.1029/2024JB028781), G-Cubed 2025 (doi:10.1029/2025GC012315),
Tectonophysics 2025 (doi:10.1016/j.tecto.2025.230775), and *The Mosaic
Architecture of Continental Lithosphere* (Olugboji, Legre, Carr, Sudholz &
Waszek, in review at Nature Communications). The README at the top of the repository gives the full references.

## Licence

This package is MIT licensed (see `LICENSE`). The MATLAB code in `../matlab/`
is separate and GPL-3.0-or-later.

Maintainer: Tolulope Olugboji
([ORCID 0000-0002-2621-2752](https://orcid.org/0000-0002-2621-2752)). Please
report problems on the repository's issue page.
