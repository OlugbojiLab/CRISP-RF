# crisp-rf: CRISP-RF in Python

CRISP-RF (Clean Receiver-function Imaging using SParse Radon Filters)
decomposes a Ps receiver-function gather into direct conversions, crustal
multiples and noise with a sparse parabolic Radon transform, then keeps the
moveout band of a direct conversion with a diagonal mask and rebuilds the
receiver functions from the surviving model (Olugboji et al., 2024). The
masked, rebuilt gather is what the method stacks and interprets. This package
is the Python port of the lab's validated MATLAB reference, and every core
function is tested against outputs of that reference.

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
| `examples/01_synthetic_70km_thin_crust.ipynb` | a 70-km conversion and a null model through the whole chain, with the penalty scan |
| `examples/02_srtis_step_by_step_KMBL.ipynb` | one real station, SRTIS iteration by iteration against SRTFISTA, mask and migrated stack |
| `examples/03_shallow_real_KOM_PSA00_SRDT.ipynb` | three stations with a negative arrival near 70 km, each with its own time axis |

Run them from `python/examples/` after installing the package; each reads the
cut-down gathers in `examples/data/`.

## Functions by module

| module | contents | MATLAB reference |
|---|---|---|
| `crisprf.mask` | `kdiag_mask`, one diagonal-band mask with a band parameter | `KdiagMask`, `KdiagMask2` |
| `crisprf.radon` | `parabolic_kernel`, `forward`, `adjoint`, `normal`, `least_squares`, `forward_radon_freq` | `radon3d_forward`, `radon3d_pinv`, `forward_radon_freq_umd` |
| `crisprf.sparse` | `srtis`, `srtis_trace`, `fista` (SRTFISTA), `fista_trace`, `shrink_tdsrt`, `shrink_tdsrt_mask`, `lambda_scan` | `sparse_inverse_radon_data`, `sparse_inverse_radon_fista`, `lambdaScan` |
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
| MY.KOM | 7.25 s | 7.35 s |
| AU.PSA00 | 7.10 s | 7.33 s |
| TM.SRDT | 7.33 s | 7.38 s |

## What v0.1 does not do yet

- **Deconvolution.** There is no `crisprf.decon`; receiver functions must be
  made before they enter this package.
- **Download.** No FDSN client and no waveform fetching; every example starts
  from a stored gather.
- **Preprocessing.** No rotation to radial and transverse, no tapering or
  filtering drivers; the inputs are expected to be ready to bin.
- **Binning.** No distance-bin stacking; the examples read gathers that are
  already binned.

## Citation

See `CITATION.cff`. The method paper is:

> Olugboji, T., Zhang, Z., Carr, S., Ekmekci, C. & Cetin, M. (2024). On the
> detection of upper mantle discontinuities with radon-transformed receiver
> functions (CRISP-RF). *Geophysical Journal International* 236(2), 748–763.
> doi:10.1093/gji/ggad447

## Licence

This package is MIT licensed (see `LICENSE`). The MATLAB code in `../matlab/`
is separate and GPL-3.0-or-later.

Maintainer: Tolulope Olugboji
([ORCID 0000-0002-2621-2752](https://orcid.org/0000-0002-2621-2752)). Please
report problems on the repository's issue page.
