---
title: "CRISP-RF user guide"
subtitle: "Clean Receiver-function Imaging using SParse Radon Filters, version 0.1"
author: "Olugboji Lab, University of Rochester"
date: "2026"
---

# 1. What CRISP-RF does

A teleseismic P wave that crosses a discontinuity in the crust or upper mantle
converts part of its energy to an S wave. The converted phase arrives after the
direct P, and the delay grows with the depth of the discontinuity. A receiver
function is the S-wave response recovered by removing the source and path
effects from the horizontal components, using the vertical component as the
parent. It is the standard tool for imaging structure under a station.

The difficulty is that the crust traps energy. A P wave that converts at the
Moho, then bounces at the free surface and at the Moho again, arrives at a time
that can coincide with a conversion from 80 to 150 km depth. In a
receiver-function gather, ordered by ray parameter, the direct conversion and
the crustal multiples follow different moveout curves: the conversion delay is
proportional to $q p^2$, with $q$ growing with depth, while a multiple has a
larger curvature of the opposite sign. A stack over ray parameter mixes them.

CRISP-RF separates the two by moveout. It transforms the gather into a sparse
parabolic Radon model, where a conversion becomes a compact streak at its
curvature $q$ and intercept time $\tau$. A diagonal mask keeps the band of
curvature around the conversion curve for a chosen interface and rejects the
rest. The receiver functions are then rebuilt from the masked model and
stacked. The result is a multiple-free, denoised gather in which a weak mantle
conversion is no longer buried under crustal reverberation.

The method is for anyone who images the crust and upper mantle with Ps
receiver functions: a single station, a common-conversion-point stack, a
regional array or a global compilation. This guide covers the Python package
and points to the MATLAB reference for the same operations.

# 2. Install

The package is not on PyPI. Install it from a checkout:

```bash
git clone https://github.com/OlugbojiLab/CRISP-RF
cd CRISP-RF
python -m pip install "./python[examples]"
```

`[examples]` adds matplotlib and Jupyter. For the FDSN client add `[fetch]`,
which installs ObsPy; for MATLAB v7.3 files add `[io]`, which installs h5py.
The test tools are in `[test]`. Python 3.10 and later are supported. Python
3.14 needs NumPy 2.3.2 or later (and SciPy 1.16.1 or later), the first
releases with Python 3.14 support; `pip` takes them from `pyproject.toml`.

# 3. Five-minute start

The shortest run makes a synthetic gather with a known answer, inverts it with
SRTFISTA, masks the model and rebuilds the stack:

```python
import numpy as np
from crisprf import fista, forward_radon_freq, kdiag_mask, synth_rf

t = np.arange(0.0, 40.0, 0.025)
p = np.linspace(0.042, 0.080, 60)
H, Vp, Vs = [20.0, 50.0, 0.0], [6.3, 8.1, 7.9], [3.6, 4.5, 4.275]
d, _ = synth_rf(H, Vp, Vs, [[0, 0, 0], [-0.05, 0, 0]], p, t, 0.5)
qs = np.linspace(-400.0, 400.0, 401)
m = fista(d.T, 0.025, p, qs, 0, 10, lam=0.8, maxiter=20, seed=1)
K, _ = kdiag_mask(m.T, t, qs, H, Vp, Vs, target=2)
rf = forward_radon_freq((m.T * K).T, 0.025, p, qs, flow=0, fhigh=10)
w = (t > 5) & (t < 12)
print("Ps trough at %.2f s" % t[w][np.argmin(rf.mean(axis=1)[w])])
```

It prints `Ps trough at 7.83 s`, the exact Ps time of the 70-km conversion.
The full version, with the equations and the penalty scan, is notebook 01 in
`python/examples/`.

# 4. The method in pictures

## 4.1 Moveout of a conversion

For an interface at depth $z$, with P and S velocities $\alpha$ and $\beta$,
the Ps delay at zero ray parameter is

$$ t_{\mathrm{Ps}} = z\left(\frac{1}{\beta} - \frac{1}{\alpha}\right). $$

The GJI 2023 paper prints this equation with the sign reversed; the delay is
positive. Across ray parameter the arrival follows the parabolic moveout

$$ t = \tau + q p^2, $$

where $p$ is the ray parameter in s/km, $\tau$ is the intercept time in s, and
$q$ is the curvature in s/(s/km)$^2$. The curvature grows with conversion
depth. A crustal multiple has a larger curvature of the opposite sign, which is
what makes the two separable in the Radon domain.

## 4.2 The Radon transform

The forward parabolic Radon transform maps a receiver-function gather
$d(\omega,p)$ to a model $m(\omega,q)$:

$$ d(\omega,p) = \int m(\omega,q)\, e^{-i\omega q p^2}\, dq . $$

In discrete form this is $d = A m$, with $A$ the Radon operator. The adjoint
$A^H$ is the matched delay-sum. The package implements the forward transform,
its adjoint and the normal operator $A^H A$ from the published equations.

## 4.3 The sparse inverse

The model is recovered by minimising a data misfit plus a sparsity penalty.
SRTIS, the iterative shrinkage-thresholding solver, solves

$$ \min_m \;\tfrac{1}{2}\lVert A m - d \rVert_2^2 + \alpha \lVert m \rVert_1 . $$

Its update is a gradient step followed by a soft threshold,

$$ m_{k+1} = S_{\alpha_k}\!\left(m_k + \gamma A^H(d - A m_k)\right), $$

with a step $\gamma$ below the inverse of the largest eigenvalue of $A^H A$
and a threshold that falls with the iteration. SRTFISTA adds Nesterov
momentum to the same step and uses a penalty $\lambda$. Both start from the
damped least-squares model

$$ m_0 = \left(A^H A + \mu I\right)^{-1} A^H d, $$

where $\mu$ is the damping. The damping keeps the first model stable; the
sparsity penalty then removes the small coefficients that carry multiples and
noise.

## 4.4 The mask and the rebuild

For a trial interface, the package computes the reference curve $q_{\mathrm{ps}}(\tau)$
from a one-dimensional velocity model. The mask $K(\tau,q)$ is one inside a
band around that curve and zero outside. The masked model is $K \odot m$. The
receiver functions are rebuilt with the forward transform,

$$ \hat{d} = A\,(K \odot m). $$

The stack of $\hat{d}$ over ray parameter is the filtered receiver function
that the method interprets. The mask is applied to the model, never to the
data, so the rebuilt gather keeps the moveout of the surviving conversions.

## 4.5 From waveforms to receiver functions

The deconvolution step forms multitaper auto- and cross-spectra of the vertical
($Z$), radial ($R$) and transverse ($T$) components. For one event and one
taper the radial receiver function is a spectral ratio,

$$ H_R(\omega) = \frac{S_{ZR}(\omega)}{S_{ZZ}(\omega)}, $$

and the transverse one uses $S_{ZT}$. The extended-time method slides the
tapers over the trace in overlapping windows and sums the spectra over windows.
The published extended-time core has no noise term; the damped variant adds a
noise power to the denominator. The stacked receiver functions are then
low-pass filtered with a cosine corner. The output time axis is the time after
the P arrival.

## 4.6 The published figures, rebuilt

Notebook 00 rebuilds the paper's Figures 3, 4 and S7 from the paper's
description. Figure 3 is the clean demonstration: a layered model, its Radon
model, and the gather before and after removing the negative-curvature half.

![The paper's Figure 3 rebuilt by notebook 00: a layered model, its Radon model, and the gather before and after removing the negative-curvature half.](fig3.png){width=55%}

The paper's Figure 3 has four panels. Panel (a) is the layered model, with the ICB at
24 km, the Moho at 38 km and the MD at 120 km. Panel (b) is its Radon model on
intercept time and curvature: pale blue is positive curvature, the
direct-conversion side, and pale pink is negative curvature, the multiple side.
The zero-curvature line is drawn. Panels (c) and (d) are the gather before and
after zeroing the negative-curvature half, with the stack below each. Positive
amplitudes are blue and point up.

![The paper's Figure 4 rebuilt by notebook 00: the noisy gather, the damped least-squares model, the masked sparse model and the filtered gather and stacks.](fig4.png){width=60%}

The paper's Figure 4 has six panels. Panel (a) is the noisy gather and (b) its stack.
Panel (c) is the damped least-squares model, which smears each arrival across
curvature. Panel (d) is the gather rebuilt from the sparse masked model, and
(e) its stack. Panel (f) is the sparse model with the red mask lines. The two
Radon panels, (c) and (f), have different peaks, so each has its own colour
bar; the ticks are fractions of that panel's peak, not absolute amplitudes.

Two axis cautions. The paper's Figure 4 time axis spans 0 to 20 s; its last
tick label is printed 25 but is drawn at 20 s. A curvature axis is not a depth
axis: convert a $(\tau,q)$ pair through a velocity model before quoting a
depth.

![The paper's Figure S7 rebuilt by notebook 00: the same synthetic without noise.](figS7.png){width=60%}

The paper's Figure S7 repeats the chain without noise, on the same 0 to 20 s axis. It is
the cleaner test of the mask and the solver, because every remaining lobe
comes from the model and the inversion rather than from the noise.

# 5. The real example: CN.ULM, step by step

Notebook 08 runs this station from public records to a filtered receiver
function. This section follows its cells. The station is CN.ULM in Manitoba;
the data are 249 USGS events from 2005 to 2023 that pass an SNR of 5, stacked
into 60 overlapping distance bins. With `mtc` in place of `etmt` the arrival is
not the largest; that is one of the limits in Section 9.

## 5.1 The records

The ten records are the three-component traces after preprocessing:
detrended, rotated to Z-R-T, 0.03 Hz high-passed. The time axis is the record
axis, -10 to 194.8 s, with the predicted P at 0 and the record starting 10 s
before it; it is not the lag axis of a receiver function. They are not the raw
SAC files; `scripts/fetch_cn_ulm.py` starts from the download and applies
`gather_from_stream`, which does this preprocessing. The ten are magnitude 6.0
to 6.8 and SNR above 10, chosen as the events whose first 30 s of vertical
energy is most concentrated around the predicted P: f3 is the share of the
energy from -2 to 30 s in the 3 s window -0.5 to 2.5 s, and the ten with the
largest f3 are kept. They span 35 to 81 degrees. The notebook prints f3, the
onset picked from each trace, and the rms before and after that onset, so the
figure proves its own SNR. On four records the picked onset is earlier than
the predicted P by 1.0 to 1.7 s. The line is the first iasp91 arrival from
TauP, stored in the SAC `T0` header, not an onset measured on the trace; the
cause of the offset was not examined.

![Ten public three-component records at CN.ULM, made by notebook 08, on the record axis. The dotted line is the predicted P (iasp91, first arrival) and the triangle is the onset picked from the trace. Black is Z, blue R, red T.](cn_ulm_raw.png){width=88%}

## 5.2 Deconvolution

Each record is deconvolved with the extended-time multitaper method: a 10 s
Slepian window, 0.75 overlap, two tapers, and a 1.5 Hz cosine low-pass. The
radial receiver function is $S_{ZR}/S_{ZZ}$ summed over windows. The Moho Ps
on these ten functions is at 3.75 to 4.23 s.

The full gather applies the same call to all 249 events, one event at a time,
then stacks. Events are stacked in overlapping bins: bins every 1 degree from
30 to 90, each holding the traces within 8 degrees of its centre. A bin
therefore shares events with its neighbours; the 60 bins hold a median of 30
events and at most 58.

![Events per distance bin at CN.ULM, made by notebook 08.](cn_ulm_bins.png){width=60%}

## 5.3 The gather

The gather is drawn the way the GJI figures draw it: far distance at the top,
each trace divided by its own largest absolute value in the window, positive
blue and negative red, and the predicted Ps, PpPs and PpSs as black lines. The
predicted lines use a single 35-km crust with Vp 6.5 and Vs 3.71 km/s; the
paper's Figure 6 puts the Moho Ps at about 4 s, which with these velocities is
a crust of about 35 km. The lines are a fixed model, not a fit.

![CN.ULM input receiver functions, made by notebook 08.](cn_ulm_gather.png){width=70%}

The input stack is dominated by the Moho near 4.1 s and the PpSs multiple near
18 s. The 16 s window is not the largest trough of the raw stack; it becomes
one only after the multiples are removed.

## 5.4 Least squares, the mask and SRTFISTA

The chain is the one of GJI 2023. A damped least-squares model with $\mu=50$
on curvatures from -800 to 800 in 600 cells is the starting point. SRTFISTA
then sparsifies it with a fixed penalty $\lambda$.

Two choices make this recipe different from the GJI paper's, and both matter.
The inversion window starts at 6 s, so the Moho pulse is not in the model. The
mask is wide, from -10 to +300 s/(s/km)$^2$ around the conversion curve of the
reference model's fourth interface, between 6 and 35 s, and it keeps a cell
only where the model is negative. The negative condition is what lets a
velocity-decrease arrival survive; the band rejects the multiples.

![The least-squares model and the mask band at CN.ULM, made by notebook 08. Green lines are the edges of the mask band.](cn_ulm_radon.png){width=60%}

The sparse model after the mask keeps the trough near 16 s as a compact streak and
removes the PpSs energy at 18-20 s. It is the model the filtered gather is
rebuilt from.

![The sparse SRTFISTA model after the mask at penalty 1.0, made by notebook 08. Green lines are the edges of the mask band.](cn_ulm_sparse.png){width=60%}

The filtered stack has its largest trough between 16.20 and 16.27 s at every
penalty from 0.8 to 1.3. The trough is 1.9 to 5.1 per cent of the input Moho,
largest at the smallest penalty. The 18-20 s window, where PpSs sits in the input, is empty
after the mask.

![The filtered stack at six penalties, made by notebook 08. The dashed line is the paper's 16.4 s.](cn_ulm_stacks.png){width=65%}

The trough sits at a curvature of about 378 s/(s/km)$^2$ in the penalty-1.0
model, against about 207 for a flat layer at 16 s in the reference model. Its
moveout is steeper than a flat interface at that time.

## 5.5 The filtered gather

The filtered gather is rebuilt from the masked model at penalty 1.0. Each
trace is divided by its own peak, so the panel compares shape.

![CN.ULM filtered receiver functions at penalty 1.0, made by notebook 08.](cn_ulm_filtered.png){width=70%}

The trough is a separate feature at far and middle distances: about 15.9 s at
the top of the gather and 16.7 s at the middle. At near distances it reaches
17.6 s, where the predicted PpSs of the 35-km crust also arrives. The two
cannot be told apart there by time alone.

# 6. Your own data

## 6.1 One command

The package runs the whole chain from a configuration file:

```bash
crisprf run config.yaml
```

A configuration has five keys. This one is the CN.ULM recipe of Section 5
and notebook 08, run from `python/examples/` on the receiver functions
shipped there; it gives the trough at 16.27 s and 3.9 per cent of the Moho at
penalty 1.0:

```yaml
source:
  rf_file: data/cn_ulm_RF.mat     # or sac_dir, gather_file, or public
params:
  solver: srtfista
  lam: 1.0
  mask_band: [-10.0, 300.0]
  mask_time_range: [6.0, 35.0]
  mask_amplitude: negative
  H: [2.8, 14.83, 13.18, 120.0, 0.0]
  Vp: [5.0, 6.10, 6.50, 6.90, 8.15]
  Vs: [2.85, 3.53, 3.71, 3.93, 4.52]
  target: 4
  qmin: -800.0
  qmax: 800.0
  nq: 600
  filter_twin: [6.0, 35.0]
  detrend: false
  seed: 1
  rebuild_mode: as_run      # as in the published runs; use corrected for a new station
  mu: 50.0
  fmin: 0.0
  fmax: 10.0
  maxiter: 30
  order: 2
output_dir: crisprf_out
name: cn_ulm
crust: {H: [35.0, 0.0], Vp: [6.5, 8.15], Vs: [3.71, 4.52], target: 1}
```

`source` is one of `sac_dir` (a folder of SAC files), `gather_file` (a lab
`_allComp.mat`), `rf_file` (a lab `_RF.mat`), or `public` (a dict with
`network`, `station`, `starttime`, `endtime`, `cache_dir`, and optional
magnitude and distance bounds). The downloaded records are kept in
`cache_dir/<network>.<station>/`, with the sensor azimuths in their headers. `params` overrides any value in the table in
Section 6.2. `params` H, Vp, Vs and target are the mask model; `crust` only
draws the predicted lines. The run writes `<name>_RF.mat`,
`<name>_RF_filtered.mat`, `<name>_radon.npz`, `<name>_params.json` and four
figures. The parameter record names every value used, including the mask model,
the preset sources and the rejected events.

## 6.2 The options of `crisprf run`

Every key of `params` in the configuration, with the default in
`crisprf.pipeline.DEFAULTS`, its unit and its meaning. A preset may replace a
value; the parameter record written by the run names every value used.

| option | default | unit | meaning |
|---|---|---|---|
| `before_p` | 120.0 | s | waveform kept before the P arrival |
| `after_p` | 300.0 | s | waveform kept after P |
| `fband` | (0.05, 0.0) | Hz | accepted and ignored by the SNR function |
| `baz_range` | (0.0, 360.0) | deg | back-azimuth window for kept events |
| `dist_range` | (30.0, 90.0) | deg | epicentral-distance window |
| `snr_range` | (2.0, 100.0) | ratio | SNR window for kept events |
| `include_noise` | 10.0 | s | record starts this long before the predicted P |
| `nsewin` | 90.0 | s | noise window before the cut |
| `timedur` | 120.0 | s | signal window after the cut |
| `timeshift` | 0.0 | s | shift of the signal window |
| `pvel` | 7.5 | km/s | P velocity for the rotations |
| `svel` | 7.5/1.7 | km/s | S velocity for the rotations (`pvel`/1.7) |
| `fcut` | 1.5 | Hz | cosine low-pass corner on the receiver functions |
| `binmin` | 30.0 | deg | first distance-bin edge |
| `binmax` | 80.0 | deg | last distance-bin edge |
| `bindelta` | 1.0 | deg | bin spacing |
| `binwidth` | 5.0 | deg | full stacking-window width |
| `taper_nw` | 2.5 | none | multitaper time-bandwidth product |
| `taper_k` | 2 | count | number of tapers |
| `qmin` | -3000.0 | s/(s/km)$^2$ | lowest curvature |
| `qmax` | 3000.0 | s/(s/km)$^2$ | highest curvature |
| `nq` | 400 | count | curvature cells |
| `fmin` | 0.0 | Hz | lowest frequency in the Radon operator |
| `fmax` | 10.0 | Hz | highest frequency in the Radon operator |
| `mu` | 50.0 | none | damping of the starting least-squares model |
| `alpha` | 0.01 | none | SRTIS penalty |
| `tstep` | 0.5 | none | SRTIS threshold step |
| `maxiter` | 30 | count | solver iterations |
| `order` | 2 | none | parabolic moveout order |
| `H` | (31.0, 34.0, 0.0) | km | mask model layer thicknesses |
| `Vp` | (6.4, 8.1, 8.0) | km/s | mask model P velocities |
| `Vs` | (3.85, 4.5, 4.3) | km/s | mask model S velocities |
| `target` | 2 | index | 1-based interface for the mask curve; must be the deepest interface of the model |
| `twin` | (0.0, 20.0) | s | figure time window |
| `qwin` | (-400.0, 400.0) | s/(s/km)$^2$ | figure curvature window |
| `decon` | `"mtc"` | none | deconvolution method |
| `solver` | `"srtis"` | none | Radon solver |
| `mask_band` | (-50.0, 50.0) | s/(s/km)$^2$ | mask band around the reference curve |
| `mask_amplitude` | `None` | none | keep `positive`, `negative`, or both (`None`); the sign is read on the SRTFISTA model, or on the starting model for SRTIS |
| `mask_time_range` | `None` | s | mask time window, or the whole trace (`None`) |
| `overlap` | 0.75 | fraction | extended-time window overlap |
| `rebuild_mode` | `"corrected"` | none | how SRTFISTA models are turned back into receiver functions; `as_run` keeps the indexing slip of the published runs |
| `filter_twin` | (0.0, 20.0) | s | inversion time window |

Eight values are not in `DEFAULTS`: `station` (the station code, used only to look
up the penalty in a preset that lists one per station), `lam` (the SRTFISTA penalty, required when
`solver` is `srtfista`), `lam_frac` (the penalty as a fraction of the data,
`lam = lam_frac * max|A^T d|`; off by default, overrides a preset's `lam` and
cannot be given with `lam`), `decon_window` (the extended-time taper window, s),
`decon_method` (an alias for `decon`), `filter_solver` (an alias for
`solver`), `detrend` (detrend each receiver function before the inversion,
default true) and `seed` (the SRTFISTA power-iteration seed, required by
SRTFISTA). `lam_frac` with SRTIS is an error. The top-level keys are `source` (one of `sac_dir`, `gather_file`,
`rf_file` or `public`), `params` (the table above), `crust` (the model for the
predicted-phase lines only), `output_dir`, `name` and an optional `preset`.
`public` takes `network`, `station`, `starttime`, `endtime` and `cache_dir`,
and optionally `wave_service`, `event_service`, `channel`, `minmagnitude`,
`maxmagnitude`, `minradius`, `maxradius`, `max_events`, `arrival_rule`,
`before_s` and `after_s`.

`crisprf run` takes the mask model from `params` `H`, `Vp`, `Vs` and `target`;
the precedence for every option is `params`, then the preset, then `DEFAULTS`. Give `H`, `Vp`
and `Vs` together and with equal length, and a `target` that is the deepest
interface; anything else is an error. An unknown key in `params` is an error
that names the key. The `crust` key does not change the mask.

## 6.3 Preparing your waveforms: best practice

We changed one choice at a time and asked two questions. In a synthetic with a
known arrival, how often is it recovered (20 noise draws)? At the public station
CN.ULM, how often does the largest trough stay at 15.5 to 17 s when the 249
events are resampled (50 draws)? All tests use SRTFISTA.

Table: Recommended choices and the evidence for them. "Real" is the share of the 50 CN.ULM draws; "synthetic" is the share of 20 draws recovered.

| choice | recommendation | evidence |
|:------------------|:-------------------------------|:-------------------------------------------------|
| Amplitude scaling | Do not normalise events or bins. If you must, rescale the penalty (below). | Real, penalty not rescaled: each event to its peak 12%, each bin to its rms 46%. Rescaled: 100%. |
| Number of events | At least 100 | Real: 25 events 80%, 50 events 92%, 100 or more 100%. |
| Bad events | Remove them before stacking. If you cannot, use the median. | Synthetic, one event in ten bad and its variance not showing it: variance weights fall from 95% to 60%; the median stays at 95%. |
| Mask | Wide mask, negative amplitudes only, input from 6 s | Real: 100%, against 90 to 92% and a quarter of the amplitude with the GJI mask. The change in share is within the uncertainty; the loss of amplitude is clear. |
| Frequency cut | 1.5 Hz or lower | Real: a 2 Hz cut lowers the trough from 5.1% to 3.6% of the Moho. An earlier synthetic test loses the arrival more often at 2 Hz. |
| SNR threshold | 5 | No difference found. Real: 5, 7 and 10 all 100%. Lower thresholds were tested on synthetics only. |
| Bin width | 8 degrees | No difference found. Real: 2, 4 and 8 degrees all 100%. |
| Combining events | Inverse variance | No difference found on clean data between variance, SNR, mean and median. |

![Real CN.ULM, 50 resamplings of the events. Left: share of draws with the largest trough at 15.5 to 17 s, with 95% intervals. Right: median time of that trough (dot) and its 5 to 95% range (bar). The dotted line is 16.28 s, the result of the recipe in section 5.](cn_ulm_bestpractice.png)

**If you scale the data, rescale the penalty.** The SRTFISTA penalty $\lambda$
is an absolute threshold. Scaling the data changes the size of $A^T d$, so the
same $\lambda$ becomes too strong or too weak. Compute $\max|A^T d|$ before and
after the scaling and use

$$\lambda_{\text{new}} = \lambda_{\text{old}} \,
\frac{\max|A^T d|_{\text{after}}}{\max|A^T d|_{\text{before}}}.$$

Scaling also changes the ratio of the trough to the Moho, so do not compare
amplitudes between differently scaled gathers.

The option `lam_frac` does this for you. Give it instead of `lam`, and the
penalty becomes `lam_frac` times $\max|A^T d|$ of your own gather. It is off by
default. To convert a penalty that works, divide it by $\max|A^T d|$. For the
CN.ULM gather of section 5, `lam` 0.8 is `lam_frac` 0.8 / 3.72 = 0.215:

```python
filter_rf(d, t, p, solver="srtfista", lam_frac=0.215, seed=1, ...)
```

The value belongs to that gather; choose your own as in section 7.2. `lam_frac`
corrects the overall scale only. Scaling events or bins one by one also changes
their relative weight, and no penalty can undo that.

**Limits.** These tests use one station, one synthetic crust and 20 synthetic
draws, so small differences would be missed. Repeat the resampling test at your
own station before you interpret a weak arrival.

# 7. Choosing the solver and the penalty

## 7.1 The solver

SRTIS uses a threshold that starts near alpha and falls linearly to almost zero
at the last iteration. The model is exactly zero until the threshold drops
below the largest coefficient. It is the solver of the GJI 2023 paper and of
the published Figure 4. SRTFISTA uses a fixed penalty $\lambda$ and Nesterov
momentum. It is the solver of the USArray and Africa studies and is usually
faster at the same number of iterations.

Both solvers start from the damped least-squares model. The damping $\mu$
defaults to 50. The frequency band defaults to 0 to 10 Hz.

## 7.2 The penalty

The penalty controls how much of the model survives. A large penalty removes
multiples and noise but can also remove a weak conversion. A small penalty
keeps more energy, including the red multiple streak that the mask is meant to
reject.

For data you have rescaled, give the penalty as a fraction of the data with
`lam_frac` (section 6.3) instead of rescaling `lam` by hand.

Choose the penalty by a measurement, not by appearance. For the noisy Figure 4
the choice was made by scanning six penalties with ten noise seeds and
measuring the area of each arrival on the published colour scale. The median
areas are in Table 3. An SRTIS alpha of 0.10 keeps every published arrival and
removes the streak outside the mask; 0.20 collapses the MD arrival.

Table: Median area (s $\times$ q) of each arrival over ten noise seeds, with
the minimum and maximum in brackets. The published Figure 4(f) gives Moho 40,
MD 16, other arrivals 0 and outside 0. MD/Moho here is the ratio of the two
median areas, measured where $|m| \ge 0.2$ on the peak/3 display.

| SRTIS alpha | Moho Ps | MD Ps | outside | MD/Moho |
|---|---|---|---|---|
| 0.01 | 80.3 (55.7-100.7) | 59.3 (22.8-118.5) | 389.5 (81.3-938.8) | -0.31 |
| 0.02 | 88.1 (67.6-105.2) | 59.6 (29.9-115.6) | 167.5 (40.9-398.0) | -0.30 |
| 0.03 | 88.9 (67.3-107.9) | 62.2 (26.4-111.4) | 106.7 (35.6-241.3) | -0.30 |
| 0.05 | 83.7 (64.9-104.6) | 57.9 (18.4-105.5) | 67.5 (27.1-148.1) | -0.29 |
| 0.10 | 71.6 (51.6-85.6) | 32.7 (0.0-81.2) | 37.6 (15.5-74.8) | -0.25 |
| 0.20 | 48.7 (23.7-56.3) | 1.3 (0.0-32.3) | 17.3 (8.0-29.7) | -0.21 |

## 7.3 Which solver on noisy data

Both solvers were run on the synthetic of the paper's Figure 4 and Figure S7,
where the time, curvature and amplitude of six arrivals are known. Both used
the same curvature grid, frequency band and mask, and 30 iterations. The noisy
case was repeated with ten noise draws. This test is not part of the paper.

Without noise, both solvers find all six arrivals within 0.07 s and 18
curvature units of the known position, at their documented settings.

Table: Results with noise, over ten draws. "Found" counts the known arrivals
recovered, out of 60. MD/Moho here is the ratio of the filtered MD amplitude to
the filtered Moho amplitude in the stack; the true value is -0.58. It differs
from Table 3 because Table 3 measures an area on the peak/3 display, not a
stack amplitude. "Spurious" is the median share of model energy more than 1 s
or 150 curvature units away from every known arrival.

| solver and penalty | found | MD/Moho, median (range) | spurious | time per run |
|---|---|---|---|---|
| SRTIS, alpha 0.01 (GJI code) | 59 | -0.55 (-0.77 to -0.35) | 0.36 | 53 s |
| SRTIS, alpha 0.10 (our Figure 4) | 50 | -0.45 (-0.67 to -0.22) | not measured | 53 s |
| SRTFISTA, lambda 0.8 | 60 | -0.57 (-0.60 to -0.54) | 0.03 | 8 s |
| SRTFISTA, lambda 1.4 | 60 | -0.56 (-0.58 to -0.54) | not measured | 9 s |

What this means in practice:

- **For noisy data, start with SRTFISTA.** Its result hardly changes from one
  noise draw to the next.
- **To reproduce the GJI paper, use SRTIS.** With noise it is a compromise: a
  small alpha leaves false streaks, and a larger one removes them together with
  the weakest true arrival.
- **SRTFISTA shrinks amplitudes more.** In one draw the filtered Moho was 0.43
  of the input, against 0.55 for SRTIS at alpha 0.01. Compare amplitudes as
  ratios within one result.

The likely reason lies in the thresholds. The SRTIS threshold falls to almost
zero in the last iterations, which lets small noise terms back in. The SRTFISTA
threshold stays the same throughout.

This is one synthetic, and it was made with the same parabolic moveout that
both solvers assume. It does not show which solver is closer to the truth at a
real station. Run times are from one computer; only their ratio is of use.

# 8. How to tell a real arrival

A trough in a filtered stack can come from the data, from the inversion or
from the crust. Three tests separate those, and notebook 08 runs all three on
CN.ULM.

## 8.1 Measure in fixed windows

Do not pick the global minimum of a stack. Measure the amplitude in 2 s windows
at every penalty and watch whether the same window wins. At CN.ULM the 16-18 s
window is the largest at penalties 0.8 to 1.3, and its amplitude falls
smoothly from 5.0 to 1.9 per cent of the Moho. A trough that moves between
windows as the penalty changes is not to be trusted; it is not a stable
measurement of the arrival.

## 8.2 Resample the events, not the traces

A trace-only bootstrap underestimates the uncertainty, because neighbouring
traces share events. Resample the events with replacement before binning.
`scripts/bootstrap_cn_ulm.py` does that for CN.ULM: at penalty 0.9 the largest
trough is in 15.5-17 s in 43 of 50 draws, at 1.1 in 48 of 50. The failures pick
6.7-6.9 s, near the start of the inversion window at 6 s.

![Event bootstrap of the CN.ULM trough, made by notebook 08. Shaded is the 15.5-17 s window.](cn_ulm_bootstrap.png){width=60%}

State the conditioning with the interval. The CN.ULM range is conditional on
the fixed mask and the 60-bin geometry; it does not cover the choice of the
window or the deconvolution method.

## 8.3 Run a crust-only synthetic through the whole chain

A synthetic with only the Moho Ps, PpPs and PpSs tests whether the crust alone
can make the trough. `scripts/wavenull_cn_ulm.py` keeps the real vertical
components, builds the radial from a crust-only response plus the event's own
noise, and runs the deconvolution, binning, inversion, mask and rebuild. Three
noise draws give nothing at 15.5-17 s. In a positive control the injected
conversion is 5 per cent of the vertical (P) amplitude, which is 14.3 per cent
of the synthetic's Moho Ps; both `etmt` and `mtc` recover it at 11.99 and 14.20
per cent of the Moho.

## 8.4 Use a second solver

Run SRTIS and SRTFISTA on the same gather. If only one shows the arrival, say
so. At CN.ULM, SRTIS with the GJI settings has a trough at 16.6 s, 2.8 per cent
of the Moho, but the troughs at 6.8, 9.4 and 18.5 s are larger. SRTIS agrees with
a conversion near 16 s but does not single it out. One reason is the narrow GJI
mask: at 16 s it ends at a curvature of 323, and SRTFISTA puts the arrival at 378.

![SRTIS and SRTFISTA on the same CN.ULM gather, made by notebook 08.](cn_ulm_srtis.png){width=60%}

# 9. Limits

## 9.1 What was checked

The core Radon, mask, solver, migration and deconvolution functions are
compared with stored MATLAB R2022a outputs in `python/tests/data`. The exact
linear operators are tested to $10^{-10}$, the FFT-based and iterative steps to
$10^{-6}$, and the resampler to $3\times10^{-3}$. `matlab/tests/run_tests.m`
runs the same cases in MATLAB and prints the maximum relative error.

Synthetics with known answers check the whole chain. The short example in
Section 3 returns its trough at 7.83 s, the exact Ps time. Notebook 01's full
chain, on a 600-cell curvature grid, places the trough at 7.70 s, 0.13 s early;
its null model stays empty. The published Figures 3, 4 and S7 are rebuilt from
the paper's description: model, moveout curves, forward transform, damped
least-squares model, sparse model and mask are all computed by the package.
Some settings of the noisy Figure 4 are not given in the paper and were fitted
to the published page; notebook 00 lists them.

For real data, notebooks 02 and 03 reproduce Supplementary Figures 13 and 14 of
the Mosaic study: the arrival times, the widths and the share of nonzero cells at
AU.KMBL, MY.KOM, AU.PSA00 and TM.SRDT. Each notebook ends with the comparison and
stops if a value is out of range. The published single-station figures of the
other papers were not reproduced, because their exact inputs or scripts were not
available; their saved products do not carry the axes or mask settings the
figures used.

# 9.2 Known limits

- **SRTIS does not single out every arrival.** At CN.ULM it has a trough at
  16.6 s, but three others are larger. A weak or missing arrival in SRTIS alone
  is not evidence that it is absent.
- **The curvature is steeper than a flat layer.** At CN.ULM the trough sits at
  about 378 s/(s/km)$^2$, against about 207 for a flat layer at 16 s in the
  reference model. In the gather it is a separate trough at far and middle
  distances (15.9 and 16.7 s) and merges with the predicted PpSs at near
  distances (17.6 s). Interference with PpSs could steepen it; that is not
  tested.
- **The deconvolution method can decide the result.** At CN.ULM, `mtc` in
  place of `etmt` moves the largest trough to 6.9 s. The reason is not known;
  a synthetic with a conversion of 5 per cent of P (14.3 per cent of the Moho)
  shows that both methods can keep an injected arrival.
- **A filtered amplitude is not a true amplitude.** The CN.ULM trough is 1.9 to
  5.1 per cent of the Moho, and the number depends on the penalty and the
  solver. Compare shapes and times, not absolute amplitudes.
- **The standard `mtc` deconvolution depends on the units of the data**, because
  it adds a noise amplitude to a signal power. It is kept as it ran. For new
  work use `mtc_damped` or `etmt_damped`.
- **The published extended-time core `etmt` has no noise term.** Use
  `etmt_damped` when you need damping.
- **`forward_radon_freq` defaults to `mode="corrected"`.** The old routine has
  an indexing slip in the inverse FFT when the lower band edge is 0 Hz, so
  traces rebuilt with it change with time into the trace. Use `mode="as_run"`
  only to reproduce old results. The Radon models are not affected.
- **The mask and solver settings differ between papers.** `crisprf.presets`
  records them; it does not choose one for you.
- **A Radon panel shows relative amplitude when it is scaled to its own peak.**
  Compare shapes and positions before comparing amplitudes across panels.

# 10. Problems and answers

**The model is exactly zero.** The threshold is above every coefficient. Lower
the SRTIS penalty or the SRTFISTA $\lambda$, or run more iterations. Check that
the input gather is not all zero.

**The filtered stack is empty but the raw stack has arrivals.** The mask does
not pass the target. Plot the mask on the Radon image and check the predicted
$(\tau,q)$ of the phase. A wrong target interface or a reference model that
does not match the station will move the band off the arrival.

**My rebuilt trace differs from the published one.** The published runs used
the old forward routine with a lower band edge of 0 Hz. That routine has an
indexing slip in the inverse FFT, so its rebuilt traces differ from the
corrected mode. Use `mode="as_run"` to reproduce the old result and
`mode="corrected"` for new work.

**Scaling the input changes the receiver function.** You are using `mtc`. Its
denominator adds a noise amplitude to a signal power, so the damping depends on
the units. Use `mtc_damped` or `etmt_damped`.

**The deconvolution looks undamped.** The published `etmt` core has no noise
term. Use `etmt_damped`, and pass a noise window.

**The solver is slow.** The kernel caches rows up to 1 GB by default. Reduce
the frequency band, the number of curvature cells or the number of iterations.
In the test of Section 7, SRTFISTA was about six times faster than SRTIS.

**`import crisprf` fails.** Install the package from the checkout (Section 2).
Running a notebook does not put `src/` on the path; install the package in the
environment that runs the notebook.

**The FDSN fetch fails.** Install the `[fetch]` extra and check the service
name and the station's operating window. The client sends no credentials, so a
service that requires a token will refuse it.

**A v7.3 `.mat` file will not load.** Install the `[io]` extra for h5py.

**Where are the paper settings?** In `crisprf.presets`. Each value has a
source entry: a paper figure or section, or a MATLAB file and its hash prefix.
A value that is not established is `None` and says so. The `mosaic`
preset is complete except for the penalty, which the study chose station by
station: give `lam`, or name one of the four stations whose penalty we can
document, for example `filter_rf(rf, t, p, preset="mosaic", station="MY.KOM")`.
If a preset leaves a setting open, the run stops and names it.

# 11. The MATLAB reference

`docs/matlab_to_python.md` maps each MATLAB function of the reference tree to
its Python module and function, with the test that compares them. Use it when
you are porting a script or checking that a Python call does the same thing as
the MATLAB one. The MATLAB tree itself is in `matlab/`, with its own README
and tests. `matlab/examples/` holds the MATLAB twins of notebooks 01, 02 and 03.

# 12. Papers and citation

If you use CRISP-RF, please cite the method paper (1), and the paper whose data,
settings or results you build on.

1. Olugboji, T., Zhang, Z., Carr, S., Ekmekci, C. & Cetin, M. (2024). On the detection of upper mantle discontinuities with radon-transformed receiver functions (CRISP-RF). *Geophysical Journal International* 236(2), 748-763. <https://doi.org/10.1093/gji/ggad447>
2. Zhang, Z. & Olugboji, T. (2024). Crustal Imaging with Noisy Teleseismic Receiver Functions Using Sparse Radon Transforms. *Bulletin of the Seismological Society of America* 114, 1600-1612. <https://doi.org/10.1785/0120230254>
3. Carr, S. A. B. & Olugboji, T. (2024). A Taxonomy of Upper-Mantle Stratification in the US. *Journal of Geophysical Research: Solid Earth* 129. <https://doi.org/10.1029/2024JB028781>
4. Legre, J.-J. & Olugboji, T. (2025). The Origins of Africa's Upper Mantle Discontinuities. *Geochemistry, Geophysics, Geosystems* 26. <https://doi.org/10.1029/2025GC012315>
5. Carr, S. A. B., Olugboji, T., Park, J. & Karato, S. (2025). High-resolution mapping of North America suggests numerous low-velocity zones above and below the mantle transition zone. *Tectonophysics* 908, 230775. <https://doi.org/10.1016/j.tecto.2025.230775>
6. Olugboji, T., Legre, J.-J., Carr, S. A. B., Sudholz, Z. J. & Waszek, L. The Mosaic Architecture of Continental Lithosphere. In review at *Nature Communications*.

# Appendix A. The functions you will call

One line per public function. The full docstring gives the arguments, shapes
and units.

| function | what it does |
|---|---|
| `bins.distance_edges` | Bin edges `binmin : bindelta : binmax`, inclusive of the last edge. |
| `bins.bin_counts` | Number of events in each bin's stacking window. |
| `bins.slowness_at_edges` | Slowness interpolated to the left bin edges. |
| `bins.make_bins` | Build one station's bin table from distance and slowness. |
| `decon.deconvolve` | Deconvolve a Ps receiver function with one named method. |
| `decon.slepian_tapers` | Unit-energy Slepian tapers for the multitaper spectra. |
| `decon.cosine_lowpass` | Cosine-squared low-pass in the frequency domain. |
| `decon.stack_overlapping_bins` | Coherence-weighted stack into overlapping distance bins. |
| `fetch.open_client` | ObsPy FDSN client for a public service, with no credentials. |
| `fetch.fetch_station` | Station metadata from the FDSN station service. |
| `fetch.fetch_events` | Catalogue events in a distance annulus around a station. |
| `fetch.event_arrival` | TauP arrivals of P, PKP or Pdiff at a station. |
| `fetch.select_arrival` | The arrival the reference selection keeps. |
| `fetch.fetch_waveforms` | Three-component waveforms in a window you choose; one channel family and one location code. |
| `fetch.fetch_waveforms_bulk` | Bulk waveform fetch from a list of requests. |
| `mask.kdiag_mask` | Diagonal curvature mask around a reference conversion curve. |
| `radon.parabolic_kernel` | Row-addressable parabolic Radon kernel. |
| `radon.forward` | Forward Radon transform of a frequency-domain model. |
| `radon.adjoint` | Matched adjoint, the frequency-domain delay-sum. |
| `radon.normal` | Normal operator $A^H A$. |
| `radon.least_squares` | Damped least-squares Radon inverse. |
| `radon.forward_radon_freq` | Time-domain forward transform that rebuilds receiver functions. |
| `sparse.srtis` | SRTIS sparse Radon inversion. |
| `sparse.srtis_trace` | Instrumented SRTIS with per-iteration diagnostics. |
| `sparse.fista` | SRTFISTA accelerated sparse Radon inversion. |
| `sparse.fista_trace` | Instrumented SRTFISTA with per-iteration diagnostics. |
| `sparse.shrink_tdsrt` | Unmasked SRTIS shrink step. |
| `sparse.shrink_tdsrt_mask` | Masked SRTIS shrink step. |
| `sparse.pick_trough_by_penalty` | Mask, rebuild, stack and pick a trough over a list of models (also `lambda_scan`). |
| `migrate.migrate_and_stack_rf` | Moveout-correct every trace to zero slowness, then stack. |
| `migrate.pws_stack` | Phase-weighted stack. |
| `migrate.mig_pws` | Moveout-correct raw and filtered receiver functions, then phase-weight. |
| `synth.synth_rf` | Ray-theory Ps receiver functions with exact moveout. |
| `synth.gji_noise` | Band-limited noise following the GJI 2023 model. |
| `synth.gauss` | Gaussian band-pass weight. |
| `times.get_q_t` | Moveout curvature and intercept time per interface. |
| `times.travel_times_appx` | Ps, PpPs and PpSs travel times from one interface. |
| `times.calculate_arrival_times` | Absolute and relative travel times from ObsPy TauP. |
| `times.rayp_to_epi_dist` | Convert between ray parameter and epicentral distance. |
| `times.depth_conversion` | Linear time-to-depth conversion below a crust. |
| `preprocess.detrend_traces` | Remove a best-fit line and the mean. |
| `preprocess.resample` | Resample a samples-by-events block. |
| `preprocess.highpass` | Zero-phase high-pass filter. |
| `preprocess.snr` | Signal-to-noise ratio of one trace. |
| `preprocess.shift_window` | Cut the noise and signal windows around the P time. |
| `preprocess.rotate_zne_to_zrt` | Rotate north and east to radial and transverse. |
| `preprocess.rotate_psv` | Rotate Z-R to P-SV at each event's slowness. |
| `preprocess.rotate_lqt` | Rotate Z-R to L-Q by the P incidence angle. |
| `preprocess.select` | Indices kept by the back-azimuth, distance and SNR selection. |
| `preprocess.read_allcomp` | Read a lab three-component gather. |
| `preprocess.write_allcomp` | Write a lab three-component gather. |
| `plot.wiggle_plot` | Receiver-function gather by ray parameter, blue positive up. |
| `plot.gather_figure` | Gather and stack in the GJI layout, with predicted-phase lines. |
| `plot.radon_image` | Radon image on intercept time and curvature, with the mask outline. |
| `plot.stack_panel` | Stack panel with positive blue and negative red. |
| `presets.get_preset` | One paper's recorded parameter choices and their evidence. |

