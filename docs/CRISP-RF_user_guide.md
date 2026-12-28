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

# 2. The method in equations

## 2.1 Moveout of a conversion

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

## 2.2 The Radon transform

The forward parabolic Radon transform maps a receiver-function gather
$d(\omega,p)$ to a model $m(\omega,q)$:

$$ d(\omega,p) = \int m(\omega,q)\, e^{-i\omega q p^2}\, dq . $$

In discrete form this is $d = A m$, with $A$ the Radon operator. The adjoint
$A^H$ is the matched delay-sum. The package implements the forward transform,
its adjoint and the normal operator $A^H A$ from the published equations.

## 2.3 The sparse inverse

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

## 2.4 The mask and the rebuild

For a trial interface, the package computes the reference curve $q_{\mathrm{ps}}(\tau)$
from a one-dimensional velocity model. The mask $K(\tau,q)$ is one inside a
band around that curve and zero outside. The masked model is $K \odot m$. The
receiver functions are rebuilt with the forward transform,

$$ \hat{d} = A\,(K \odot m). $$

The stack of $\hat{d}$ over ray parameter is the filtered receiver function
that the method interprets. The mask is applied to the model, never to the
data, so the rebuilt gather keeps the moveout of the surviving conversions.

## 2.5 From waveforms to receiver functions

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

# 3. Install and first run

The package is not on PyPI. Install it from a checkout:

```bash
git clone https://github.com/OlugbojiLab/CRISP-RF
cd CRISP-RF
python -m pip install "./python[examples]"
```

`[examples]` adds matplotlib and Jupyter. For the FDSN client add `[fetch]`,
which installs ObsPy; for MATLAB v7.3 files add `[io]`, which installs h5py.
The test tools are in `[test]`.

The shortest first run makes a synthetic gather with a known answer, inverts
it with SRTFISTA, masks the model and rebuilds the stack:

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

# 4. A worked example: waveforms to a filtered receiver function

Notebook 06 runs the complete chain on four raw three-component traces. Each
step below is one cell of that notebook. The numbers quoted here are printed
by the run.

## 4.1 The input

The bundled file holds four EarthScope BH traces, trimmed to 270 s, with the
station and event metadata. The sample interval is 0.025 s and the epicentral
distances are 55.2, 64.1, 66.8 and 74.8 degrees.

## 4.2 Preprocess and rotate

Each trace is linearly detrended and its mean removed. The horizontal
components are rotated from north and east to radial and transverse, using the
component azimuth and the event back azimuth. A positive radial amplitude is
motion away from the source. The noise and signal windows are then cut around
the predicted P time, with a zero-phase high-pass at 0.03 Hz. The gather is
stored as samples by events.

## 4.3 Bin by distance and deconvolve

Events are grouped into 1-degree distance bins from 30 to 90 degrees, with an
8-degree stacking window. The extended-time multitaper deconvolution uses a
10 s taper window, 0.75 overlap, two tapers and a 1.5 Hz cosine low-pass. In
the bundled four-event gather most bins hold one or two events, so the stack
is noisy; the full station example in the paper uses tens of events per bin.

```python
table = make_bins(g.distance, g.slowness, 30.0, 90.0, 1.0, 8.0)
res = deconvolve(*g.decon_inputs(), method="etmt", window=10.0,
                 overlap=0.75, fcut=1.5, binedge=table.distance_edges,
                 deltabin=8.0)
```

The result `res` carries the radial and transverse receiver functions, their
time axis, the per-bin records and the bin table. Figure 1 shows the radial
receiver functions from this run.

![Radial receiver functions from four raw traces, made by notebook 06.](nb06_rf.png){width=78%}

## 4.4 The Radon step

The same notebook applies the corrected forward Radon transform to a ridge in
the $(\tau,q)$ model. The ridge maps to the moveout curve that the sparse
solver will invert. Figure 2 shows the rebuilt gather. The point of the figure
is the geometry: a feature at a fixed $q$ becomes a parabola in $(\tau,p)$.

![A ridge in the Radon model mapped back to receiver functions by the corrected forward transform, made by notebook 06.](nb06_radon.png){width=78%}

## 4.5 Filter

With a real gather, the chain is: invert the gather with SRTFISTA or SRTIS,
build the mask for the target interface, multiply the model by the mask, and
rebuild with `forward_radon_freq`. Notebooks 01 to 03 do this on the synthetic
and on three stations. Notebook 00 does it for the paper's Figures 3, 4 and
S7.

The four traces in 4.1 are too few for a clean stack, so Figure 3 shows the
endpoint on the three real stations of notebook 03. Each panel is normalized
to its own peak. Grey is the input stack, blue is the rebuild in the old
`as_run` mode and black is the corrected mode. The trough near 7.3 s is the
negative conversion the notebook follows. The figure is the result of the same
mask-and-rebuild step used on the synthetic in Section 6.

![Filtered stacks at three real stations, made by notebook 03: input (grey), `as_run` (blue) and corrected (black).](nb03_filtered.png){width=95%}

# 5. Choosing the mask, the solver and the penalty

## 5.1 The mask

The mask has three choices: the reference model, the target interface and the
band half-widths. The reference model sets the curve $q_{\mathrm{ps}}(\tau)$.
The target is the interface whose conversion you want to keep. The band is the
half-width in $q$ on each side of the curve.

The GJI 2023 band is $\pm 50$ s/(s/km)$^2$. The `mosaic` preset
uses a wider band, from $-10$ to $+300$, which keeps more of the
positive-curvature side. The
crustal BSSA variant places the band around the Moho conversion curve for Moho
depths from 25 to 55 km and keeps the direct branch positive. These are
recorded, not harmonised: `crisprf.presets` holds each paper's values with the
figure or file that establishes them.

Before a run, check that the mask passes the phases you intend to test. Compute
the predicted $(\tau,q)$ of each phase and evaluate the mask there. A mask
that excludes the target conversion returns a clean but empty panel.

## 5.2 The solver

SRTIS uses a threshold that starts near alpha and falls linearly to almost zero
at the last iteration. The model is exactly zero until the threshold drops
below the largest coefficient. It is the solver of the GJI 2023 paper and of
the published Figure 4. SRTFISTA uses a fixed penalty $\lambda$ and Nesterov
momentum. It is the solver of the USArray and Africa studies and is usually
faster at the same number of iterations.

Both solvers start from the damped least-squares model. The damping $\mu$
defaults to 50. The frequency band defaults to 0 to 10 Hz.

## 5.3 The penalty

The penalty controls how much of the model survives. A large penalty removes
multiples and noise but can also remove a weak conversion. A small penalty
keeps more energy, including the red multiple streak that the mask is meant to
reject.

Choose the penalty by a measurement, not by appearance. For the noisy Figure 4
the choice was made by scanning six penalties with ten noise seeds and
measuring the area of each arrival on the published colour scale. The median
areas are in Table 1. An SRTIS alpha of 0.10 keeps every published arrival and
removes the streak outside the mask; 0.20 collapses the MD arrival.

Table: Median area (s $\times$ q) of each arrival over ten noise seeds, with
the minimum and maximum in brackets. The published Figure 4(f) gives Moho 40,
MD 16, other arrivals 0 and outside 0.

| SRTIS alpha | Moho Ps | MD Ps | outside | MD/Moho |
|---|---|---|---|---|
| 0.01 | 80.3 (55.7-100.7) | 59.3 (22.8-118.5) | 389.5 (81.3-938.8) | -0.31 |
| 0.02 | 88.1 (67.6-105.2) | 59.6 (29.9-115.6) | 167.5 (40.9-398.0) | -0.30 |
| 0.03 | 88.9 (67.3-107.9) | 62.2 (26.4-111.4) | 106.7 (35.6-241.3) | -0.30 |
| 0.05 | 83.7 (64.9-104.6) | 57.9 (18.4-105.5) | 67.5 (27.1-148.1) | -0.29 |
| 0.10 | 71.6 (51.6-85.6) | 32.7 (0.0-81.2) | 37.6 (15.5-74.8) | -0.25 |
| 0.20 | 48.7 (23.7-56.3) | 1.3 (0.0-32.3) | 17.3 (8.0-29.7) | -0.21 |

## 5.4 The deconvolution method

Use the method that matches the data you compare with. `mtc` is the standard
multitaper method as it ran, `etmt` is the extended-time method as published,
and the damped variants add a noise power to the denominator. The standard
`mtc` adds a noise amplitude to a signal power, so its damping depends on the
units of the data; for new work use `mtc_damped` or `etmt_damped`. The
`crisprf.presets` table names the method behind each published preset.

# 6. How to read the figures

![The paper's Figure 3 rebuilt by notebook 00: a layered model, its Radon model, and the gather before and after removing the negative-curvature half.](fig3.png){width=88%}

Figure 4 has four panels. Panel (a) is the layered model, with the ICB at
24 km, the Moho at 38 km and the MD at 120 km. Panel (b) is the Radon model on
intercept time and curvature: pale blue is positive curvature, the direct
conversion side, and pale pink is negative curvature, the multiple side. The
zero-curvature line is drawn. Panels (c) and (d) are the gather before and
after zeroing the negative-curvature half, with the stack below each. Positive
amplitudes are blue and point up.

![The paper's Figure 4 rebuilt by notebook 00: the noisy gather, the damped least-squares model, the masked sparse model and the filtered gather and stacks.](fig4.png){width=95%}

Figure 5 has six panels. (a) is the noisy gather, ordered from 90 degrees at
the top to 30 degrees at the bottom, with time on the top axis. (b) is its
average stack. (c) is the damped least-squares Radon model, on a colour range
of its own peak divided by three. (d) is the gather rebuilt from the sparse
model after the mask. (e) is its stack. (f) is the sparse model with the mask
drawn on it: the solid line is the reference conversion curve and the dashed
lines are the band edges. The two Radon panels have different peaks, so each
has its own colour bar. The bar ticks are fractions of that panel's peak, not
absolute amplitudes.

Two axis cautions. The paper's Figure 4 (our Figure 5) time axis spans 0 to 20 s; its last
tick label is printed 25 but is drawn at 20 s. And a curvature axis is not a
depth axis: convert a $(\tau,q)$ pair through a velocity model before quoting
a depth.

![The paper's Figure S7 rebuilt by notebook 00: the same synthetic without noise.](figS7.png){width=95%}

Figure 6 repeats Figure 5 without noise, on the same 0 to 20 s axis. It is the
cleaner test of the mask and the solver, because every remaining lobe comes
from the model and the inversion rather than from the noise.

# 7. Checks and limits

## 7.1 What was checked

The core Radon, mask, solver, migration and deconvolution functions are
compared with stored MATLAB R2022a outputs in `python/tests/data`. The exact
linear operators are tested to $10^{-10}$, the FFT-based and iterative steps to
$10^{-6}$, and the resampler to $3\times10^{-3}$. `matlab/tests/run_tests.m`
runs the same cases in MATLAB and prints the maximum relative error.

Synthetics with known answers check the whole chain. The short example in
Section 3 returns its trough at 7.83 s, the exact Ps time. Notebook 01's full
chain, on a 600-cell curvature grid, places the trough at 7.70 s, 0.13 s early;
its null model stays empty. The published Figures 3, 4 and S7 are rebuilt
from the paper's description: model, moveout curves, forward transform, damped least-squares model,
sparse model and mask are all computed by the package. Some settings of the
noisy Figure 4 are not given in the paper and were fitted to the published page;
notebook 00 lists them.

For real data, the Moho conversion at NN.WCN in the BSSA 2024 example is
published at 4.1 s. The package places it at 4.175 s, within 0.08 s of the
published pick. The other published single-station figures were not
reproduced, because their exact inputs or scripts were not available; their
saved products do not carry the axes or mask settings the figures used.

## 7.2 Known limits

- The standard `mtc` deconvolution depends on the units of the data, because
  it adds a noise amplitude to a signal power. It is kept as it ran.
- The published extended-time core `etmt` has no noise term. Use
  `etmt_damped` when you need damping.
- `forward_radon_freq` defaults to `mode="corrected"`. The old routine has an
  indexing slip in the inverse FFT when the lower band edge is 0 Hz, so traces
  rebuilt with it change with time into the trace. Use `mode="as_run"` only to
  reproduce old results. The Radon models are not affected.
- The mask and solver settings differ between papers. `crisprf.presets`
  records them; it does not choose one for you.
- A Radon panel shows relative amplitude when it is scaled to its own peak.
  Compare shapes and positions before comparing amplitudes across panels.

# 8. Function reference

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
| `fetch.fetch_waveforms` | Three-component waveforms around an event origin time. |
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
| `sparse.lambda_scan` | Mask, rebuild, stack and pick a trough over a list of models. |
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
| `plot.radon_image` | Radon image on intercept time and curvature, with the mask outline. |
| `plot.stack_panel` | Stack panel with positive blue and negative red. |
| `presets.get_preset` | One paper's recorded parameter choices and their evidence. |

# 9. Solver comparison

Both solvers were run on the synthetic of the paper's Figure 4 and Figure S7,
where the time, curvature and amplitude of six arrivals are known. Both used
the same curvature grid, frequency band and mask, and 30 iterations. The noisy
case was repeated with ten noise draws. This test is not part of the paper.

Without noise, both solvers find all six arrivals within 0.07 s and 18
curvature units of the known position, at their documented settings.

Table: Results with noise, over ten draws. "Found" counts the known arrivals
recovered, out of 60. MD/Moho is the amplitude of the mantle arrival relative
to the Moho; the true value is -0.58. "Spurious" is the median share of model
energy more than 1 s or 150 curvature units away from every known arrival.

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

# 10. FAQ and troubleshooting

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
In the test of Section 9, SRTFISTA was about six times faster than SRTIS.

**`import crisprf` fails.** Install the package from the checkout (Section 3).
Running a notebook does not put `src/` on the path by itself, except notebook
00, which adds it.

**The FDSN fetch fails.** Install the `[fetch]` extra and check the service
name and the station's operating window. The client sends no credentials, so a
service that requires a token will refuse it.

**A v7.3 `.mat` file will not load.** Install the `[io]` extra for h5py.

**Where are the paper settings?** In `crisprf.presets`. Each value has a
source entry: a paper figure or section, or a MATLAB file and its hash prefix.
A value that is not established is `None` and says so.

# 11. Where to look next

| what | where |
|---|---|
| the package API and the two forward modes | `python/README.md` |
| the MATLAB reference tree, its requirements and its tests | `matlab/README.md` |
| five worked examples, from a synthetic to raw waveforms | `python/examples/` |
| the rebuilt Figures 3, 4 and S7 as a printable file | `python/docs/gji2023_figures_3_and_4.pdf` |
| the golden tests against MATLAB | `python/tests/` and `matlab/tests/` |
| each paper's mask, solver and deconvolution settings | `crisprf.presets` |
| the figures used here | `docs/` |

The examples are the best place to start. Notebook 01 explains the equations
step by step, notebook 00 shows the published figures, and notebook 06 shows
the waveform-to-receiver-function chain. The docstrings are the reference for
arguments, shapes and units. The core functions also have tests that name the
MATLAB file and the stored output they are compared with.

# 12. Papers and citation

If you use CRISP-RF, please cite the method paper (1), and the paper whose data,
settings or results you build on.

1. Olugboji, T., Zhang, Z., Carr, S., Ekmekci, C. & Cetin, M. (2024). On the detection of upper mantle discontinuities with radon-transformed receiver functions (CRISP-RF). *Geophysical Journal International* 236(2), 748-763. <https://doi.org/10.1093/gji/ggad447>
2. Zhang, Z. & Olugboji, T. (2024). Crustal Imaging with Noisy Teleseismic Receiver Functions Using Sparse Radon Transforms. *Bulletin of the Seismological Society of America* 114, 1600-1612. <https://doi.org/10.1785/0120230254>
3. Carr, S. A. B. & Olugboji, T. (2024). A Taxonomy of Upper-Mantle Stratification in the US. *Journal of Geophysical Research: Solid Earth* 129. <https://doi.org/10.1029/2024JB028781>
4. Legre, J.-J. & Olugboji, T. (2025). The Origins of Africa's Upper Mantle Discontinuities. *Geochemistry, Geophysics, Geosystems* 26. <https://doi.org/10.1029/2025GC012315>
5. Carr, S. A. B., Olugboji, T., Park, J. & Karato, S. (2025). High-resolution mapping of North America suggests numerous low-velocity zones above and below the mantle transition zone. *Tectonophysics* 908, 230775. <https://doi.org/10.1016/j.tecto.2025.230775>
6. Olugboji, T., Legre, J.-J., Carr, S. & Sudholz, Z. (2026). The Mosaic Architecture of Continental Lithosphere. In review at *Nature Communications*.
