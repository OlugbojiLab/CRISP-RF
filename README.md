# CRISP-RF: Clean Receiver-function Imaging using SParse Radon Filters

CRISP-RF turns a Ps receiver-function gather into a cleaner image of the crust
and upper mantle. A teleseismic P wave converts to S at each discontinuity, and
the conversion arrives at a time that grows with ray parameter in a way that
depends on the conversion depth. Crustal multiples arrive at the same times as
deeper conversions but with a different moveout. CRISP-RF separates the two by
transforming the gather into a sparse parabolic Radon model, keeping only the
moveout band of the direct conversion with a diagonal mask, and rebuilding the
receiver functions from the surviving model. The method is for seismologists and
students who image discontinuities under a station, a common-conversion-point
stack or a regional array, and it is available here in Python and in the
original MATLAB.

**New here? Read the [user guide (PDF)](docs/CRISP-RF_user_guide.pdf).** It explains the
method, works through an example, and helps you choose settings.

![Figure 4 of Olugboji et al. (2024), rebuilt by the package](docs/fig4.png)

*Figure 4 of Olugboji et al. (2024), rebuilt by
`python/examples/00_gji_figures_3_4.ipynb` from the paper's model and noise
model. Positive amplitudes are blue.*

## What is in the repository

| part | goal |
|---|---|
| `python/` | the `crisp-rf` package (MIT): Radon operators, the SRTIS and SRTFISTA solvers, the diagonal mask, moveout correction and stacking, multitaper deconvolution, waveform preprocessing, FDSN download, distance bins, plotting and per-paper presets. The core functions are tested against the MATLAB reference. |
| `matlab/` | the MATLAB reference implementation (lab code GPL-3.0-or-later): functions, the station workflow, the paper figure script, the third-party files each example needs, and regression tests against stored goldens. |
| `python/examples/` | nine notebooks, from a synthetic with a known answer to raw waveforms, and a rebuild of the published Figures 3, 4 and S7. |
| `python/docs/gji2023_figures_3_and_4.pdf` | a printable copy of the three rebuilt figures. |
| `docs/CRISP-RF_user_guide.pdf` | the user guide: the method, a worked example, how to choose the mask and solver settings, how to read the figures, checks and limits, frequently asked questions, function reference and troubleshooting. |
| `docs/guide/` | the LaTeX source of the user guide and its build script. |
| `docs/` | the figures used by this README and the user guide. |
| `Dockerfile` | a ready-made environment with Python, the package, JupyterLab, the notebooks and the tests, for users who do not want to install anything but Docker. See `docs/docker.md`. |

## Install and a 5-minute start

```bash
git clone https://github.com/OlugbojiLab/CRISP-RF
cd CRISP-RF
python -m pip install "./python[examples]"
```

The package is not on PyPI yet. The command above installs it from the checkout,
with matplotlib and Jupyter for the notebooks. Then open
`python/examples/01_synthetic_70km_thin_crust.ipynb` in Jupyter and run the
cells. It builds a 70-km conversion under a 20-km crust, inverts the gather with
SRTFISTA, masks the model and rebuilds the receiver functions. The recovered
trough is at 7.70 s, 0.13 s before the exact Ps time of 7.83 s.

A shorter first run, without a notebook:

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

It prints `Ps trough at 7.83 s`.

### Or use Docker

With Docker installed, two commands build the image and open the notebooks:

```bash
docker build -t crisprf-v01 .
docker run --rm -p 127.0.0.1:8888:8888 --name crisprf-v01-jupyter crisprf-v01
```

Open the address that the terminal prints. `docs/docker.md` explains how to run
the tests or your own scripts, and how to stop it.

## Which notebook do I read first?

Start with **00**: it rebuilds the figures of the method paper and shows what
CRISP-RF does to a gather, with and without noise. Then read **01**, which follows
one synthetic conversion through every step and states the equations. After
that, pick by task.

| if you want to | read |
|---|---|
| **start here:** see what the method does, on the paper's Figures 3, 4 and S7 | [`00_gji_figures_3_4.ipynb`](python/examples/00_gji_figures_3_4.ipynb) |
| learn the method on a synthetic with a known answer | [`01_synthetic_70km_thin_crust.ipynb`](python/examples/01_synthetic_70km_thin_crust.ipynb) |
| start from raw three-component waveforms and make receiver functions | [`06_waveforms_to_receiver_function.ipynb`](python/examples/06_waveforms_to_receiver_function.ipynb) |
| compare SRTIS with SRTFISTA on one real station, step by step | [`02_srtis_step_by_step_KMBL.ipynb`](python/examples/02_srtis_step_by_step_KMBL.ipynb) |
| follow a negative arrival near 70 km at three real stations | [`03_shallow_real_KOM_PSA00_SRDT.ipynb`](python/examples/03_shallow_real_KOM_PSA00_SRDT.ipynb) |
| check whether the mask fits the crust and mantle of 676 real stations | [`04_mask_robustness.ipynb`](python/examples/04_mask_robustness.ipynb) |
| check whether crustal multiples reach the mask at the same stations | [`05_crustal_multiples_and_the_mask.ipynb`](python/examples/05_crustal_multiples_and_the_mask.ipynb) |
| see which solver to trust on noisy data, and why | [`07_srtis_vs_srtfista.ipynb`](python/examples/07_srtis_vs_srtfista.ipynb) |
| take one station from public records to a filtered receiver function | [`08_cn_ulm_waveforms_to_filtered_rf.ipynb`](python/examples/08_cn_ulm_waveforms_to_filtered_rf.ipynb) |

## Papers that use CRISP-RF

- **Olugboji, Zhang, Carr, Ekmekci & Cetin (2024).** *On the detection of upper
  mantle discontinuities with radon-transformed receiver functions (CRISP-RF).*
  Geophysical Journal International 236, 748-763.
  [doi:10.1093/gji/ggad447](https://doi.org/10.1093/gji/ggad447). Introduces the
  method and demonstrates it on synthetic data and on real data from a single
  station, a common-conversion-point stack and ocean islands.
- **Zhang & Olugboji (2024).** *Crustal Imaging with Noisy Teleseismic Receiver
  Functions Using Sparse Radon Transforms.* Bulletin of the Seismological
  Society of America 114, 1600-1612.
  [doi:10.1785/0120230254](https://doi.org/10.1785/0120230254). Applies a
  sparsity-promoting Radon transform with a crustal mask to denoise Ps receiver
  functions, on a synthetic experiment and a Sierra Nevada example.
- **Carr & Olugboji (2024).** *A Taxonomy of Upper-Mantle Stratification in the
  US.* Journal of Geophysical Research: Solid Earth 129.
  [doi:10.1029/2024JB028781](https://doi.org/10.1029/2024JB028781). Applies
  CRISP-RF to USArray Ps receiver functions and clusters the filtered traces
  into a taxonomy of upper-mantle layering.
- **Legre & Olugboji (2025).** *The Origins of Africa's Upper Mantle
  Discontinuities.* Geochemistry, Geophysics, Geosystems 26.
  [doi:10.1029/2025GC012315](https://doi.org/10.1029/2025GC012315). Applies
  CRISP-RF with SRTFISTA to African Ps receiver functions to map the depth and
  polarity of upper-mantle discontinuities.
- **Carr, Olugboji, Park & Karato (2025).** *High-resolution mapping of North
  America suggests numerous low-velocity zones above and below the mantle
  transition zone.* Tectonophysics 908, 230775.
  [doi:10.1016/j.tecto.2025.230775](https://doi.org/10.1016/j.tecto.2025.230775).
  Uses CRISP-RF radon filtering and migration to map low-velocity zones above
  and below the mantle transition zone beneath North America.

- **Olugboji, Legre, Carr, Sudholz & Waszek.** *The Mosaic Architecture of Continental Lithosphere.*
  In review at Nature Communications. Applies CRISP-RF with SRTFISTA to stations
  on every continent. Notebooks 01 to 03 and their MATLAB twins reproduce its
  Supplementary Figures 12 to 15.

A related project, [iRADNet](https://github.com/OlugbojiLab/iRADNet), unrolls
the sparse Radon iteration into a neural network and is built on CRISP-RF.

## Citation

If you use CRISP-RF in your work, please cite the method paper (1), and the
paper whose data, settings or results you build on:

1. Olugboji, T., Zhang, Z., Carr, S., Ekmekci, C. & Cetin, M. (2024). On the
   detection of upper mantle discontinuities with radon-transformed receiver
   functions (CRISP-RF). *Geophysical Journal International* 236(2), 748-763.
   https://doi.org/10.1093/gji/ggad447
2. Zhang, Z. & Olugboji, T. (2024). Crustal Imaging with Noisy Teleseismic
   Receiver Functions Using Sparse Radon Transforms. *Bulletin of the
   Seismological Society of America* 114, 1600-1612.
   https://doi.org/10.1785/0120230254
3. Carr, S. A. B. & Olugboji, T. (2024). A Taxonomy of Upper-Mantle
   Stratification in the US. *Journal of Geophysical Research: Solid Earth*
   129. https://doi.org/10.1029/2024JB028781
4. Legre, J.-J. & Olugboji, T. (2025). The Origins of Africa's Upper Mantle
   Discontinuities. *Geochemistry, Geophysics, Geosystems* 26.
   https://doi.org/10.1029/2025GC012315
5. Carr, S. A. B., Olugboji, T., Park, J. & Karato, S. (2025). High-resolution
   mapping of North America suggests numerous low-velocity zones above and below
   the mantle transition zone. *Tectonophysics* 908, 230775.
   https://doi.org/10.1016/j.tecto.2025.230775
6. Olugboji, T., Legre, J.-J., Carr, S. A. B., Sudholz, Z. J. & Waszek, L. The Mosaic Architecture of Continental Lithosphere.
   In review at *Nature Communications*.

The SRTFISTA algorithm used for the USArray data set is released as Carr, S.
and Olugboji, T. (2024), *URseismology/USMantleTax: Preprint Release*, Zenodo,
doi:10.5281/zenodo.10452228. For the software itself, see
`CITATION.cff`.

## Licence

`LICENSE` says which licence covers what. `python/` is MIT (`python/LICENSE`). The lab-written code in `matlab/` is
GPL-3.0-or-later (`matlab/LICENSE`); the third-party files there keep their own
licences (`matlab/LICENSES.md`).

### How it was checked, and the known limits

- <sub>**Synthetics with known answers.** The short example above returns its trough at 7.83 s, the exact Ps time. Notebook 01's full chain, on a 600-cell curvature grid, places it at 7.70 s, 0.13 s early; its null model stays empty.</sub>
- <sub>**MATLAB outputs.** The core Radon, mask, solver, migration and deconvolution functions have stored MATLAB R2022a goldens in `python/tests/data`, and `python/tests` compares the Python output with them. `matlab/tests/run_tests.m` runs the same cases in MATLAB and prints the maximum relative error. The tolerances are `1e-10` for the exact linear operators, `1e-6` for FFT-based and iterative steps and `3e-3` for the resampler.</sub>
- <sub>**The example notebooks.** Notebooks 00-08 run from top to bottom on the bundled data.</sub>
- <sub>**Real stations.** Notebooks 02 and 03 reproduce Supplementary Figures 13 and 14 of the Mosaic study at AU.KMBL, MY.KOM, AU.PSA00 and TM.SRDT, for example 7.35, 7.28 and 7.31 s at the last three. They stop if a value is out of range.</sub>
- <sub>**The published single-station figures of the other papers were not reproduced**, because their exact inputs or scripts were not available. Their saved products do not carry the axes or mask settings the figures used.</sub>

<sub>Known limits of this release:</sub>

- <sub>The standard multitaper deconvolution (`mtc`) adds a noise amplitude to a signal power, so its damping depends on the units of the data. It is kept as it ran; use `mtc_damped` or `etmt_damped` for new work.</sub>
- <sub>The extended-time method as published (`etmt`) has no noise term. The damped variant `etmt_damped` is separate.</sub>
- <sub>`forward_radon_freq` defaults to `mode="corrected"`. The old routine has an indexing slip in the inverse FFT when the lower band edge is 0 Hz, so traces rebuilt with it change with time into the trace. `corrected` follows SeismicLab's current routine; `mode="as_run"` reproduces the old results. The Radon models themselves are not affected.</sub>
- <sub>The mask and solver settings differ between papers. `crisprf.presets` records each paper's choice with its evidence; it does not harmonise them.</sub>
