# crisp-rf: CRISP-RF in Python

Python implementation of **CRISP-RF** (Clean Receiver-function Imaging using SParse
Radon Filters), the sparse Radon transform plus diagonal masking workflow for Ps
receiver functions described by Olugboji et al. (2023, *Geophys. J. Int.*).

The package is a port of the lab's validated MATLAB reference code. The MATLAB tree
stays in this repository under `matlab/` with its own licences; this `python/`
package is MIT licensed.

## Install

```bash
pip install crisp-rf              # numpy/scipy core
pip install "crisp-rf[fetch]"     # adds obspy for travel times and waveform access
pip install "crisp-rf[plot]"      # adds matplotlib for the plotting helpers
```

From a checkout:

```bash
pip install -e "python[dev]"
pytest python
```

## Modules

| module | MATLAB reference | contents |
|---|---|---|
| `crisprf.mask` | `KdiagMask`, `KdiagMask2` | diagonal curvature mask, one function with a band parameter |
| `crisprf.synth` | `synthRF`, `gjiNoise`, `gauss` | synthetic Ps receiver functions and the GJI noise model |
| `crisprf.times` | `get_q_t`, `travelTimesAppx`, `calculateArrivalTimes`, `raypToEpiDist` | moveout curves and travel times |
| `crisprf.migrate` | `migrateAndStackRF`, `migPWS`, `pws_stack` | moveout correction and phase-weighted stacking |
| `crisprf.radon` | `radon3d_forward` and friends | placeholder, written in a later stage |
| `crisprf.sparse` | `srtis`, `sparse_inverse_radon_fista` | placeholder, written in a later stage |

## Conventions

* `q` (curvature) is in s/(s/km)^2; `p` (ray parameter) in s/km; times in s.
* Interface indices (`target`, `Hi`) are **1-based**, as in the MATLAB and the papers.
* No function carries a hard-coded time axis: `t0` and `dt` are arguments, because
  stations differ (see the `lambdaScan` warning in the project notes).
* One mask function: the GJI band (centre ±50) is the default, the Mosaic band
  (−10 to +300) is selected through `crisprf.presets`.

## Licence

`python/` is MIT (see `LICENSE`). The MATLAB code keeps its own licences.

## Citation

See `CITATION.cff`. The method paper is:

> Olugboji, T., Zhang, Z., Carr, S., Ekmekci, C. & Cetin, M. (2024). On the
> detection of upper mantle discontinuities with radon-transformed receiver
> functions (CRISP-RF). *Geophysical Journal International* 236(2), 748–763.
> doi:10.1093/gji/ggad447
