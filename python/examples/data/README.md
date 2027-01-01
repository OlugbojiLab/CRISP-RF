# Data of the example notebooks

Every file here is a small input or a stored table that a notebook reads. The
MATLAB scripts in `matlab/examples/` read the same files.

| file | what it holds | read by |
|---|---|---|
| `synthetic_70km_signal.mat` | synthetic receiver functions: a 20-km crust and a 5% S-wave drop at 70 km, with noise | notebook 01 |
| `synthetic_70km_null.mat` | the same crust without the drop at 70 km | notebook 01 |
| `noise_draws_10.mat` | ten noise draws of both models, in single precision; the first draw is the two files above | notebook 01 |
| `kmbl_gji_fig7_gather.mat` | AU.KMBL, the binned gather of Fig. 7 of GJI 2023, 80 traces | notebook 02 |
| `kom_mosaic_gather.mat` | MY.KOM, the binned gather of the Mosaic study, 1 to 35 s | notebook 03 |
| `psa00_mosaic_gather.mat` | AU.PSA00, as above | notebook 03 |
| `srdt_mosaic_gather.mat` | TM.SRDT, as above | notebook 03 |
| `mosaic_stations.csv` | the 676 stations of the Mosaic study: position, discontinuity depths (km), category and shear-velocity anomaly (%) in two tomographic models | notebooks 04 and 05 |
| `mosaic_station_crust.npz` | the CRUST1.0 layers below these stations, written by `make_station_crust.py` | notebooks 04 and 05 |
| `waveforms_demo.npz` | four raw three-component records of CN.GGN | notebook 06 |
| `solver_seeds.csv` | both solvers on ten noise draws, written by `solver_seeds.py` | notebook 07 |
| `cn_ulm_raw.npz` | ten of the 249 public records of CN.ULM | notebook 08 |
| `cn_ulm_events.csv` | the 249 events | notebook 08 |
| `cn_ulm_binned_gather.npz` | CN.ULM receiver functions made from those public records, 60 bins | notebook 08 |
| `cn_ulm_RF.mat` | the same gather in the lab's `_RF.mat` layout, for `crisprf run` | `cn_ulm_config.yaml` |
| `cn_ulm_bootstrap.csv`, `cn_ulm_null.csv`, `cn_ulm_variants.csv` | results of the CN.ULM tests, written with the scripts in `scripts/` | notebook 08 |
| `cn_ulm_window.csv` | the CN.ULM trough for six starts of the signal window and for averages over starts; the draws are event resamplings at penalty 0.9 | the user guide and notebook 08 |

## Where the files come from

- **The synthetics.** Made in MATLAB R2022a with `synthRF` and then
  `gjiNoise(tx, 0.025, 6, 0.5, 1)`, both in `matlab/functions/`. Draw k starts
  from `rng(k)`, k = 1 to 10. `matlab/examples/example_01_synthetic_70km_thin_crust.m`
  makes the first draw again and compares it with the stored file.
- **The three stations of the Mosaic study.** Cut from the study's receiver
  functions (`<station>_raw_rf.mat`; sha256 `22593887...` for MY.KOM,
  `9ceafa98...` for AU.PSA00, `e1c2fec2...` for TM.SRDT) to 1 to 35 s. Nothing
  else was changed. The study inverts 6 to 35 s.
- **The 676 stations.** Nine columns of the public tables `Data_Global_R1Meta.csv`
  and `Data_Global_R1Prop.csv` in
  [GlobalUMDTax](https://github.com/OlugbojiLab/GlobalUMDTax).
- **The crust below them.** CRUST1.0 (Laske, Masters, Ma and Pasyanos, 2013,
  *Geophys. Res. Abstracts* 15, EGU2013-2658), cut with
  `scripts/make_station_crust.py`.
- **AU.KMBL.** Made with `MTCRF`, P = 2.5, K = 2, a 2 Hz low-pass and bins 8
  degrees wide, for GJI 2023.
- **CN.ULM.** Made only from public records by `scripts/fetch_cn_ulm.py`. It is
  not the gather of the Mosaic study.
- **CN.GGN.** EarthScope public records, cut to 270 s.
