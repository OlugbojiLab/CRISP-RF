# Other third-party files

The source, licence and citation of each file are in `../../LICENSES.md`. The
files were not changed.

- `irisFetch.m` is the MATLAB client of the IRIS (now EarthScope) data centre. The
  download functions call it. Its header states LGPL-3.0 or later. It needs the
  IRIS Java library.
- `Matlab_TauP.m` is a wrapper around TauP (LGPL-3.0). It came with the IRIS
  MATLAB tools and states no licence of its own. It needs the TauP Java library,
  which is not shipped.

The Python package needs neither: it uses ObsPy for both jobs.
