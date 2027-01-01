# Other third-party files

Neither file states a licence in its header. The source and the citation for each
are in `../../LICENSES.md`. They were not changed.

- `irisFetch.m` is the MATLAB client of the IRIS (now EarthScope) data centre. The
  download functions call it.
- `Matlab_TauP.m` is a wrapper around TauP (LGPL-3.0). It calls four helpers that
  are not shipped, so it cannot run as shipped.

The Python package needs neither: it uses ObsPy for both jobs.
