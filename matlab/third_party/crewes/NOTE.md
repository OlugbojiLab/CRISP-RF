# CREWES files: replaced, not shipped

The nine CREWES routines used by the public code (`fftrl ifftrl filtspec gauss
hilbm interpbl mwindow padpow2 stat`) are not in this tree. Their behaviour is
reproduced by `../../functions/crisprf_{rfft,irfft,padpow2,gauss,resample,tshift}.m`,
written from the equations, because the CREWES header forbids redistribution
and translation. This folder is kept as a marker so the absence is explicit.
