# Sacchi / SAIG files

Source: Signal Analysis and Imaging Group (M.D. Sacchi), SeismicLab. Three
files (`radon3d_forward.m`, `forward_radon_freq_umd.m`, `seismic.m`) state
"Copyright (C) 2008, Signal Analysis and Imaging Group" and GPL-3.0 or later.
The full licence is at <https://www.gnu.org/licenses/gpl-3.0.txt>.

`radon3d_forward_adjoint.m` has no licence statement in the file. It probably
comes from SeismicLab too. It is the
adjoint of `radon3d_forward.m` and is treated as the same GPL-3.0-or-later
family. No lab header was added and no code was changed.

`radon3d_pinv.m` was once grouped with these files, but its header
says "Author: Tolulope Olugboji" and it has no licence statement. It is lab
code and lives in `../../functions/radon3d_pinv.m`.

## `forward_radon_freq_umd.m` (note added 2026-12-27)

Kept unchanged, because it reproduces the published figures. It has an
indexing slip in the inverse FFT when `flow = 0`: the mirror of the
zero-frequency row is written one row past the padded length, so the inverse
FFT runs on `L+1` points and the effect on the rebuilt traces grows with time
into the trace. The Radon models are not affected. Use `../../functions/forward_radon_freq.m` with its
default `mode = 'corrected'` for new work; its `'as_run'` mode reproduces this
file. SeismicLab's current `forward_radon_freq.m` does not have the slip; the
`corrected` mode follows it.
