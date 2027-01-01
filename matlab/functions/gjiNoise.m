function tx = gjiNoise(tx, dt, nBad, bs2n, s2n, band)
%GJINOISE Add the band-limited noise of the GJI 2023 synthetics.
%
%   Every trace gets Gaussian noise at signal-to-noise ratio s2n, band-passed to
%   0.02-0.3 Hz. Then nBad traces, drawn at random, get more noise at ratio bs2n.
%   Call rng(k) first to fix the draw. rng(1) to rng(10) give the ten draws in
%   python/examples/data/noise_draws_10.mat.
%
%   Used for Supplementary Figures 12 and 15 of the Mosaic study.
%   Python: crisprf.gji_noise (same recipe, another random stream).
%   Differs from the GJI 2023 original in two ways: butter and filtfilt make the
%   band-pass, and randn makes the noise.
%
%   tx    receiver functions, one row per trace
%   dt    sample interval (s)
%   band  optional band (Hz)
%
%   Copyright (c) 2024-2026 Olugboji Lab, University of Rochester
%   SPDX-License-Identifier: GPL-3.0-or-later
if nargin < 6, band = [0.02 0.3]; end   % as in GJI 2023
Fs = 1/dt; [b, a] = butter(2, band/(Fs/2), 'bandpass');
np = size(tx,1); bad = randi([1 np], nBad, 1); x0 = tx;
for i = 1:np, tx(i,:) = tx(i,:) + bandNoise(x0(i,:), s2n); end
for k = 1:numel(bad), i = bad(k); tx(i,:) = tx(i,:) + bandNoise(tx(i,:), bs2n); end
    function n = bandNoise(sig, snr)
        n0 = randn(size(sig)) * sqrt(mean(sig.^2)) / snr;
        n = filtfilt(b, a, n0); n = n * (norm(n0) / norm(n));
    end
end
