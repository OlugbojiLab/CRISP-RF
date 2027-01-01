function [f, X] = crisprf_rfft(x, dt)
%CRISPRF_RFFT One-sided spectrum of a real signal, with unit round trip.
%
%   [f, X] = crisprf_rfft(x, dt) returns the non-negative frequencies f (Hz)
%   and the one-sided spectrum X of the real signal x, scaled so that
%   crisprf_irfft(f, X, numel(x)) reproduces x exactly. For an even length the
%   interior bins are doubled and the Nyquist bin is not; for an odd length
%   every bin above DC is doubled. This is the standard one-sided convention,
%   written from the definition, not from any third-party source.
%
%   Inputs
%     x  - real signal, any orientation
%     dt - sample interval, s
%
%   Outputs
%     f  - column of non-negative frequencies, Hz
%     X  - column one-sided spectrum
%
%   Copyright (c) 2026 Olugboji Lab, University of Rochester
%   SPDX-License-Identifier: GPL-3.0-or-later

x = double(x(:));
n = numel(x);
X = fft(x);
nh = floor(n / 2) + 1;
X = X(1:nh);
if mod(n, 2) == 0
    X(2:nh-1) = 2 * X(2:nh-1);
else
    X(2:nh) = 2 * X(2:nh);
end
f = (0:nh-1)' / (n * dt);
end
