function y = crisprf_irfft(f, X, n)
%CRISPRF_IRFFT Inverse of crisprf_rfft: real signal from a one-sided spectrum.
%
%   y = crisprf_irfft(f, X, n) rebuilds the Hermitian full spectrum from the
%   one-sided spectrum X (non-negative frequencies f) and returns the first n
%   samples of the real inverse transform. It is the exact inverse of
%   crisprf_rfft for a real signal of length n. Written from the definition,
%   not from any third-party source.
%
%   Inputs
%     f - column of non-negative frequencies, Hz
%     X - column one-sided spectrum
%     n - length of the original signal
%
%   Output
%     y - real signal, column, length n
%
%   Copyright (c) 2026 Olugboji Lab, University of Rochester
%   SPDX-License-Identifier: GPL-3.0-or-later

X = double(X(:));
nh = floor(n / 2) + 1;
if numel(X) ~= nh
    error('crisprf_irfft:length', 'X has %d bins; length %d needs %d', numel(X), n, nh);
end
if numel(f) ~= nh
    error('crisprf_irfft:length', 'f has %d bins; length %d needs %d', numel(f), n, nh);
end

Y = zeros(n, 1);
if mod(n, 2) == 0
    Y(1:nh) = X;
    Y(2:nh-1) = X(2:nh-1) / 2;
    Y(nh) = real(X(nh));
    Y(nh+1:end) = conj(Y(nh-1:-1:2));
else
    Y(1:nh) = X;
    Y(2:nh) = X(2:nh) / 2;
    Y(nh+1:end) = conj(Y(nh:-1:2));
end
y = real(ifft(Y));
end
