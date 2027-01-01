function [y, nout] = crisprf_padpow2(x, nmin)
%CRISPRF_PADPOW2 Zero pad a signal to a power of two.
%
%   [y, nout] = crisprf_padpow2(x, nmin) pads x with trailing zeros to the
%   smallest power of two that is at least both numel(x) and nmin. With nmin
%   omitted or empty the length of x alone sets the target. Written from the
%   definition, not from any third-party source.
%
%   Inputs
%     x    - signal, any orientation
%     nmin - minimum output length (optional)
%
%   Outputs
%     y    - column vector of length nout, x followed by zeros
%     nout - the padded length, a power of two
%
%   Copyright (c) 2026 Olugboji Lab, University of Rochester
%   SPDX-License-Identifier: GPL-3.0-or-later

x = double(x(:));
n = numel(x);
if nargin < 2 || isempty(nmin)
    nmin = n;
end
need = max(n, nmin);
nout = 2^nextpow2(need);
y = zeros(nout, 1);
y(1:n) = x;
end
