function y = crisprf_resample(told, yold, tnew, method)
%CRISPRF_RESAMPLE Resample a trace onto a new time axis.
%
%   y = crisprf_resample(told, yold, tnew) interpolates the trace yold, sampled
%   on the strictly increasing axis told, onto the axis tnew with a cubic
%   spline (interp1 'spline'). This is a general-purpose resampler, not a
%   reproduction of the reference band-limited interpolator: the reference uses
%   a windowed sinc with 8 points and a Gaussian window, so the two differ, and
%   the difference is reported by the test rather than driven to zero.
%
%   y = crisprf_resample(..., method) selects the interp1 method: 'spline'
%   (default), 'pchip' or 'linear'. Samples of tnew outside told are set to
%   zero.
%
%   Inputs
%     told   - original time axis, s, strictly increasing
%     yold   - original trace
%     tnew   - target time axis, s
%     method - interp1 method (optional)
%
%   Output
%     y      - resampled trace, column, same length as tnew
%
%   Copyright (c) 2026 Olugboji Lab, University of Rochester
%   SPDX-License-Identifier: GPL-3.0-or-later

if nargin < 4 || isempty(method)
    method = 'spline';
end
told = double(told(:));
yold = double(yold(:));
tnew = double(tnew(:));
if numel(told) ~= numel(yold)
    error('crisprf_resample:length', 'told has %d samples but yold has %d', ...
        numel(told), numel(yold));
end

inside = tnew >= told(1) & tnew <= told(end);
y = zeros(numel(tnew), 1);
if any(inside)
    y(inside) = interp1(told, yold, tnew(inside), method);
end
end
