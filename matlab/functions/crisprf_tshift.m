function y = crisprf_tshift(x, dt, shift)
%CRISPRF_TSHIFT Band-limited fractional time shift of a sampled trace.
%
%   y = crisprf_tshift(x, dt, shift) returns y(t) = x(t - shift), with a
%   positive shift moving the trace later. The trace is zero padded to a power
%   of two long enough to hold the whole shift, multiplied in the frequency
%   domain by exp(-2*pi*i*f*shift) and by a smooth high cut just below Nyquist,
%   then inverted. The part shifted past the end of the record stays zero.
%
%   The high cut is one up to ceil(f0/df) and 0.01 + exp(-((f-f0)/w).^2) above
%   it, with fN the Nyquist frequency, w = 0.1*fN and
%   f0 = 0.9*fN - w*sqrt(3*log(10)/20). It is slightly above one at the join,
%   as the reference behaviour is; the taper keeps the phase ramp from ringing
%   at Nyquist after a fractional shift.
%
%   Written from the behaviour specification, not from any third-party source.
%
%   Inputs
%     x     - real trace, any orientation
%     dt    - sample interval, s
%     shift - time shift, s (positive = later)
%
%   Output
%     y     - shifted trace, same shape as x
%
%   Copyright (c) 2026 Olugboji Lab, University of Rochester
%   SPDX-License-Identifier: GPL-3.0-or-later

wasrow = isrow(x);
x = double(x(:));
n = numel(x);

need = n + abs(ceil(shift / dt)) + 1;
nfft = 2^nextpow2(need);

xp = zeros(nfft, 1);
xp(1:n) = x;

df = 1 / (nfft * dt);
fnyq = 0.5 / dt;
w = 0.1 * fnyq;
f0 = 0.9 * fnyq - w * sqrt(3 * log(10) / 20);
kcut = ceil(f0 / df);

nh = floor(nfft / 2) + 1;
f = (0:nh-1)' * df;
spec = fft(xp);
spec = spec(1:nh);
spec = spec .* exp(-2i * pi * f * shift);

highcut = ones(nh, 1);
highcut(kcut+1:end) = 0.01 + exp(-((f(kcut+1:end) - f0) / w).^2);
spec = spec .* highcut;
spec(end) = real(spec(end));

full = zeros(nfft, 1);
full(1:nh) = spec;
if mod(nfft, 2) == 0
    full(nh+1:end) = conj(spec(nh-1:-1:2));
else
    full(nh+1:end) = conj(spec(nh:-1:2));
end

y = real(ifft(full));
y = y(1:n);
if wasrow
    y = y.';
end
end
