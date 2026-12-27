function d = forward_radon_freq(m, dt, p, q, order, flow, fhigh, mode)
%FORWARD_RADON_FREQ Time-domain forward parabolic/linear Radon transform.
%
%   d = forward_radon_freq(m, dt, p, q) rebuilds receiver functions from a
%   Radon model. Written from the GJI 2023 equations (Olugboji, Zhang, Carr,
%   Ekmekci & Cetin, Geophys. J. Int. 236, 748-763), eqs. 5 and 6b:
%
%       D(omega, p) = sum_q exp(-i*omega*q*p^order) M(omega, q)
%
%   applied per frequency on the band flow <= f <= fhigh, mirrored into a
%   Hermitian spectrum and inverse transformed to the time domain. The model
%   is zero padded to L = 2*2^ceil(log2(max(nt,2))) samples first.
%
%   d = forward_radon_freq(m, dt, p, q, order, flow, fhigh, mode) selects how
%   the lower band edge is handled:
%
%     'corrected' (default)  the inverse FFT runs on L points. This is the
%                            mathematically clean band-limited forward.
%     'as_run'               when flow = 0 the Hermitian mirror of the DC row
%                            is written one row past L, so MATLAB grows the
%                            spectrum and the inverse FFT runs on L+1 points.
%                            The rebuilt traces are slightly distorted. Use
%                            this mode only to reproduce results made with
%                            the as-run routine and a lower band edge of
%                            0 Hz. The two modes agree for flow > 0.
%
%   The as-run array growth is a known fault of the original routine and is
%   reproduced here on purpose; it is not a property of eqs. 5 and 6b.
%
%   Inputs
%     m     - Radon model, nt x nq, time domain
%     dt    - sample interval, s
%     p     - ray parameters, s/km
%     q     - curvatures, s/(s/km)^2
%     order - 2 for parabolic moveout (default), 1 for linear
%     flow  - lower band edge, Hz (default 0)
%     fhigh - upper band edge, Hz (default Nyquist)
%     mode  - 'corrected' (default) or 'as_run'
%
%   Output
%     d     - receiver functions, nt x np
%
%   Copyright (c) 2026 Olugboji Lab, University of Rochester
%   SPDX-License-Identifier: GPL-3.0-or-later

if nargin < 5 || isempty(order), order = 2; end
if nargin < 6 || isempty(flow),  flow  = 0; end
if nargin < 7, fhigh = []; end
if nargin < 8 || isempty(mode), mode = 'corrected'; end
if ~any(strcmp(mode, {'corrected', 'as_run'}))
    error('forward_radon_freq:mode', 'mode must be ''corrected'' or ''as_run''');
end

m = double(m);
p = double(p(:));
q = double(q(:));
[nt, nq] = size(m);
if numel(q) ~= nq
    error('forward_radon_freq:shape', 'q has %d values but m has %d columns', numel(q), nq);
end

L = 2 * 2^nextpow2(max(nt, 2));
M = fft(m, L, 1);

k0 = max(floor(flow * L * dt), 0);
if isempty(fhigh)
    k1 = L / 2;
else
    k1 = min(floor(fhigh * L * dt), L / 2);
end

extra = 0;
if strcmp(mode, 'as_run') && k0 == 0
    extra = 1;
end
n = L + extra;

D = zeros(n, numel(p));
for k = k0:k1
    omega = 2 * pi * k / (L * dt);
    row = exp(-1i * omega * (p .^ order) * q.') * M(k + 1, :).';
    D(k + 1, :) = row.';
    mirror = L - k;
    if mirror < n
        D(mirror + 1, :) = conj(row).';
    end
end
D(L / 2 + 1, :) = 0;

d = real(ifft(D, [], 1));
d = d(1:nt, :);
end
