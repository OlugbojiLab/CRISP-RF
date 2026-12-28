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
%   Hermitian spectrum and inverse transformed to the time domain.
%
%   d = forward_radon_freq(m, dt, p, q, order, flow, fhigh, mode) selects the
%   padding and how the spectrum is filled:
%
%     'corrected' (default)  follows SeismicLab's current forward_radon_freq
%                            (M.D. Sacchi, MIT licence). The model is padded to
%                            nfft = 4*2^nextpow2(nt), the positive rows are
%                            filled on the band, and a separate loop mirrors
%                            rows nfft/2+2 : nfft from rows nfft/2 : 2. No row
%                            is written past nfft. SeismicLab normalises its
%                            offsets by their maximum before squaring; here p
%                            is a ray parameter in s/km and is used unscaled,
%                            so the same kernel is obtained by comparing with
%                            q*max(abs(p))^2 in SeismicLab's p argument.
%     'as_run'               keeps the older padding, 2*2^nextpow2(nt), and an
%                            indexing slip in the inverse FFT of the original
%                            routine. When flow = 0 the mirror of the
%                            zero-frequency row is written one row past the
%                            padded length and the inverse FFT runs on L+1
%                            points. The effect grows with time into the
%                            trace. Use this mode only to reproduce results
%                            made with the old routine and a lower band edge
%                            of 0 Hz. Above 0 Hz the slip is absent, so the
%                            modes then differ only by the padding: at
%                            flow = 1 on the stored 70-km case the lower band
%                            edge lands on 0.94 Hz against 0.98 Hz and the
%                            traces differ by 13% of the peak.
%
%   The as-run indexing slip is reproduced here on purpose; it is not a
%   property of eqs. 5 and 6b. On the stored 70-km synthetic it changes the
%   rebuilt traces by up to 48% of the peak.
%
%   fhigh at or above Nyquist: the corrected mode stops the band at
%   nfft/2+1 (Nyquist) and fills that row, as SeismicLab does for a band edge
%   between Nyquist and 1/dt. SeismicLab does not clamp the upper edge: a
%   higher edge writes rows above Nyquist that its mirror loop then
%   overwrites, and an edge at or above 1/dt makes the spectrum grow past
%   nfft in silence, so the inverse FFT runs on the wrong length.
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

if strcmp(mode, 'corrected')
    nfft = 4 * 2^nextpow2(nt);
else
    nfft = 2 * 2^nextpow2(max(nt, 2));
end
M = fft(m, nfft, 1);

if1 = max(floor(flow * nfft * dt), 0) + 1;
if isempty(fhigh)
    if2 = nfft / 2 + 1;
else
    if2 = min(floor(fhigh * nfft * dt) + 1, nfft / 2 + 1);
end

D = zeros(nfft, numel(p));
if strcmp(mode, 'corrected')
    for k = if1:if2
        omega = 2 * pi * (k - 1) / (nfft * dt);
        D(k, :) = (exp(-1i * omega * (p .^ order) * q.') * M(k, :).').';
    end
    for k = nfft/2+2:nfft
        D(k, :) = conj(D(nfft - k + 2, :));
    end
else
    k0 = max(floor(flow * nfft * dt), 0);
    if isempty(fhigh)
        k1 = nfft / 2;
    else
        k1 = min(floor(fhigh * nfft * dt), nfft / 2);
    end
    extra = 0;
    if k0 == 0
        extra = 1;
    end
    n = nfft + extra;
    D = zeros(n, numel(p));
    for k = k0:k1
        omega = 2 * pi * k / (nfft * dt);
        row = exp(-1i * omega * (p .^ order) * q.') * M(k + 1, :).';
        D(k + 1, :) = row.';
        mirror = nfft - k;
        if mirror < n
            D(mirror + 1, :) = conj(row).';
        end
    end
    D(nfft / 2 + 1, :) = 0;
end

d = real(ifft(D, [], 1));
d = d(1:nt, :);
end
