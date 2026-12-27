function g = crisprf_gauss(f, f0, fwidth)
%CRISPRF_GAUSS Gaussian frequency response centred on f0.
%
%   g = crisprf_gauss(f, f0, fwidth) returns exp(-((f - f0)/fwidth).^2), the
%   Gaussian band used as a building block of the band-pass filters. It peaks
%   at one on f0, is symmetric about f0, and falls to exp(-1) at
%   f0 +- fwidth. Written from the definition, not from any third-party source.
%
%   Inputs
%     f      - frequencies, Hz
%     f0     - centre frequency, Hz
%     fwidth - half-width at 1/e, Hz
%
%   Output
%     g      - response, same shape as f
%
%   Copyright (c) 2026 Olugboji Lab, University of Rochester
%   SPDX-License-Identifier: GPL-3.0-or-later

g = exp(-((double(f) - f0) / fwidth).^2);
end
