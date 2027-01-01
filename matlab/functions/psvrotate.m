function [P, S, H] = psvrotate(Z, R, T, rayp, pvel, svel)
%PSVROTATE Rotate Z and R to P and SV with the free-surface transfer matrix.
%
%   Rondenay (2009), Surveys in Geophysics 30, 377-405, eq. 3, for a free
%   surface over a half-space. T is returned as H.
%   Python: crisprf.rotate_psv.
%
%   Z, R, T     one event per column
%   rayp        ray parameter of each event (s/km)
%   pvel, svel  near-surface velocities (km/s)
%
%   Copyright (c) 2026 Olugboji Lab, University of Rochester
%   SPDX-License-Identifier: GPL-3.0-or-later
p = rayp(:)';
qp = sqrt(1/pvel^2 - p.^2);                 % vertical slownesses
qs = sqrt(1/svel^2 - p.^2);
half = 0.5 - svel^2 * p.^2;
P = half ./ (pvel*qp) .* Z + svel^2/pvel * p .* R;
S = -svel * p .* Z + half ./ (svel*qs) .* R;
H = T;
end
