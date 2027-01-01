function [L, Q, T] = lqtrotate(Z, R, T, rayp, pvel)
%LQTROTATE Rotate Z and R to L and Q by the incidence angle of P.
%
%   The angle i follows from the ray parameter, sin(i) = pvel * rayp, and then
%   L = cos(i) Z + sin(i) R and Q = -sin(i) Z + cos(i) R. T is unchanged.
%   Python: crisprf.rotate_lqt.
%
%   Z, R, T  one event per column
%   rayp     ray parameter of each event (s/km); pvel in km/s
%
%   Copyright (c) 2026 Olugboji Lab, University of Rochester
%   SPDX-License-Identifier: GPL-3.0-or-later
s = pvel * rayp(:)';
c = sqrt(1 - s.^2);
L = c .* Z + s .* R;
Q = c .* R - s .* Z;
end
