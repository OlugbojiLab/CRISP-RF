function h = crisprf_fillbetween(x, upper, lower, color)
%CRISPRF_FILLBETWEEN Fill the area between two curves, with a black outline.
%
%   Used for the blue and red wiggles of the receiver-function plots.
%
%   Copyright (c) 2026 Olugboji Lab, University of Rochester
%   SPDX-License-Identifier: GPL-3.0-or-later
x = x(:)'; upper = upper(:)'; lower = lower(:)';
hold on;
h = patch([x, x(end:-1:1)], [upper, lower(end:-1:1)], color, 'EdgeColor', 'k');
hold off;
end
