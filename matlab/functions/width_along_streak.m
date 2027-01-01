function [width, offset, dq, y] = width_along_streak(m, t, q, arrival, p2)
%WIDTH_ALONG_STREAK How compact an arrival is in a Radon model.
%
%   Reads the model along the line tau + q*p2 = const through an arrival and
%   measures the width at half of the peak. The peak is searched within 200 of
%   the arrival in curvature, and the edges within 500.
%
%   Used for Supplementary Figure 13 (j, k) of the Mosaic study.
%   Python: width_along_streak in notebook 02.
%
%   m        Radon model, time x curvature
%   t, q     its axes
%   arrival  [tau q] of the arrival
%   p2       mean of the squared ray parameters
%   offset   curvature of the peak minus that of the arrival
%   dq, y    the profile
%
%   Copyright (c) 2024-2026 Olugboji Lab, University of Rochester
%   SPDX-License-Identifier: GPL-3.0-or-later

line = linspace(-790, 790, 801);
tau = arrival(1) - (line - arrival(2)) * p2;
in = tau >= t(1) & tau <= t(end) & abs(line - arrival(2)) <= 600;
dq = line(in) - arrival(2);
y = interp2(q, t, m, line(in), tau(in));

a = abs(y); a(abs(dq) > 500) = 0;
near = find(abs(dq) <= 200);
[~, k] = max(a(near)); k = near(k);
low = find(a < a(k) / 2);
left = max(low(low < k)); right = min(low(low > k));
if isempty(left),  left  = find(abs(dq) <= 500, 1, 'first'); end
if isempty(right), right = find(abs(dq) <= 500, 1, 'last');  end
width = dq(right) - dq(left);
offset = dq(k);
end
