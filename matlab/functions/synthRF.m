function [tx, T] = synthRF(H, Vp, Vs, amp, rayP, t, sigma)
%SYNTHRF Synthetic Ps receiver functions for a layered model.
%
%   Each interface adds three pulses, Ps, PpPs and PpSs, at their exact arrival
%   times (travelTimesAppx, option 2, Zhu & Kanamori 2000). The exact times are
%   not parabolic, so the Radon basis is not the model that made the data.
%
%   Used for Supplementary Figures 12 and 15 of the Mosaic study.
%   Python: crisprf.synth_rf.
%
%   H, Vp, Vs  layer thickness and velocities, top first; the last H is 0
%   amp        number of interfaces x 3, amplitudes of Ps, PpPs and PpSs
%   rayP, t    ray parameters (s/km) and time axis (s)
%   sigma      width of the Gaussian pulse (s)
%   tx         receiver functions, one row per ray parameter
%   T          arrival times, ray parameter x phase x interface
%
%   Copyright (c) 2024-2026 Olugboji Lab, University of Rochester
%   SPDX-License-Identifier: GPL-3.0-or-later
np = numel(rayP); nI = size(amp,1); tx = zeros(np, numel(t)); T = zeros(np, 3, nI);
for i = 1:nI
    [t1, t2, t3] = travelTimesAppx(Vp, Vs, H, rayP, i, 2);
    T(:,:,i) = [t1(:) t2(:) t3(:)];
    for j = 1:3
        if amp(i,j) == 0, continue; end
        tx = tx + amp(i,j) * exp(-((t - T(:,j,i)) / sigma).^2);
    end
end
end
