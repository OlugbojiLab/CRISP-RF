function [H, kappa, kappas, score] = fit_crust_from_multiples(m, t, q, tPs, p2, vp)
%FIT_CRUST_FROM_MULTIPLES Crustal thickness and Vp/Vs from one sparse Radon model.
%
%   For each trial Vp/Vs the thickness is tied to the observed Moho Ps time.
%   The best Vp/Vs puts the most positive energy at the predicted PpPs and the
%   most negative energy at the predicted PpSs.
%
%   Used for the crusts in Supplementary Figure 14 of the Mosaic study.
%   Python: fit_crust_from_multiples in notebook 03.
%
%   m, t, q  Radon model (time x curvature) and its axes
%   tPs      observed Moho Ps time (s)
%   p2       mean of the squared ray parameters
%   vp       crustal P velocity (km/s)
%
%   Copyright (c) 2024-2026 Olugboji Lab, University of Rochester
%   SPDX-License-Identifier: GPL-3.0-or-later

kappas = 1.60:0.002:2.00;
score = zeros(size(kappas)); Hs = score;
[T, Q] = ndgrid(t, q);
positive = max(m, 0); negative = max(-m, 0);
for j = 1:numel(kappas)
    vs = vp / kappas(j);
    Hs(j) = tPs / (sqrt(1/vs^2 - p2) - sqrt(1/vp^2 - p2));
    [qq, tau] = get_q_t([Hs(j) 0], [vp 8.1], [vs 4.5]);
    near = @(c) exp(-((T - tau(1, c)) / 0.25).^2 - ((Q - qq(1, c)) / 60).^2);
    score(j) = sum(positive .* near(2), 'all') + sum(negative .* near(3), 'all');
end
[~, j] = max(score);
H = Hs(j); kappa = kappas(j);
end
