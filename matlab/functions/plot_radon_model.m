function plot_radon_model(ax, t, q, m, tWin, qWin, band, arrivals, ttl)
%PLOT_RADON_MODEL Radon model with the edges of the mask and the true arrivals.
%
%   Used by the scripts in matlab/examples. Python: crisprf.radon_image.
%
%   band      struct with lo and hi, the mask edges at each time, or []
%   arrivals  rows of [tau q] to mark, or []
%
%   Copyright (c) 2024-2026 Olugboji Lab, University of Rochester
%   SPDX-License-Identifier: GPL-3.0-or-later

axes(ax); view_ = t >= tWin(1) & t <= tWin(2);
peak = max(abs(m(view_, :)), [], 'all'); if peak == 0, peak = 1; end
imagesc(t, q, (m / peak)'); set(ax, 'YDir', 'normal'); hold on;
caxis([-0.3 0.3]); colormap(ax, seismic(3));
if ~isempty(band)
    plot(t, band.lo, '-', t, band.hi, '-', 'Color', [0 0.6 0], 'LineWidth', 1);
end
if ~isempty(arrivals)
    plot(arrivals(:, 1), arrivals(:, 2), 'ko', 'MarkerSize', 6, 'LineWidth', 1.1);
end
xlim(tWin); ylim(qWin); box on;
xlabel('\tau (s)'); ylabel('q (s/(s/km)^2)'); title(ttl);
end
