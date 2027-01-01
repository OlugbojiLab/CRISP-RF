%EXAMPLE_03_SHALLOW_REAL_KOM_PSA00_SRDT A negative arrival near 70 km at three stations.
%
%   Reproduces Supplementary Figure 14 of the Mosaic study: MY.KOM, AU.PSA00 and
%   TM.SRDT at their own penalty and at all 20 penalties, with the crust under
%   each station fitted from the same Radon model.
%   Python twin: python/examples/03_shallow_real_KOM_PSA00_SRDT.ipynb
%
%   Run it from any folder. It calls only functions of this matlab/ tree. Each
%   solver run needs 1 to 5 GB; set the number of parallel runs below.
%
%   Copyright (c) 2026 Olugboji Lab, University of Rochester
%   SPDX-License-Identifier: GPL-3.0-or-later

clear;
workers = 4;            % solver runs at the same time; 0 runs them one by one
here = fileparts(mfilename('fullpath')); root = fileparts(here);
addpath(fullfile(root, 'functions'), fullfile(root, 'third_party', 'sacchi'));
data = fullfile(root, '..', 'python', 'examples', 'data');
out = fullfile(here, 'out'); if ~exist(out, 'dir'), mkdir(out); end

reference = struct('H', [2.8 14.83 13.18 120 0], 'Vp', [5 6.10 6.50 6.90 8.15], ...
                   'Vs', [2.85 3.53 3.71 3.93 4.52], 'target', 4);
q = linspace(-800, 800, 600);
lambdas = round(linspace(0.8, 2.7, 20), 1);
pick = 7.33;                                     % s, the published pick

% station, file, penalty, crustal Vp, mantle Vp and Vs, and the study's values:
% crust H, Vp/Vs, depth, time, time at 1.4, nonzero (%), outputs, arrival found
stations = {
    'MY.KOM',   'kom_mosaic_gather.mat',   0.9, 6.316005, 7.77, 4.33, [34.8 1.682 65.5 7.35 7.35 3.6 20 20]
    'AU.PSA00', 'psa00_mosaic_gather.mat', 0.9, 6.470079, 8.24, 4.57, [30.1 1.674 68.1 7.28 7.20 4.5 18 18]
    'TM.SRDT',  'srdt_mosaic_gather.mat',  1.0, 6.362,    7.99, 4.44, [24.2 1.756 64.1 7.31 7.29 3.2 20 20]};
label = {'crustal thickness (km)', 'Vp/Vs', 'depth at the pick (km)', 'arrival (s)', ...
         'arrival at lambda 1.4 (s)', 'nonzero cells (%)', 'penalties with an output', ...
         'penalties that show the arrival'};
tol = [0.1 0.005 0.1 0.0055 0.0055 0.055 0 0];

checks = cell(0, 4);
f = figure('Position', [50 50 1200 900], 'Color', 'w');
for s = 1:3
    [name, file, lambda, vp, vpMantle, vsMantle, expected] = stations{s, :};

    % 1. The gather. The Moho Ps is read before 6 s; only 6 to 35 s is inverted.
    G = load(fullfile(data, file));
    tAll = double(G.time(:)'); dAll = double(G.radRF); rayP = double(G.bin(:, 2))';
    dt = tAll(2) - tAll(1); p2 = mean(rayP.^2);
    stack = mean(dAll, 2)'; early = find(tAll > 2 & tAll < 6.5);
    [~, i] = max(stack(early)); tMoho = tAll(early(i));
    t = tAll(tAll > 6); d = dAll(tAll > 6, :);

    % 2. The Radon model at each penalty, then mask, rebuild, stack and pick.
    models = cell(1, 20);
    parfor (k = 1:20, workers)
        rng(1, 'twister');
        models{k} = sparse_inverse_radon_fista(d, dt, rayP, q, 0, 10, lambdas(k), 50, 30);
    end
    scan = pick_trough_by_penalty(models, lambdas, t, dt, rayP, q, reference, pick, 1.0);
    j = find(abs(lambdas - lambda) < 1e-6);
    kept = ~isnan(scan.tk);

    % 3. The crust, from the Moho multiples in the model at the station's penalty.
    [H, kappa] = fit_crust_from_multiples(models{j}, t, q, tMoho, p2, vp);

    % 4. Depth of the pick, with the delay rate of the mantle below the Moho.
    eta = @(v) sqrt(1/v^2 - p2);
    depth = H + (pick - H*(eta(vp/kappa) - eta(vp))) / (eta(vsMantle) - eta(vpMantle));

    got = [H kappa depth scan.tk(j) scan.tk(lambdas == 1.4) 100*scan.nonzero(j) ...
           nnz(kept) nnz(kept & scan.a <= -0.5)];
    fprintf('%-9s H %.2f km, Vp/Vs %.3f, depth %.1f km; arrival %.3f s; nonzero %.2f %%\n', ...
            name, got([1 2 3 4 6]));
    for k = 1:8
        checks(end+1, :) = {[name ': ' label{k}], expected(k)-tol(k), expected(k)+tol(k), got(k)}; %#ok<SAGROW>
    end

    [~, qRef] = KdiagMask2(zeros(numel(q), numel(t)), t, q, reference.H, reference.Vp, ...
                           reference.Vs, reference.target, [6 35], 'negative');
    plot_radon_model(subplot(3,3,3*s-2), t, q, models{j}, [6 20], [-400 800], ...
                     struct('lo', qRef - 10, 'hi', qRef + 300), [], sprintf('%s, \\lambda = %.1f', name, lambda));
    subplot(3,3,3*s-1); hold on; box on; cut = mean(d, 2)';
    plot(t, cut / max(abs(cut)) - 1.5, 'Color', [0.5 0.5 0.5]);
    plot(t, scan.stack(j, :), 'b', 'LineWidth', 1.2); xline(pick, 'k--');
    xlim([6 12]); xlabel('time after P (s)'); title('Stack before (grey) and after (blue)');
    subplot(3,3,3*s); hold on; box on;
    plot(lambdas(kept), scan.tk(kept), 'bo-'); yline(pick, 'k--'); ylim([6.3 7.6]);
    xlabel('\lambda'); ylabel('trough time (s)'); title('The arrival at every penalty');
end
exportgraphics(f, fullfile(out, 'shallow_real_KOM_PSA00_SRDT.png'), 'Resolution', 150);
print_checks(checks);
