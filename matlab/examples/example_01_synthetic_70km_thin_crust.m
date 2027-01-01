%EXAMPLE_01_SYNTHETIC_70KM_THIN_CRUST A 70-km discontinuity under a thin crust.
%
%   Reproduces Supplementary Figures 12 and 15 of the Mosaic study: one synthetic
%   with a 20-km crust and a 5 % S-wave drop at 70 km, and a null model without
%   the drop, at 20 penalties and in ten noise draws.
%   Python twin: python/examples/01_synthetic_70km_thin_crust.ipynb
%
%   Run it from any folder. It calls only functions of this matlab/ tree. Each
%   solver run needs about 2.5 GB; set the number of parallel runs below.
%
%   Copyright (c) 2026 Olugboji Lab, University of Rochester
%   SPDX-License-Identifier: GPL-3.0-or-later

clear;
workers = 4;            % solver runs at the same time; 0 runs them one by one
here = fileparts(mfilename('fullpath')); root = fileparts(here);
addpath(fullfile(root, 'functions'), fullfile(root, 'third_party', 'sacchi'));
data = fullfile(root, '..', 'python', 'examples', 'data');
out = fullfile(here, 'out'); if ~exist(out, 'dir'), mkdir(out); end

% ---------------------------------------------------- 1. the model and the data
H = [20 50 0]; Vp = [6.3 8.1 7.9]; Vs = [3.6 4.5 4.275];
amp = [1 0.5 -0.35; -0.5 -0.125 0.083];
reference = struct('H', [2.8 14.83 13.18 120 0], 'Vp', [5 6.10 6.50 6.90 8.15], ...
                   'Vs', [2.85 3.53 3.71 3.93 4.52], 'target', 4);
q = linspace(-800, 800, 600);

S = load(fullfile(data, 'synthetic_70km_signal.mat'));
N = load(fullfile(data, 'synthetic_70km_null.mat'));
D = load(fullfile(data, 'noise_draws_10.mat'));
t = S.tC(:)'; rayP = S.rayP(:)'; dt = 0.025; p2 = mean(rayP.^2);

% the stored gather, made again from the model and the first random stream
tAll = 0:dt:40;
clean = 0.1 * synthRF(H, Vp, Vs, amp, rayP, tAll, 0.25);
rng(1, 'twister');
again = gjiNoise(clean, dt, 6, 0.5, 1);
[~, i0] = min(abs(tAll - t(1)));
remake = max(abs(again(:, i0 + (0:numel(t)-1)) - double(S.d)), [], 'all');
fprintf('gather made again from the model: largest difference %.1e\n', remake);

[qTrue, tauTrue] = get_q_t(H, Vp, Vs);
[~, T] = synthRF(H, Vp, Vs, amp, sqrt(p2), tAll, 0.25);
tPs = T(1, 1, 2);
rate = sqrt(1/4.5^2 - p2) - sqrt(1/8.1^2 - p2);      % below 70 km, in s/km
depthOf = @(time) 70 + (time - tPs) / rate;
fprintf('truth: tau %.2f s, q %.0f, exact Ps time %.2f s\n', tauTrue(2,1), qTrue(2,1), tPs);

% ------------------------------------- 2. the Radon model, iteration by iteration
[m, trace] = fistaTrace(double(S.d)', dt, rayP, q, 0, 10, 0.8, 50, 30, 30, 101);
fprintf('nonzero cells: %.1f %% after 1 iteration, %.2f %% after 30\n', ...
        100 * trace.nnz(1), 100 * trace.nnz(30));

% ------------------------------------------- 3. mask, rebuild, stack: 20 penalties
lambdas = round(linspace(0.8, 2.7, 20), 1);
dS = double(S.d)'; dN = double(N.d)';
signalModels = cell(1, 20); nullModels = cell(1, 20);
parfor (k = 1:20, workers)
    rng(100 + k, 'twister');
    signalModels{k} = sparse_inverse_radon_fista(dS, dt, rayP, q, 0, 10, lambdas(k), 50, 30);
    rng(100 + k, 'twister');
    nullModels{k} = sparse_inverse_radon_fista(dN, dt, rayP, q, 0, 10, lambdas(k), 50, 30);
end
scan = pick_trough_by_penalty(signalModels, lambdas, t, dt, rayP, q, reference, tPs, 0.5);
scanNull = pick_trough_by_penalty(nullModels, lambdas, t, dt, rayP, q, reference, tPs, 0.5);
kept = ~isnan(scan.tk);
fprintf('70-km model: output at %d of 20 penalties; depth %.1f to %.1f km\n', ...
        nnz(kept), min(depthOf(scan.tk(kept))), max(depthOf(scan.tk(kept))));
fprintf('null model: output at %d of 20 penalties\n', nnz(~isnan(scanNull.tk)));

% ------------------------------------------------------------ 4. ten noise draws
two = [0.8 1.4];
drawn = cell(1, 20); drawnNull = cell(1, 20);
signal = D.signal; nothing = D.null;
parfor (k = 1:20, workers)
    s = ceil(k / 2); j = k - 2*(s - 1);
    rng(1000*s + j, 'twister');
    drawn{k} = sparse_inverse_radon_fista(double(squeeze(signal(s,:,:)))', dt, rayP, q, 0, 10, two(j), 50, 30);
    rng(1000*s + j, 'twister');
    drawnNull{k} = sparse_inverse_radon_fista(double(squeeze(nothing(s,:,:)))', dt, rayP, q, 0, 10, two(j), 50, 30);
end
view_ = t >= 6 & t <= 15;
drawTime = zeros(10, 2); spread = zeros(1, 2); nullOutputs = 0; drawStack = cell(1, 2);
for j = 1:2
    a = pick_trough_by_penalty(drawn(j:2:20), repmat(two(j), 1, 10), t, dt, rayP, q, reference, tPs, 0.5);
    b = pick_trough_by_penalty(drawnNull(j:2:20), repmat(two(j), 1, 10), t, dt, rayP, q, reference, tPs, 0.5);
    u = a.stack(:, view_); u = u ./ max(abs(u), [], 2);
    drawStack{j} = u; drawTime(:, j) = a.tk;
    spread(j) = 100 * max(abs(u - u(1, :)), [], 'all');
    nullOutputs = nullOutputs + nnz(~isnan(b.tk));
    fprintf('lambda %.1f: trough %.3f to %.3f s in ten draws; stacks differ by at most %.1f %%\n', ...
            two(j), min(a.tk), max(a.tk), spread(j));
end

% ---------------------------------------------------- 5. the second solver, SRTIS
K = KdiagMask2(zeros(numel(q), numel(t)), t, q, reference.H, reference.Vp, reference.Vs, ...
               reference.target, [6 35], 'both');
P = struct('qs', q, 'fmin', 0, 'fmax', 10, 'mu', 50, 'alpha', 0.01, 'tstep', 0.5, 'maxiter', 30);
R = srtis(dS, dt, rayP, P, K');
second = pick_trough_by_penalty({R.mk1}, 0.01, t, dt, rayP, q, reference, tPs, 0.5);
fprintf('SRTIS: trough %.3f s\n', second.tk);

% ------------------------------------------------------------------- 6. figures
f = figure('Position', [50 50 1100 750], 'Color', 'w');
plot_radon_model(subplot(2,2,1), t, q, m, [5 12], [-400 400], [], [tauTrue(2,1) qTrue(2,1)], ...
                 'Radon model, \lambda = 0.8');
subplot(2,2,2); hold on; box on;
plot(t, mean(dS, 2)' / max(abs(mean(dS, 2))) - 1.5, 'Color', [0.5 0.5 0.5]);
plot(t, scan.stack(1, :), 'b', 'LineWidth', 1.2); xline(tPs, 'k--');
xlim([5 12]); xlabel('time after P (s)'); title('Stack before (grey) and after (blue)');
subplot(2,2,3); hold on; box on;
plot(lambdas(kept), depthOf(scan.tk(kept)), 'bo-'); plot(lambdas(~kept), 70*ones(1, nnz(~kept)), 'kx');
yline(70, 'k--'); set(gca, 'YDir', 'reverse'); ylim([66 72.5]);
xlabel('\lambda'); ylabel('depth of the trough (km)'); title('Depth against penalty (x: empty output)');
subplot(2,2,4); hold on; box on;
for j = 1:2
    plot(t(view_), drawStack{j}' - 2.2*(j-1), 'Color', [0.6 0.6 0.6]);
    plot(t(view_), drawStack{j}(1,:) - 2.2*(j-1), 'b', 'LineWidth', 1.2);
end
xline(tPs, 'k--'); xlabel('time after P (s)'); title('Ten noise draws, \lambda = 0.8 and 1.4');
exportgraphics(f, fullfile(out, 'synthetic_70km_thin_crust.png'), 'Resolution', 150);

% -------------------------------------------------- 7. check against the study
allDepths = depthOf(drawTime(:));
checks = {                                       % quantity, lowest, highest, obtained
    'gather made again: difference',            0,     1e-7,  remake
    '70-km Ps intercept time (s)',              7.31,  7.33,  tauTrue(2,1)
    '70-km Ps curvature',                       116.5, 117.5, qTrue(2,1)
    'nonzero after 1 iteration (%)',            28.5,  29.5,  100*trace.nnz(1)
    'nonzero after 30 iterations (%)',          0.45,  0.55,  100*trace.nnz(30)
    'trough, lambda 0.8 (s)',                   7.675, 7.725, scan.tk(1)
    'depth, lambda 0.8 (km)',                   68.75, 68.85, depthOf(scan.tk(1))
    'penalties with an output, of 20',          14,    14,    nnz(kept)
    'largest penalty with an output',           2.1,   2.1,   max(lambdas(kept))
    'shallowest depth over those (km)',         67.65, 67.75, min(depthOf(scan.tk(kept)))
    'deepest depth over those (km)',            68.75, 68.85, max(depthOf(scan.tk(kept)))
    'null model: penalties with an output',     0,     0,     nnz(~isnan(scanNull.tk))
    'ten draws: largest time error (s)',        0,     0.18,  max(abs(drawTime(:) - tPs))
    'ten draws: shallowest depth (km)',         68.35, 68.45, min(allDepths)
    'ten draws: deepest depth (km)',            69.05, 69.15, max(allDepths)
    'ten draws: stacks differ by (%)',          0,     6,     max(spread)
    'ten draws: null model outputs',            0,     0,     nullOutputs
    'SRTIS: trough minus true time (s)',       -0.5,   0.5,   second.tk - tPs};
print_checks(checks);
