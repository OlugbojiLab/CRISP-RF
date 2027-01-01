%EXAMPLE_02_SRTIS_STEP_BY_STEP_KMBL One station with both sparse solvers.
%
%   Reproduces Supplementary Figure 13 of the Mosaic study: AU.KMBL, the gather
%   of Fig. 7 of GJI 2023, inverted with SRTIS and with SRTFISTA.
%   Python twin: python/examples/02_srtis_step_by_step_KMBL.ipynb
%
%   Run it from any folder. It calls only functions of this matlab/ tree.
%
%   Copyright (c) 2026 Olugboji Lab, University of Rochester
%   SPDX-License-Identifier: GPL-3.0-or-later

clear;
here = fileparts(mfilename('fullpath')); root = fileparts(here);
addpath(fullfile(root, 'functions'), fullfile(root, 'third_party', 'sacchi'));
data = fullfile(root, '..', 'python', 'examples', 'data');
out = fullfile(here, 'out'); if ~exist(out, 'dir'), mkdir(out); end

% ------------------------------------------------------------------ 1. the data
G = load(fullfile(data, 'kmbl_gji_fig7_gather.mat'));
t = double(G.time(:)'); d = detrend(double(G.radRF));          % time x trace
d = d - mean(d, 1);
rayP = double(G.bin(:, 2))'; dt = t(2) - t(1); p2 = mean(rayP.^2);
H = [31 34 0]; Vp = [6.4 8.1 8.0]; Vs = [3.85 4.5 4.3];        % GJI 2023 model
qWide = linspace(-3000, 3000, 400); qFine = linspace(-800, 800, 600);
arrivals = [4.166 50.31; 12.35 158; 15.556 -187.72; 19.722 -137.41];

% --------------------------------------------------- 2. SRTIS and its GJI mask
[Kwide, qRef] = KdiagMask(zeros(numel(qWide), numel(t)), t, qWide, H, Vp, Vs, 2);
P = struct('qs', qWide, 'fmin', 0, 'fmax', 10, 'mu', 50, 'alpha', 0.01, 'tstep', 0.5, 'maxiter', 30);
[R, traceS] = srtisTrace(d, dt, rayP, P, Kwide', [15 29]);
zeroIterations = nnz(traceS.nnz(1:29) == 0);
fprintf('SRTIS: first %d iterations are zero; misfit %.3f at 25 and %.3f at 29\n', ...
        zeroIterations, traceS.res(25), traceS.res(29));

% ------------------------------------------------------------------ 3. SRTFISTA
[F08, traceF] = fistaTrace(d, dt, rayP, qFine, 0, 10, 0.8, 50, 30, 30, 1);
F14 = fistaTrace(d, dt, rayP, qFine, 0, 10, 1.4, 50, 30, 30, 1);
fprintf('SRTFISTA: nonzero %.1f, %.1f and %.1f %% after 1, 10 and 30 iterations\n', ...
        100 * traceF.nnz([1 10 30]));

% ----------------------------------------------- 4. how compact is each arrival
models = {traceF.m0, F08, F14, R.mk1}; grids = {qFine, qFine, qFine, qWide};
names = {'least squares', 'SRTFISTA 0.8', 'SRTFISTA 1.4', 'SRTIS'};
width = zeros(2, 4); offset = width; profile = cell(2, 4);
for a = 1:2
    for k = 1:4
        [width(a,k), offset(a,k), dq, y] = width_along_streak(models{k}, t, grids{k}, arrivals(a,:), p2);
        profile{a,k} = [dq; y / max(abs(y))];
    end
end
fprintf('width, Moho Ps: %s\nwidth, MLD:     %s\n', sprintf('%5.0f', width(1,:)), sprintf('%5.0f', width(2,:)));

% ------------------------------------ 5. mask, rebuild, migrate, stack by phase
Kfine = KdiagMask(zeros(numel(qFine), numel(t)), t, qFine, H, Vp, Vs, 2);
rebuild = @(m) forward_radon_freq(m .* Kfine', dt, rayP, qFine, 2, 0, 10, 'as_run')';
stacks = [migPWS(d', d', t, rayP); migPWS(d', rebuild(F08), t, rayP); ...
          migPWS(d', rebuild(F14), t, rayP); migPWS(d', R.dfilt', t, rayP)];
early = t > 7 & t < 9; late = t > 11 & t < 14; tE = t(early); tL = t(late);
[aEarly, i] = min(stacks(:, early), [], 2); tEarly = tE(i);
[aLate, i]  = min(stacks(:, late), [], 2);  tLate = tL(i);
ratio = aEarly ./ aLate;                     % the 7.9-s trough over the MLD trough
masked = nnz(F08 .* Kfine') / numel(F08);

% ------------------------------------------------------------------- 6. figures
f = figure('Position', [50 50 1300 800], 'Color', 'w');
band = struct('lo', max(qRef - 50, 0), 'hi', qRef + 50);
titles = {'least squares', 'SRTFISTA, \lambda = 0.8', 'SRTFISTA, \lambda = 1.4', 'SRTIS'};
for k = 1:4
    plot_radon_model(subplot(2,4,k), t, grids{k}, models{k}, [2 20], [-600 800], band, arrivals, titles{k});
end
for a = 1:2
    subplot(2,4,4+a); hold on; box on;
    for k = 1:4, plot(profile{a,k}(1,:), profile{a,k}(2,:)); end
    xlabel('distance in q from the arrival');
    if a == 1, title('Along the Moho Ps streak'); else, title('Along the MLD streak'); end
end
legend(names, 'Location', 'southoutside');
subplot(2,4,7:8); hold on; box on;
for k = 2:4, plot(t, stacks(k,:) / max(abs(stacks(k, t >= 6))) - 2.2*(k-2)); end
xline(arrivals(2,1), 'k--'); xlim([6 20]); ylim([-6 1.3]); xlabel('\tau (s)');
legend(names(2:4), 'Location', 'southeast'); title('Migrated phase-weighted stacks');
exportgraphics(f, fullfile(out, 'srtis_step_by_step_KMBL.png'), 'Resolution', 150);

% -------------------------------------------------- 7. check against the study
at = interp1(t, qRef, 12.35);
checks = {                                       % quantity, lowest, highest, obtained
    'SRTIS: iterations that are zero',       14,     14,     zeroIterations
    'SRTIS: misfit at iteration 25',         0.985,  1.005,  traceS.res(25)
    'SRTIS: misfit at iteration 29',         0.703,  0.723,  traceS.res(29)
    'SRTIS: nonzero at iteration 29',        0.3084, 0.3184, traceS.nnz(29)
    'mask at 12.35 s: lower edge',           155,    157,    at - 50
    'mask at 12.35 s: upper edge',           255,    257,    at + 50
    'SRTFISTA: nonzero after 1 iteration',   0.8049, 0.8149, traceF.nnz(1)
    'SRTFISTA: nonzero after 10 iterations', 0.174,  0.184,  traceF.nnz(10)
    'SRTFISTA: nonzero after 30 iterations', 0.1055, 0.1155, traceF.nnz(30)
    'masked model: nonzero',                 0.0092, 0.0112, masked
    'MLD trough, SRTFISTA 0.8 (s)',          12.425, 12.475, tLate(2)
    'MLD trough, SRTFISTA 1.4 (s)',          12.45,  12.505, tLate(3)
    'MLD trough, SRTIS (s)',                 12.525, 12.575, tLate(4)
    '7.9-s trough, SRTFISTA 0.8 (s)',        7.875,  7.925,  tEarly(2)
    '7.9-s trough, SRTFISTA 1.4 (s)',        7.9,    7.955,  tEarly(3)
    '7.9-s trough, SRTIS (s)',               7.95,   8.005,  tEarly(4)
    '7.9-s trough / MLD, input',             0.664,  0.676,  ratio(1)
    '7.9-s trough / MLD, SRTIS',             0.424,  0.436,  ratio(4)
    'MLD / 7.9-s trough, SRTFISTA 0.8',      0.804,  0.816,  1/ratio(2)
    'MLD / 7.9-s trough, SRTFISTA 1.4',      0.824,  0.836,  1/ratio(3)
    'largest peak offset in q',              65,     75,     max(abs(offset(:, 2:4)), [], 'all')};
expected = [527 211 188 225; 338 275 225 371]; streak = {'Moho Ps', 'MLD'};
for a = 1:2
    for k = 1:4
        checks(end+1, :) = {['width, ' streak{a} ', ' names{k}], expected(a,k)-4, expected(a,k)+4, width(a,k)}; %#ok<SAGROW>
    end
end
print_checks(checks);
