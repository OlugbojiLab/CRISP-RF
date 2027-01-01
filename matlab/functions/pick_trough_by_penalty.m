function S = pick_trough_by_penalty(models, lambdas, t, dt, rayP, qs, model, tPick, win)
%PICK_TROUGH_BY_PENALTY Follow one arrival over a list of SRTFISTA penalties.
%
%   For each Radon model: apply the Mosaic study's mask (KdiagMask2, negative
%   amplitudes, 6 to 35 s), rebuild the receiver functions, stack them, and read
%   the trough nearest to tPick. An output that is empty gives NaN.
%
%   Used for Supplementary Figures 12, 14 and 15 of the Mosaic study.
%   Python: crisprf.pick_trough_by_penalty.
%   Provenance: lambdaScan.m of the lab, sha256 ca0307ef...; the time axis,
%   the curvature grid and the reference model are now arguments.
%
%   models   cell array of Radon models, each time x curvature
%   lambdas  the penalty of each model
%   t, dt    time axis of the models and its step (s)
%   rayP     ray parameters (s/km)
%   qs       curvature axis
%   model    struct with H, Vp, Vs and target, the reference model of the mask
%   tPick    time to look near (s)
%   win      look within +- win of it (s)
%
%   S.t, S.lambda  time axis and penalties
%   S.stack        output stacks divided by their peak, one row per penalty
%   S.tk, S.a      time and size of the trough near tPick
%   S.dominant     true if it is the largest trough of the stack
%   S.nonzero      fraction of nonzero cells in the model before the mask
%
%   Copyright (c) 2024-2026 Olugboji Lab, University of Rochester
%   SPDX-License-Identifier: GPL-3.0-or-later

n = numel(models); nt = numel(t); t = t(:)';
S.t = t; S.lambda = lambdas(:);
S.stack = nan(n, nt); S.tk = nan(n, 1); S.a = nan(n, 1);
S.dominant = false(n, 1); S.nonzero = nan(n, 1);
for k = 1:n
    m = models{k};
    S.nonzero(k) = nnz(m) / numel(m);
    K = KdiagMask2(m', t, qs, model.H, model.Vp, model.Vs, model.target, [6 35], 'negative');
    d = forward_radon_freq(m .* K', dt, rayP, qs, 2, 0, 10, 'as_run');
    s = mean(d, 2)';
    if ~any(s), continue; end
    s = s / max(abs(s));
    S.stack(k, :) = s;
    near = find(abs(t - tPick) <= win);
    [S.a(k), j] = min(s(near));
    S.tk(k) = t(near(j));
    [~, jg] = min(s);
    S.dominant(k) = abs(t(jg) - tPick) <= win;
end
S.a(S.a > 0) = 0;
end
