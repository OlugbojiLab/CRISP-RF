%RUN_TESTS Golden tests for the CRISP-RF MATLAB tree.
%
%   run_tests
%
% Runs every solver, both forward-Radon modes, migration, the phase-weighted
% stack and every deconvolution variant against the stored goldens in
% tests/data, and reports the maximum relative error for each case. Every
% golden was made by the reference MATLAB on the same input (see
% tests/data/../README.md and golden_manifest.csv). The tree is self-contained:
% no path outside matlab/ is added.
%
% Tolerances: 1e-10 for exact linear operators, 1e-6 for FFT-based and
% iterative steps, 1e-12 for elementwise arithmetic, and 0.3 % (3e-3) for the
% resampler, which is a general interpolator and not a copy of the reference
% band-limited one.
%
% Copyright (c) 2026 Olugboji Lab, University of Rochester
% SPDX-License-Identifier: GPL-3.0-or-later

clear; clc;
maxNumCompThreads(4);

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(root, 'functions'));
addpath(fullfile(root, 'third_party', 'jlab'));
addpath(fullfile(root, 'third_party', 'sacchi'));
addpath(fullfile(root, 'third_party', 'other'));
data = fullfile(here, 'data');

global TESTFAILS
TESTFAILS = 0;

fprintf('=== CRISP-RF MATLAB tree tests ===\n');
fprintf('MATLAB %s\n\n', version);

% ---------------------------------------------------------------- 1. SRTIS
g = load(fullfile(data, 'kmbl_srtis.mat'));
R = srtis(g.d, g.dt, g.rayP, g.P, g.Kmask);
check('srtis m0', relmax(R.m0, g.m0), 1e-10);
check('srtis mk1 (relative L2)', norm(R.mk1(:) - g.mk1(:)) / norm(g.mk1(:)), 1e-6);
check('srtis dfilt', relmax(R.dfilt, g.dfilt), 1e-6);

g = load(fullfile(data, 'synth70_srtisTrace.mat'));
[Rt, Tt] = srtisTrace(g.d, g.dt, g.rayP, g.P, g.Kmask, g.keep);
check('srtisTrace m0', relmax(Rt.m0, g.m0), 1e-10);
check('srtisTrace mk1 (relative L2)', norm(Rt.mk1(:) - g.mk1(:)) / norm(g.mk1(:)), 1e-6);
n = numel(g.T.res) - 1;    % T.res(end) is NaN by construction
check('srtisTrace T.res(1:end-1)', relmax(Tt.res(1:n), g.T.res(1:n)), 1e-6);
check('srtisTrace T.l1', relmax(Tt.l1(1:n), g.T.l1(1:n)), 1e-6);

% ------------------------------------------------------------- 2. SRTFISTA
g = load(fullfile(data, 'synth70_sparse_inverse_radon_fista_lam08.mat'));
rng(g.seed, 'twister');
m = sparse_inverse_radon_fista(g.d, g.dt, g.rayP, g.q, g.flow, g.fhigh, g.lam, g.mu, g.maxiter);
check('srtfista lam 0.8 (relative L2)', norm(m(:) - g.m(:)) / norm(g.m(:)), 1e-6);

g = load(fullfile(data, 'synth70_sparse_inverse_radon_fista_lam14.mat'));
rng(g.seed, 'twister');
m = sparse_inverse_radon_fista(g.d, g.dt, g.rayP, g.q, g.flow, g.fhigh, g.lam, g.mu, g.maxiter);
check('srtfista lam 1.4 (relative L2)', norm(m(:) - g.m(:)) / norm(g.m(:)), 1e-6);

g = load(fullfile(data, 'synth70_fistaTrace_lam08.mat'));
[m, Tf] = fistaTrace(g.d, g.dt, g.rayP, g.q, g.flow, g.fhigh, g.lam, g.mu, g.maxiter, g.keep, g.seed);
check('fistaTrace m (relative L2)', norm(m(:) - g.m(:)) / norm(g.m(:)), 1e-6);
check('fistaTrace T.Lip', relmax(Tf.Lip, g.T.Lip), 1e-8);
check('fistaTrace T.res', relmax(Tf.res, g.T.res), 1e-6);

% -------------------------------------------- 3. forward Radon, both modes
g = load(fullfile(data, 'synth70_forward_radon_freq_umd.mat'));
args = {g.m, g.dt, g.p, g.q, g.N, g.flow, g.fhigh};
d_asrun = forward_radon_freq(args{:}, 'as_run');
d_corr  = forward_radon_freq(args{:}, 'corrected');
check('forward_radon_freq as_run vs golden', relmax(d_asrun, g.d), 1e-10);
check('forward_radon_freq_umd (third party) vs golden', relmax(forward_radon_freq_umd(args{:}), g.d), 1e-10);
rel = relmax(d_corr, g.d);
fprintf('  INFO corrected vs as_run golden: %.3e (the indexing slip; not a failure)\n', rel);
if rel < 1e-6
    fail('forward_radon_freq corrected is identical to as_run; the mode switch does nothing');
end
d_hi_asrun = forward_radon_freq(g.m, g.dt, g.p, g.q, g.N, 1.0, g.fhigh, 'as_run');
d_hi_corr  = forward_radon_freq(g.m, g.dt, g.p, g.q, g.N, 1.0, g.fhigh, 'corrected');
% Above 0 Hz the slip is absent, so as_run equals the third-party routine
% exactly. corrected still differs: the two paddings put the lower band edge
% on different frequencies (0.94 against 0.98 Hz at flow = 1).
check('as_run equals forward_radon_freq_umd for flow>0', ...
      relmax(d_hi_asrun, forward_radon_freq_umd(g.m, g.dt, g.p, g.q, g.N, 1.0, g.fhigh)), 1e-12);
fprintf('  INFO corrected vs as_run for flow>0: %.3e (padding, not the slip)\n', relmax(d_hi_corr, d_hi_asrun));

% corrected against the SeismicLab standard (goldens from its own run)
s = load(fullfile(data, 'seismiclab_forward_70km.mat'));
d_s = forward_radon_freq(s.m, s.dt, s.p, s.q, s.N, s.flow, s.fhigh, 'corrected');
check('corrected vs SeismicLab 70-km', relmax(d_s, s.d_std), 1e-12);
d_s1 = forward_radon_freq(s.m, s.dt, s.p, s.q, s.N_order1, s.flow_order1, s.fhigh, 'corrected');
check('corrected vs SeismicLab order 1', relmax(d_s1, s.d_std_order1), 1e-12);
d_s2 = forward_radon_freq(s.m, s.dt, s.p, s.q, s.N_flow1, s.flow_flow1, s.fhigh, 'corrected');
check('corrected vs SeismicLab flow>0', relmax(d_s2, s.d_std_flow1), 1e-12);
s = load(fullfile(data, 'seismiclab_forward_oddnt.mat'));
d_s3 = forward_radon_freq(s.m, s.dt, s.p, s.q, s.N, s.flow, s.fhigh, 'corrected');
check('corrected vs SeismicLab odd nt', relmax(d_s3, s.d_std), 1e-12);

% ------------------------------------------------ 4. Radon operator helpers
g = load(fullfile(data, 'radon3d_forward.mat'));
[Dout, dout] = radon3d_forward(g.LLL, g.M, g.nt, g.ilow, g.ihigh);
check('radon3d_forward D', relmax(Dout, g.Dout), 1e-10);
check('radon3d_forward d', relmax(dout, g.dout), 1e-10);
g = load(fullfile(data, 'radon3d_forward_adjoint.mat'));
[M, mm] = radon3d_forward_adjoint(g.LLL, g.DD, g.nt, g.ilow, g.ihigh);
check('radon3d_forward_adjoint M', relmax(M, g.M), 1e-10);
check('radon3d_forward_adjoint m', relmax(mm, g.m), 1e-10);
g = load(fullfile(data, 'radon3d_pinv.mat'));
[M, mm] = radon3d_pinv(g.LLL, g.LLLINV, g.DD, g.nt, g.ilow, g.ihigh);
check('radon3d_pinv M', relmax(M, g.M), 1e-8);
check('radon3d_pinv m', relmax(mm, g.m), 1e-8);

% ------------------------------------------------------ 5. shrink helpers
g = load(fullfile(data, 'shrink_tdsrt.mat'));
[Mk, mk] = shrink_tdsrt(g.mkm1, g.dmkm1, g.kstep, g.Ktot, g.alpha, g.stepsz, g.nfft);
check('shrink_tdsrt Mk', relmax(Mk, g.Mk), 1e-12);
check('shrink_tdsrt mk', relmax(mk, g.mk), 1e-12);
g = load(fullfile(data, 'shrink_tdsrt_mask.mat'));
[Mk, mk] = shrink_tdsrt_mask(g.mkm1, g.dmkm1, g.kstep, g.Ktot, g.alpha, g.stepsz, g.nfft, g.mask);
check('shrink_tdsrt_mask Mk', relmax(Mk, g.Mk), 1e-12);
check('shrink_tdsrt_mask mk', relmax(mk, g.mk), 1e-12);

% ------------------------------------------------------------- 6. gauss
g = load(fullfile(data, 'gauss.mat'));
e = 0;
for k = 1:numel(g.g)
    e = max(e, max(abs(crisprf_gauss(g.f(:), g.fnot(k), g.fwidth(k)) - g.g{k}(:))));
end
check('crisprf_gauss', e, 1e-14);

% --------------------------------------------------- 7. migration and PWS
g = load(fullfile(data, 'kmbl_migrateAndStackRF.mat'));
[stackRF, RFout] = migrateAndStackRF(g.RF, g.tt, g.p, g.H, g.Vp, g.Vs, g.target);
check('migrateAndStackRF RF', relmax(RFout, g.RFout), 1e-6);
check('migrateAndStackRF stack', relmax(stackRF, g.stackRF), 1e-6);

g = load(fullfile(data, 'kmbl_migPWS.mat'));
[pws, dm, fm] = migPWS(g.d, g.df, g.t, g.rayP);
check('migPWS pws', relmax(pws, g.pws), 1e-6);
check('migPWS dm', relmax(dm, g.dm), 1e-6);
check('migPWS fm', relmax(fm, g.fm), 1e-6);

% --------------------------------------------------------- 8. deconvolution
% 8a. standard MTCRF (P 2.5, K 2)
g = load(fullfile(data, 'decon_mtc_real.mat'));
I = g.inputs;
[time, bin, radRF, transRF, varR, varT] = MTCRF(I.R, I.T, I.Z, I.N, I.Dt, I.Fcut, I.binparams, I.dist, I.rayp, 0);
check('mtc time', relmax(time, g.outputs.time), 1e-12);
check('mtc bin', relmax(bin, g.outputs.bin), 1e-12);
check('mtc radRF', relmax(radRF, g.outputs.radRF), 1e-6);
check('mtc transRF', relmax(transRF, g.outputs.transRF), 1e-6);
check('mtc varR', relmax(varR, g.outputs.varR), 1e-6);

% 8b. MTCRF_se (single trace, frequency domain)
g = load(fullfile(data, 'decon_mtc_se_real.mat'));
I = g.inputs;
[time, HR, HT, varR, varT] = MTCRF_se(I.R, I.T, I.Z, I.N, I.PSI, I.K, I.Dt, I.Fcut);
check('mtc_se time', relmax(time, g.outputs.time), 1e-12);
check('mtc_se radRF', relmax(HR, g.outputs.radRF), 1e-6);
check('mtc_se transRF', relmax(HT, g.outputs.transRF), 1e-6);

% 8c. extended-time, three presets
for kase = {'decon_etmt10_real.mat', 'decon_etmt20_real.mat', 'decon_etmt20_fc15_real.mat'}
    g = load(fullfile(data, kase{1}));
    I = g.inputs;
    [time, bin, radRF, transRF, varR, varT] = MTCRF_ET(I.R, I.T, I.Z, I.N, I.Dt, I.Fcut, ...
        I.binparams, I.dist, I.rayp, I.taperWin, I.olap);
    tag = strrep(kase{1}, 'decon_', '');
    check([tag ' time'], relmax(time, g.outputs.time), 1e-12);
    check([tag ' radRF'], relmax(radRF, g.outputs.radRF), 1e-6);
    check([tag ' transRF'], relmax(transRF, g.outputs.transRF), 1e-6);
end

% 8d. extended-time single trace (frequency domain)
g = load(fullfile(data, 'decon_etmt_se_real.mat'));
I = g.inputs;
[time, HR, HT, varR, varT] = MTCRF_ET_se(I.R, I.T, I.Z, I.N, I.PSI, I.K, I.Dt, I.taperWin, I.olap);
check('etmt_se radRF', relmax(HR, g.outputs.radRF), 1e-6);
check('etmt_se transRF', relmax(HT, g.outputs.transRF), 1e-6);

% 8e. damped extended-time variants
g = load(fullfile(data, 'decon_etmt_damped_real.mat'));
I = g.inputs;
[time, bin, radRF, transRF, varR, varT, nratio] = MTCRF_ET_damped(I.R, I.T, I.Z, I.N, I.Dt, ...
    I.Fcut, I.binparams, I.dist, I.rayp, I.taperWin, I.olap, I.nscale);
check('etmt_damped radRF', relmax(radRF, g.outputs.radRF), 1e-6);
check('etmt_damped transRF', relmax(transRF, g.outputs.transRF), 1e-6);
check('etmt_damped nratio', relmax(nratio, g.outputs.nratio_per_wave), 1e-6);
g = load(fullfile(data, 'decon_etmt_se_damped_real.mat'));
I = g.inputs;
[time, HR, HT, varR, varT, diag] = MTCRF_ET_se_damped(I.R, I.T, I.Z, I.N, I.PSI, I.K, ...
    I.Dt, I.taperWin, I.olap, I.nscale);
check('etmt_se_damped radRF', relmax(HR, g.outputs.radRF), 1e-6);
check('etmt_se_damped S0', relmax(diag.S0, g.outputs.S0), 1e-6);

% 8f. sleptap, both branches (M <= 512 direct, M > 512 spline)
g = load(fullfile(data, 'decon_sleptap.mat'));
[PSI, lambda] = sleptap(400, g.inputs.P, g.inputs.K);
check('sleptap M=400 PSI', relmax(PSI, g.outputs.PSI400), 1e-6);
check('sleptap M=400 lambda', relmax(lambda, g.outputs.lambda400), 1e-6);
[PSI, lambda] = sleptap(800, g.inputs.P, g.inputs.K);
check('sleptap M=800 PSI (spline branch)', relmax(PSI, g.outputs.PSI800), 1e-6);
check('sleptap M=800 lambda', relmax(lambda, g.outputs.lambda800), 1e-6);

% 8g. cosine taper
g = load(fullfile(data, 'decon_costaper.mat'));
I = g.inputs;
[out15, F15] = costaper(I.HRin, 1.5, I.Dt);
[out10, F10] = costaper(I.HRin, 1.0, I.Dt);
check('costaper Fcut 1.5', relmax(out15, g.outputs.out15), 1e-12);
check('costaper Filter 1.5', relmax(F15, g.outputs.Filter15), 1e-12);
check('costaper Fcut 1.0', relmax(out10, g.outputs.out10), 1e-12);
check('costaper Filter 1.0', relmax(F10, g.outputs.Filter10), 1e-12);

% 8h. coherence-weighted stack
g = load(fullfile(data, 'decon_stack_real.mat'));
I = g.inputs;
[outRad, outTrans] = stackwithovlpRFs(I.rRF, I.tRF, I.varR, I.varT, I.sparams);
check('stackwithovlpRFs rad', relmax(outRad, g.outputs.outRad), 1e-6);
check('stackwithovlpRFs trans', relmax(outTrans, g.outputs.outTrans), 1e-6);

% ---------------------------------------- 9. clean-room replacements
c = load(fullfile(data, 'golden_clean.mat'));
[f1, X1] = crisprf_rfft(c.x, c.dt);
check('crisprf_rfft spectrum', relmax(X1, c.X_onesided), 1e-12);
check('crisprf_irfft round trip', relmax(crisprf_irfft(f1, X1, c.n), c.x), 1e-12);
pad_ok = true;
for i = 1:size(c.pad_cases, 1)
    xin = ones(c.pad_cases(i, 1), 1);
    [y, nout] = crisprf_padpow2(xin, c.pad_cases(i, 2));
    expect = 2^nextpow2(max(c.pad_cases(i, 1), c.pad_cases(i, 2)));
    if nout ~= expect || numel(y) ~= expect || any(y(1:numel(xin)) ~= 1) || any(y(numel(xin)+1:end) ~= 0)
        pad_ok = false;
    end
end
check('crisprf_padpow2 cases', double(~pad_ok), 0);
y_spl = crisprf_resample(c.t_old, c.y_old, c.t_new, 'spline');
check('crisprf_resample spline (0.3 % allowed)', relmax(y_spl, c.y_ref), 3e-3);

% --------------------------------------- the functions of the Mosaic study
g = load(fullfile(data, 'synth70_KdiagMask2_negative.mat'));
K = KdiagMask2(g.M, g.taus, g.qs, g.H, g.Vp, g.Vs, g.target, g.time_range, 'negative');
check('KdiagMask2 negative', relmax(K, g.Kmask), 0);

g = load(fullfile(data, 'synth70_synthRF.mat'));
tx = synthRF(g.H, g.Vp, g.Vs, g.amp, g.rayP, g.t, g.sigma);
check('synthRF', relmax(g.scale * tx, g.tx), 1e-12);

g = load(fullfile(data, 'synth70_pick_trough_by_penalty.mat'));
model = struct('H', [2.8 14.83 13.18 120 0], 'Vp', [5 6.10 6.50 6.90 8.15], ...
               'Vs', [2.85 3.53 3.71 3.93 4.52], 'target', 4);
m = g.results{3}; t = 6.025 + (0:size(m, 1)-1) * g.dt;
S = pick_trough_by_penalty({m}, g.results{1}, t, g.dt, g.rayP, g.qs, model, g.tPub, g.win);
check('pick_trough_by_penalty stack', relmax(S.stack, g.S.stack), 1e-8);
check('pick_trough_by_penalty time', abs(S.tk - g.S.tk), 1e-9);

q = linspace(-800, 800, 600); t = 6 + (0:1160) * 0.025; p2 = 0.004;
[TT, QQ] = ndgrid(t, q);
ridge = exp(-((TT + (QQ - 100) * p2 - 12) / 0.3).^2 - ((QQ - 100) / 120).^2);
w = width_along_streak(ridge, t, q, [12 100], p2);
check('width_along_streak, known Gaussian', abs(w - 2*120*sqrt(log(2))), 5);

% -------------------------------------------- rotations and the SAC reader
g = load(fullfile(data, 'wave_lqt.mat'));
[L, Q] = lqtrotate(g.pr_Z, g.pr_R, g.pr_T, g.pr_rayp, g.pr_pvel);
check('lqtrotate L', relmax(L, g.pr_L), 1e-12);
check('lqtrotate Q', relmax(Q, g.pr_Q), 1e-12);
[P, SV] = psvrotate([1; 0], [0; 1], [0; 0], 0, 7.5, 7.5/1.7);
check('psvrotate at vertical incidence', max(abs([P - [0.5; 0]; SV - [0; 0.5]])), 1e-12);

header = -12345 * ones(70, 1); header([1 53 58]) = [0.025 33.25 88.5];
numbers = -12345 * ones(40, 1); numbers([7 10 16 36]) = [6 50 1 1];
samples = single(randn(50, 1)); sacFile = [tempname '.sac'];
for order = {'ieee-le', 'ieee-be'}
    fid = fopen(sacFile, 'w', order{1});
    fwrite(fid, header, 'single'); fwrite(fid, numbers, 'int32');
    fwrite(fid, [sprintf('%-8s', 'ABCD') repmat('-12345  ', 1, 23)], 'char');
    fwrite(fid, samples, 'single'); fclose(fid);
    s = readsac(sacFile);
    bad = ~isequal(single(s.DATA1), samples) || s.NPTS ~= 50 || s.CMPAZ ~= 88.5 ...
        || s.BAZ ~= 33.25 || ~isnan(s.MAG) || ~strcmp(s.KSTNM, 'ABCD') || ~isempty(s.KEVNM);
    check(['readsac ' order{1}], double(bad), 0);
end
delete(sacFile);

mustFail = {@() KdiagMask(zeros(3, 4), 6:9, 1:3, [31 34 0], [6.4 8.1 8], [3.85 4.5 4.3], 1)
            @() KdiagMask2(zeros(3, 4), 6:9, 1:3, [31 34 0], [6.4 8.1 8], [3.85 4.5 4.3], 1, [6 35], 'both')
            @() rotateWaveforms([1 2], [3 4], [90 0], 30)
            @() rotateWaveforms([1 2], [3 4], [0 60], 30)};
for j = 1:numel(mustFail)
    stopped = 1; try, mustFail{j}(); stopped = 0; catch, end
    check(['stops: ' extractBefore(extractAfter(func2str(mustFail{j}), '@()'), '(')], 1 - stopped, 0);
end
[r, tr] = rotateWaveforms([1 2], [3 4], [358 88], 30);
k = 30 + 180 - 358;
check('rotateWaveforms, sensor at 358 and 88', max(abs([r - (cosd(k)*[1 2] + sind(k)*[3 4]), ...
      tr - (-sind(k)*[1 2] + cosd(k)*[3 4])])), 1e-12);

% ------------------------------------------------------------------ summary
fprintf('\n=== %d failure(s) ===\n', TESTFAILS);
if TESTFAILS > 0
    error('CRISP-RF MATLAB tests failed');
end

% ------------------------------------------------------------------ helpers
function e = relmax(a, b)
a = double(a(:));
b = double(b(:));
e = max(abs(a - b)) / max(abs(b));
if ~isfinite(e)
    e = inf;
end
end

function check(name, err, tol)
global TESTFAILS
ok = isfinite(err) && err <= tol;
if ok
    fprintf('  PASS  %-38s %.3e  (tol %.0e)\n', name, err, tol);
else
    fprintf('  FAIL  %-38s %.3e  (tol %.0e)\n', name, err, tol);
    TESTFAILS = TESTFAILS + 1;
end
end

function fail(msg)
global TESTFAILS
fprintf('  FAIL  %s\n', msg);
TESTFAILS = TESTFAILS + 1;
end
