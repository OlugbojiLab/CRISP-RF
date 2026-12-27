function [R, T] = srtisTrace(d, dt, rayP, P, Kmask, keep)
% Instrumented copy of lib/srtis.m (= GJI sparse_inverse_radon_data.m, SRTIS, without plotting). The algorithm is
% unchanged line for line; it only records diagnostics. d: nt x np.  keep: iterations whose models are stored.
% T.res(k)   ||d - L m_k|| / ||d||  (time domain, all traces), k = 0 is m0
% T.l1(k)    ||m_k||_1 ;  T.nnz(k) fraction of nonzero coefficients ;  T.thr(k) threshold applied at step k
% T.mk{j}    model after iteration keep(j) (before the final masked step)
[nt, np] = size(d); q = P.qs; nq = numel(q); nfft = 2*(2^nextpow2(nt)); D = fft(d, nfft, 1);
ilow = max(floor(P.fmin*dt*nfft)+1, 2); ihigh = min(floor(P.fmax*dt*nfft)+1, floor(nfft/2)+1);
Lf = @(k) exp(-1i*(2*pi*(k-1)/nfft/dt)*(rayP.^2)'*q);
M0 = zeros(nfft, nq);
for k = ilow:ihigh
    L = Lf(k); x = L' * ((L*L' + P.mu*eye(np)) \ D(k,:).'); M0(k,:) = x.'; M0(nfft+2-k,:) = conj(x).';
end
M0(nfft/2+1,:) = 0; m0 = real(ifft(M0,[],1)); m0 = m0(1:nt,:);
R.m0 = m0; R.mk1 = m0; R.dfilt = [];
nd = norm(d(:)); [~, d0] = fwd(M0);
T.res = nan(P.maxiter,1); T.l1 = T.res; T.nnz = T.res; T.thr = T.res; T.mk = cell(numel(keep),1); T.keep = keep;
T.res0 = norm(d(:) - d0(:))/nd; T.l10 = sum(abs(m0(:))); T.nnz0 = nnz(m0)/numel(m0); T.dpred0 = d0;
Mkm1 = M0; mkm1 = m0; Dmkm1 = abs(Mkm1); mk1 = m0;
for kstep = 1:P.maxiter
    if kstep == P.maxiter
        [Mk1, mmask] = shrink_tdsrt_mask(mkm1, Dmkm1, kstep, P.maxiter, P.alpha, P.tstep, nfft, Kmask);
        [~, R.dfilt] = fwd(Mk1); R.mmask = mmask; break
    end
    DD = D - fwd(Mkm1);
    Mres = zeros(nfft, nq);
    for k = ilow:ihigh
        L = Lf(k); x = L' * ((L*L' + eye(np)) \ DD(k,:).'); Mres(k,:) = x.'; Mres(nfft+2-k,:) = conj(x).';
    end
    Mres(nfft/2+1,:) = 0; Dmkm1 = real(ifft(Mres,[],1)); Dmkm1 = Dmkm1(1:nt,:);
    if kstep == 1, T.upd1 = Dmkm1; end                                   % first back-projected residual
    mup = mkm1 + (2*P.tstep)*Dmkm1;                                      % = shrink_tdsrt's mup (diagnostic only)
    T.thr(kstep) = P.alpha*((P.maxiter-kstep)/P.maxiter) * max(abs(mup),[],'all')/max(mup,[],'all');
    [Mk1, mk1] = shrink_tdsrt(mkm1, Dmkm1, kstep, P.maxiter, P.alpha, P.tstep, nfft);
    Mkm1 = Mk1; mkm1 = mk1;
    [~, dk] = fwd(Mk1); T.res(kstep) = norm(d(:) - dk(:))/nd; T.l1(kstep) = sum(abs(mk1(:))); T.nnz(kstep) = nnz(mk1)/numel(mk1);
    j = find(keep == kstep); if ~isempty(j), T.mk{j} = mk1; end
end
R.mk1 = mk1; [~, T.dpred] = fwd(fft(mk1, nfft, 1));
    function [Dout, dout] = fwd(M)
        Dout = zeros(nfft, np);
        for kk = ilow:ihigh
            y = Lf(kk)*M(kk,:).'; Dout(kk,:) = y.'; Dout(nfft+2-kk,:) = conj(y).';
        end
        Dout(nfft/2+1,:) = 0; dout = real(ifft(Dout,[],1)); dout = dout(1:nt,:);
    end
end
