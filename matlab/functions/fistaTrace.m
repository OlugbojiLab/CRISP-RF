function [m, T] = fistaTrace(d, dt, rayP, q, flow, fhigh, lam, mu, maxiter, keep, seed)
% SRTFISTA that also records the misfit and the nonzero cells at each iteration. Same algorithm as
% sparse_inverse_radon_fista.m. Used for Supplementary Figures 12 and 13 of the Mosaic study. rng(seed) fixes the power-iteration start (the original uses rand without a seed).
N = 2; [nt, np] = size(d); nq = numel(q); nfft = 2*(2^nextpow2(nt)); D = fft(d, nfft, 1); M0 = zeros(nfft, nq); i = sqrt(-1);
ilow = max(floor(flow*dt*nfft)+1, 2); ihigh = min(floor(fhigh*dt*nfft)+1, floor(nfft/2)+1);
LLL = zeros(nfft, np, nq);
for ifreq = 1:nfft, f = 2.*pi*(ifreq-1)/nfft/dt; LLL(ifreq,:,:) = exp(i*f*(rayP.^N)'*q); end
Q = eye(nq);
for ifreq = ilow:ihigh
    L = squeeze(LLL(ifreq,:,:)); y = D(ifreq,:)'; x = (L'*L + mu*Q) \ (L'*y); M0(ifreq,:) = x'; M0(nfft+2-ifreq,:) = conj(x)';
end
M0(nfft/2+1,:) = 0; m0 = real(ifft(M0,[],1)); m0 = m0(1:nt,:);
rng(seed); b_k = rand(nt, nq); B_k = fft(real(b_k), nfft, 1);
for it = 1:2
    [B_k1, ~] = radon3d_forward(LLL, B_k, nt, ilow, ihigh); [~, b_k1] = radon3d_forward_adjoint(LLL, B_k1, nt, ilow, ihigh);
    b_k = b_k1 ./ sqrt(sum(b_k1(:).^2)); B_k = fft(real(b_k), nfft, 1);
end
[B_k_temp, ~] = radon3d_forward(LLL, B_k, nt, ilow, ihigh); [~, b_k_temp] = radon3d_forward_adjoint(LLL, B_k_temp, nt, ilow, ihigh);
Lip = sum(b_k.*b_k_temp, 'all') / sum(b_k.*b_k, 'all');
m = m0; s = m; q_t = 1; step = 1/Lip*0.9;
nd = norm(d(:)); E = abs(q) >= 0.9*max(abs(q));
T.m0 = m0; T.Lip = Lip; T.step = step; T.thr = step*lam; T.keep = keep; T.mk = cell(numel(keep),1);
[~, d0] = radon3d_forward(LLL, fft(m0, nfft, 1), nt, ilow, ihigh); T.res0 = norm(d(:)-d0(:))/nd; T.dpred0 = d0;
T.res = nan(maxiter,1); T.obj = T.res; T.nnz = T.res; T.l1 = T.res; T.edge = T.res;
for kstep = 1:maxiter
    [temp, ~] = radon3d_forward(LLL, fft(real(s), nfft, 1), nt, ilow, ihigh);
    [~, temp] = radon3d_forward_adjoint(LLL, temp - D, nt, ilow, ihigh);
    z = s - step*temp; m_prev = m; m = wthresh(z, 's', step*lam);
    q_new = 0.5*(1 + sqrt(1 + 4*q_t^2)); s = m + (q_t-1)/q_new*(m - m_prev); q_t = q_new;
    [~, dk] = radon3d_forward(LLL, fft(m, nfft, 1), nt, ilow, ihigh);
    T.res(kstep) = norm(d(:)-dk(:))/nd; T.l1(kstep) = sum(abs(m(:))); T.obj(kstep) = 0.5*norm(d(:)-dk(:))^2 + lam*T.l1(kstep);
    T.nnz(kstep) = nnz(m)/numel(m); T.edge(kstep) = sum(sum(m(:,E).^2))/max(sum(m(:).^2), eps);
    j = find(keep == kstep); if ~isempty(j), T.mk{j} = m; end
    if kstep == maxiter, T.dpred = dk; end
end
end
