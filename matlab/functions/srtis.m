function R = srtis(d, dt, rayP, P, Kmask)
% GJI sparse_inverse_radon_data.m, without plotting. d: nt x np.
[nt, np] = size(d); q = P.qs; nq = numel(q); nfft = 2*(2^nextpow2(nt)); D = fft(d, nfft, 1);
ilow = max(floor(P.fmin*dt*nfft)+1, 2); ihigh = min(floor(P.fmax*dt*nfft)+1, floor(nfft/2)+1);
Lf = @(k) exp(-1i*(2*pi*(k-1)/nfft/dt)*(rayP.^2)'*q);   % = GJI's exp(+i..) with its conjugate-transpose convention (t = tau + q p^2)
M0 = zeros(nfft, nq);
for k = ilow:ihigh
    L = Lf(k); x = L' * ((L*L' + P.mu*eye(np)) \ D(k,:).'); M0(k,:) = x.'; M0(nfft+2-k,:) = conj(x).';
end
M0(nfft/2+1,:) = 0; m0 = real(ifft(M0,[],1)); m0 = m0(1:nt,:);
R.m0 = m0; R.mk1 = m0; R.dfilt = [];
if P.maxiter == 0, return; end
Mkm1 = M0; mkm1 = m0; Dmkm1 = abs(Mkm1); mk1 = m0;
for kstep = 1:P.maxiter
    if kstep == P.maxiter
        [Mk1, mmask] = shrink_tdsrt_mask(mkm1, Dmkm1, kstep, P.maxiter, P.alpha, P.tstep, nfft, Kmask);
        [~, R.dfilt] = fwd(Mk1); R.mmask = mmask; break
    end
    DD = D - fwd(Mkm1);                            % data residual (freq), as radon3d_forward's Dout
    Mres = zeros(nfft, nq);
    for k = ilow:ihigh
        L = Lf(k); x = L' * ((L*L' + eye(np)) \ DD(k,:).'); Mres(k,:) = x.'; Mres(nfft+2-k,:) = conj(x).';
    end
    Mres(nfft/2+1,:) = 0; Dmkm1 = real(ifft(Mres,[],1)); Dmkm1 = Dmkm1(1:nt,:);
    [Mk1, mk1] = shrink_tdsrt(mkm1, Dmkm1, kstep, P.maxiter, P.alpha, P.tstep, nfft);
    Mkm1 = Mk1; mkm1 = mk1;
end
R.mk1 = mk1;
    function [Dout, dout] = fwd(M)
        Dout = zeros(nfft, np);
        for kk = ilow:ihigh
            y = Lf(kk)*M(kk,:).'; Dout(kk,:) = y.'; Dout(nfft+2-kk,:) = conj(y).';
        end
        Dout(nfft/2+1,:) = 0; dout = real(ifft(Dout,[],1)); dout = dout(1:nt,:);
    end
end

