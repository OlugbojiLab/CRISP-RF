function [time, binvals, radRF, transRF, varR, varT, nratio] = ...
    MTCRF_ET_damped(RR, TT, ZZ, NN, Dt, Fcut, binparams, dist, rayp, taperWin, olap, nscale)
% Copy of as-run MTCRF_ET.m (sha256 87d8beff...) whose only change is the
% call to MTCRF_ET_se_damped instead of MTCRF_ET_se.  Binning, stacking,
% cosine taper and inverse FFT are byte-for-byte the same as the as-run driver.
if nargin < 12 || isempty(nscale)
    nscale = 1;
end

% get binning parameters
binmin = binparams(1);
binmax = binparams(2);
bindelta = binparams(3);

hdist = histogram(dist, 'BinMethod', 'sqrt');

stackparams.binedge = binmin:bindelta:binmax;
stackparams.nbins = length(stackparams.binedge)-1;
stackparams.deltabin = binparams(4);

stackparams.bincnt = hdist.Values;
stackparams.binlims = hdist.BinLimits;
stackparams.distvals = hdist.Data;

% define ray parameter (x) and epicentral distance (y) column vectors for
% the stacked receiver functions
x = dist;
if isrow(x)
    x = x';
end

y = rayp;
if isrow(y)
    y = y';
end

% find unique values of ray parameter (x) and corresponding epicentral
% distance (y)
[xu, iu, ~] = unique(x);
yu = y(iu);

% define x and y bins as column vectors
xbin = stackparams.binedge(1:stackparams.nbins);
ybin = interp1(xu, yu, xbin, 'linear', 'extrap');
binvals = [xbin; ybin]';
 
% initialize output matrices for RF and variance
[N, nwaves] = size(RR);
radRF = zeros(N, nwaves);
transRF = zeros(N, nwaves);
varR = zeros(N, nwaves);
varT = zeros(N, nwaves);

% pre-define slepian taper using input taper window length
P = 2.5;
K = 2;
Ntaper = round(taperWin / Dt);
[PSI, ~] = sleptap(Ntaper, P, K);

% for loop to calculate single trace RF
nratio = nan(nwaves, 1);

for iwave = 1: nwaves

    R = RR(:, iwave);
    T = TT(:, iwave);
    Z = ZZ(:, iwave);
    dnoi = NN(:, iwave);

    [~, radRF(:, iwave), transRF(:,iwave), varR(:, iwave), varT(:,iwave), diag] = ...
        MTCRF_ET_se_damped(R, T, Z, dnoi, PSI, K, Dt, taperWin, olap, nscale);
    % median of S0/SZZ over the pass band 0.1-1.5 Hz (index 1 is DC)
    fmax = 1/(2*Dt);
    Df = fmax/(N/2);
    f = Df*[0:N/2,-N/2+1:-1]';
    band = (f >= 0.1) & (f <= 1.5);
    nratio(iwave) = median(real(diag.S0(band)) ./ real(diag.SZZ(band)));

end

% stack
[radRFstck, transRFstck] = stackwithovlpRFs(radRF, transRF, varR, varT, stackparams);
[ntime, nbins] = size(radRFstck);

% time domain receiver functions after stackign
radRF = zeros(ntime, nbins);
transRF = zeros(ntime, nbins);

% transform to time domain
fmax = 1/(2.0*Dt);

for ibin = 1: nbins

    HRin = radRFstck(:, ibin);
    HTin = transRFstck(:, ibin);

    [HR, ~] = costaper(HRin, Fcut, Dt);
    [HT, ~] = costaper(HTin, Fcut, Dt);

    radRF(:, ibin) = (2*fmax/Fcut) .* fftshift(real(ifft(HR)));  % -tlag to +tlag in time
    transRF(:, ibin) = (2*fmax/Fcut) .* fftshift(real(ifft(HT)));

end

time = ((0:N-1)-floor(N/2)) * Dt;
