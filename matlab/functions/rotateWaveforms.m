function [ horRad, horTrans ] = rotateWaveforms( horN, horE, cmpazNE, BAZ)
%rotateWaveforms Summary of this function goes here
% use horizontal component azimuths and bazz value to rotate horizontals
% into ray coordinates R, T
% Authors: Vedran Lekic, Tolulope Olugboji - University of Maryland
%          Updated - Jan 17. 2015

% baz is earthquake back azimuth

degTol = 5; % sometimes orientations are just a few degrees off - ignore then

% the second sensor must point 90 degrees clockwise from the first
if abs(mod(cmpazNE(2) - cmpazNE(1), 360) - 90) > degTol
    error('crisprf:azimuth', 'Horizontal components are not orthogonal and right-handed - 5 deg Tolerance!')
end

k = wrapTo360(BAZ+180-cmpazNE(1));

ROT = [cosd(k) sind(k); -sind(k) cosd(k)];


H = double(ROT*[horN; horE]);

horRad = H(1,:); horTrans = H(2,:);


end


