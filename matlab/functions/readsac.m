function S = readsac(filename)
%READSAC Read one binary SAC file, header version 6, of either byte order.
%
%   S has one field for each header variable, named as in the SAC manual (for
%   example S.DELTA, S.NPTS, S.BAZ, S.CMPAZ, S.KSTNM), and the samples in
%   S.DATA1. An undefined number (-12345 in the file) is NaN and an undefined
%   word is empty. Codes such as IFTYPE stay numbers.
%   Written from the format description in the SAC manual (IRIS).
%
%   Copyright (c) 2026 Olugboji Lab, University of Rochester
%   SPDX-License-Identifier: GPL-3.0-or-later
floats = ['DELTA DEPMIN DEPMAX SCALE ODELTA B E O A - T0 T1 T2 T3 T4 T5 T6 T7 T8 T9 F ' ...
    'RESP0 RESP1 RESP2 RESP3 RESP4 RESP5 RESP6 RESP7 RESP8 RESP9 STLA STLO STEL STDP ' ...
    'EVLA EVLO EVEL EVDP MAG USER0 USER1 USER2 USER3 USER4 USER5 USER6 USER7 USER8 USER9 ' ...
    'DIST AZ BAZ GCARC - - DEPMEN CMPAZ CMPINC XMINIMUM XMAXIMUM YMINIMUM YMAXIMUM - - - - - - -'];
integers = ['NZYEAR NZJDAY NZHOUR NZMIN NZSEC NZMSEC NVHDR NORID NEVID NPTS NSPTS NWFID ' ...
    'NXSIZE NYSIZE - IFTYPE IDEP IZTYPE - IINST ISTREG IEVREG IEVTYP IQUAL ISYNTH IMAGTYP ' ...
    'IMAGSRC - - - - - - - - LEVEN LPSPOL LOVROK LCALDA -'];
words = ['KSTNM KEVNM KHOLE KO KA KT0 KT1 KT2 KT3 KT4 KT5 KT6 KT7 KT8 KT9 KF KUSER0 KUSER1 ' ...
    'KUSER2 KCMPNM KNETWK KDATRD KINST'];

for order = {'ieee-le', 'ieee-be'}
    fid = fopen(filename, 'r', order{1});
    if fid < 0, error('crisprf:readsac', 'cannot open %s', filename); end
    f = fread(fid, 70, 'single'); n = fread(fid, 40, 'int32'); k = fread(fid, 192, '*char')';
    if numel(n) == 40 && n(7) == 6, break; end
    fclose(fid); fid = -1;
end
if fid < 0, error('crisprf:readsac', '%s is not a SAC file of header version 6', filename); end
S.DATA1 = fread(fid, n(10), 'single');
fclose(fid);
if numel(S.DATA1) ~= n(10), error('crisprf:readsac', '%s is shorter than its header says', filename); end

f(f == -12345) = NaN; n(n == -12345) = NaN;
[~, name, ext] = fileparts(filename);
S.FILENAME = [name, ext];
S = put(S, strsplit(floats), f);
S = put(S, strsplit(integers), n);
names = strsplit(words); at = 1;
for i = 1:numel(names)
    len = 8; if strcmp(names{i}, 'KEVNM'), len = 16; end
    word = strtrim(strrep(k(at:at+len-1), char(0), ' ')); at = at + len;
    if strncmp(word, '-12345', 6), word = ''; end
    S.(names{i}) = word;
end
end

function S = put(S, names, values)
for i = find(~strcmp(names, '-')), S.(names{i}) = values(i); end
end
