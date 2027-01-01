function print_checks(checks)
%PRINT_CHECKS Print a table of obtained values and stop if one is out of range.
%
%   Used at the end of the scripts in matlab/examples.
%   checks  rows of {quantity, lowest accepted, highest accepted, obtained}
%
%   Copyright (c) 2026 Olugboji Lab, University of Rochester
%   SPDX-License-Identifier: GPL-3.0-or-later
failed = 0;
fprintf('\n%-44s %-18s %-10s %s\n', 'quantity', 'accepted', 'obtained', 'pass');
for k = 1:size(checks, 1)
    [name, lo, hi, got] = checks{k, :};
    ok = got >= lo - 1e-9 && got <= hi + 1e-9;
    word = 'yes'; if ~ok, word = 'NO'; failed = failed + 1; end
    fprintf('%-44s %-18s %-10.4g %s\n', name, sprintf('%g to %g', lo, hi), got, word);
end
fprintf('%d of %d checks pass\n', size(checks, 1) - failed, size(checks, 1));
if failed > 0, error('crisprf:checks', '%d value(s) out of range', failed); end
end
