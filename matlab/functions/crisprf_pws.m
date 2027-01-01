function [stack, coherence] = crisprf_pws(traces, power)
%CRISPRF_PWS Phase-weighted stack of the columns of a matrix.
%
%   The linear stack is multiplied by the phase coherence raised to a power,
%   Schimmel & Paulssen (1997), Geophys. J. Int. 130, 497-505, eq. 2.
%   Python: crisprf.pws_stack.
%
%   Copyright (c) 2026 Olugboji Lab, University of Rochester
%   SPDX-License-Identifier: GPL-3.0-or-later
phase = angle(hilbert(traces));
coherence = abs(sum(exp(1i * phase), 2)) / size(traces, 2);
stack = mean(traces, 2) .* coherence.^power;
end
