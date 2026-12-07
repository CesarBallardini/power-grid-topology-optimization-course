function t = parallel_taps(kind, steps)
  % Two parallel 200 MVA, 220/110 kV transformers (vk = 12 %, vkr = 0.3 %) feeding 150 MW + 50 Mvar at 110 kV
  % from a 220 kV source at 1.0 pu; the first one has a tap changer on its HV side (Chapter 15, Exercise 8).
  % kind = 'ratio' sets the TAP column to 1 + 1.25 % per step, kind = 'phase' the SHIFT column to 1.5 degrees
  % per step. Returns one row per step: [step, P1, Q1, P2, Q2 (MW, Mvar at the HV side), |V| at 110 kV (pu)].
  if nargin < 2, steps = -4:4; end
  base = 100;                                    % MVA
  z = 0.12 * base / 200;                         % |z| of each transformer on the system base, pu
  r = 0.003 * base / 200;
  x = sqrt(z^2 - r^2);
  mpc.version = '2';
  mpc.baseMVA = base;
  %          bus type Pd  Qd Gs Bs area Vm Va baseKV zone Vmax Vmin
  mpc.bus = [1   3    0   0  0  0  1    1  0  220    1    1.1  0.9
             2   1  150  50  0  0  1    1  0  110    1    1.1  0.9];
  mpc.gen = [1 0 0 999 -999 1.0 base 1 999 0 zeros(1, 11)];
  %             f t r x b rateA rateB rateC ratio angle status angmin angmax
  mpc.branch = [1 2 r x 0 0 0 0 1 0 1 -360 360
                1 2 r x 0 0 0 0 1 0 1 -360 360];
  mpopt = mpoption('pf.tol', 1e-10, 'verbose', 0, 'out.all', 0);
  t = zeros(numel(steps), 6);
  for k = 1:numel(steps)
    m = mpc;
    if strcmp(kind, 'ratio')
      m.branch(1, 9) = 1 + 0.0125 * steps(k);    % TAP
    else
      m.branch(1, 10) = 1.5 * steps(k);          % SHIFT, degrees; same sign as the pandapower tap position
    end
    res = runpf(m, mpopt);
    t(k, :) = [steps(k), res.branch(1, 14:15), res.branch(2, 14:15), res.bus(2, 8)];   % PF, QF, PF, QF, VM
  end
end

%!test
%! if isempty(which('runpf')), disp('MATPOWER not on the path, test skipped'); return; end
%! t = parallel_taps('ratio', [-4 0 4]);
%! assert(t(2, 2:5), [75.1 28.9 75.1 28.9], 0.05)          % neutral: the units share the load equally
%! assert(t([1 3], 3)', [75.6 -9.4], 0.05)                 % ratio taps move Q1
%! assert(t([1 3], 6)', [1.009 0.958], 5e-4)               % and the voltage at 110 kV
%! assert(max(abs(t(:, 2) - t(2, 2))) < 3.2)               % while P1 barely moves

%!test
%! if isempty(which('runpf')), disp('MATPOWER not on the path, test skipped'); return; end
%! t = parallel_taps('phase', [-4 0 4]);
%! assert(t([1 3], 2)', [160.8 -10.4], 0.05)               % phase taps move P1
%! assert(max(abs(t(:, 3) - t(2, 3))) < 6.5)               % with a small change of Q1
