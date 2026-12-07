function [r, r_free] = q_limits(factor, qmax)
  % The five-bus grid of the Lab (CASE5 of nr_power_flow.py) with every load multiplied by factor and the
  % generator at bus 2 limited to qmax Mvar, solved by MATPOWER's runpf with and without enforcing the
  % reactive limits (Chapter 15, Exercise 7). pf.enforce_q_lims = 1 is the PV->PQ switching of q_limits.py.
  mpc = case5_lab();
  mpc.bus(:, 3:4) = factor * mpc.bus(:, 3:4);    % PD, QD
  mpc.gen(2, 4) = qmax;                          % QMAX of the generator at bus 2
  mpopt = mpoption('pf.alg', 'NR', 'pf.tol', 1e-10, 'verbose', 0, 'out.all', 0);
  r_free = runpf(mpc, mpopt);
  r = runpf(mpc, mpoption(mpopt, 'pf.enforce_q_lims', 1));
end

function mpc = case5_lab()
  % Same data as CASE5 in nr_power_flow.py, MATPOWER column order.
  mpc.version = '2';
  mpc.baseMVA = 100;
  mpc.bus = [
    1 3  0  0 0 0 1 1.06  0 230 1 1.1 0.9
    2 2 20 10 0 0 1 1.045 0 230 1 1.1 0.9
    3 1 45 15 0 0 1 1.0   0 230 1 1.1 0.9
    4 1 40  5 0 0 1 1.0   0 230 1 1.1 0.9
    5 1 60 10 0 0 1 1.0   0 230 1 1.1 0.9
  ];
  mpc.gen = [
    1  0 0 300 -300 1.06  100 1 300 0 zeros(1, 11)
    2 40 0 300 -300 1.045 100 1 300 0 zeros(1, 11)
  ];
  mpc.branch = [
    1 2 0.02 0.06 0.06 250 250 250 0 0 1 -360 360
    1 3 0.08 0.24 0.05 250 250 250 0 0 1 -360 360
    2 3 0.06 0.18 0.04 250 250 250 0 0 1 -360 360
    2 4 0.06 0.18 0.04 250 250 250 0 0 1 -360 360
    2 5 0.04 0.12 0.03 250 250 250 0 0 1 -360 360
    3 4 0.01 0.03 0.02 250 250 250 0 0 1 -360 360
    4 5 0.08 0.24 0.05 250 250 250 0 0 1 -360 360
  ];
end

%!test
%! if isempty(which('runpf')), disp('MATPOWER not on the path, test skipped'); return; end
%! [r, r_free] = q_limits(1, 40);                % nominal load: the limit is not reached
%! assert(r.success == 1)
%! assert(r_free.gen(2, 3), 25.1, 0.05)          % QG of the generator at bus 2, Mvar
%! assert(r.bus(:, 8), r_free.bus(:, 8), 1e-9)

%!test
%! if isempty(which('runpf')), disp('MATPOWER not on the path, test skipped'); return; end
%! [r, r_free] = q_limits(2, 40);                % loads doubled: bus 2 runs out of reactive power
%! assert(r.success == 1 && r_free.success == 1)
%! assert(r.gen(2, 3), 40, 1e-6)
%! assert(r_free.bus(:, 8)', [1.06 1.045 0.981 0.980 0.972], 5e-4)
%! assert(r.bus(:, 8)', [1.06 0.988 0.934 0.931 0.913], 5e-4)
