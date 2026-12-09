function s = switch_closing()
  % Thevenin equivalent across an open switch and the currents after it closes (Chapter 8, Exercise 7).
  % Ground node 0 and nodes 1-4 (Octave rows 1-5); 6 A enter at node 1, 2 A and 3 A leave at nodes 2 and 4.
  % The open switch (0.5 ohm) joins nodes 2 and 3. Two solves give Voc = v2 - v3 and Rth; closing the switch
  % makes I = Voc / (Rth + r) flow from 2 to 3, and every branch current becomes i_open - I * i_test.
  fr = [0 1 1 2 3 0]; to = [1 2 3 4 4 4]; g = [5 2 4 3 1 2];
  inj = [-1 6 -2 0 -3];
  a = 2; b = 3; r = 0.5;
  [s.v_open, s.i_open] = nodal_solve(fr, to, g, inj);
  test = zeros(1, 5); test(a + 1) = 1; test(b + 1) = -1;
  [v_test, s.i_test] = nodal_solve(fr, to, g, test);
  s.voc = s.v_open(a + 1) - s.v_open(b + 1);
  s.rth = v_test(a + 1) - v_test(b + 1);
  s.i_switch = s.voc / (s.rth + r);
  s.i_pred = s.i_open - s.i_switch * s.i_test;
  [~, i_closed] = nodal_solve([fr a], [to b], [g 1 / r], inj);
  s.i_closed = i_closed;
  s.i_ideal = s.voc / s.rth;
end

function [v, i] = nodal_solve(fr, to, g, inj)
  % The lab's solver: G = A' diag(g) A with node 0 (row 1) grounded; branch currents g .* (A v), from fr to to.
  n = numel(inj); m = numel(fr);
  A = zeros(m, n);
  A(sub2ind([m n], 1:m, fr + 1)) = 1;
  A(sub2ind([m n], 1:m, to + 1)) = -1;
  G = A' * diag(g) * A;
  v = zeros(n, 1);
  v(2:n) = G(2:n, 2:n) \ inj(2:n)';
  i = g' .* (A * v);
end

%!test
%! s = switch_closing();
%! assert(s.v_open', [0 0.5167 -0.6683 0.2550 -0.7917], 5e-5)
%! assert(s.i_open', [-2.5833 2.3700 1.0467 0.3700 1.0467 1.5833], 5e-5)
%! assert(s.voc, -0.9233, 5e-5)       % node 3 is higher than node 2
%! assert(s.rth, 0.4467, 5e-5)

%!test
%! s = switch_closing();
%! assert(s.i_switch, -0.9754, 5e-5)  % 0.9754 A from node 3 to node 2
%! assert(s.i_closed(end), s.i_switch, 1e-12)
%! assert(s.i_pred', [-2.4208 1.8433 1.7359 0.8187 0.7606 1.4208], 5e-5)
%! assert(s.i_pred, s.i_closed(1:end - 1), 1e-13)
%! assert(s.i_ideal, -2.0672, 5e-5)
