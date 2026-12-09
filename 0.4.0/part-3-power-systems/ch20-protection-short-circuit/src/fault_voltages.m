function [r, ib, ik] = fault_voltages(br, src, n, k, un, c)
  % Bolted three-phase fault at bus k (Chapter 20, Exercise 9): retained voltages r = 1 - Z(:, k) / Z(k, k),
  % branch currents ib (kA, from br(:, 1) to br(:, 2)) and I''k (kA). br = [from to x_ohm], src = [bus x_ohm].
  Y = zeros(n);
  for m = 1:rows(br)
    i = br(m, 1); j = br(m, 2); y = 1 / br(m, 3);
    Y([i j], [i j]) += [y -y; -y y];
  end
  for m = 1:rows(src)
    Y(src(m, 1), src(m, 1)) += 1 / src(m, 2);
  end
  Z = inv(Y);
  r = 1 - Z(:, k) / Z(k, k);
  v = c * un / sqrt(3) * r;
  ib = (v(br(:, 1)) - v(br(:, 2))) ./ br(:, 3);
  ik = c * un / (sqrt(3) * Z(k, k));
end

%!test
%! br = [1 2 8; 2 3 6; 3 4 6; 4 5 8; 2 4 10; 1 3 12]; src = [1 2; 5 3];
%! [r, ib, ik] = fault_voltages(br, src, 5, 3, 110, 1.1);
%! assert(ik, 12.37, 0.005)
%! assert(r', [0.76 0.33 0 0.35 0.82], 0.005)
%! assert(ib', [3.77 3.87 -4.04 -4.15 -0.10 4.45], 0.005)
%! assert(ib(2) + ib(6) - ib(3), ik, 1e-12)   % currents into bus 3 add up to I''k

%!test
%! br = [1 2 8; 2 3 6; 6 4 6; 4 5 8; 2 4 10; 1 6 12]; src = [1 2; 5 3];   % bus 3 split, new node 6
%! [r, ib, ik] = fault_voltages(br, src, 6, 3, 110, 1.1);
%! assert(ik, 5.55, 0.005)
%! assert(ib(2), ik, 1e-12)                    % all of it through 2-3
%! assert(r', [0.88 0.48 0 0.76 0.93 0.80], 0.005)
%! assert(find(r < 0.5)', [2 3])
