function [Gred, gdelta, v, vs] = star_delta(g, i_outer, ref)
  % Eliminate the centre of a star by a Schur complement (Chapter 2, Exercise 7). g holds the n arm
  % conductances; the nodes are ordered (outer nodes 1..n | centre n+1). Gred = Gkk - Gks * inv(Gss) * Gsk
  % is the Laplacian of the delta (complete graph), gdelta its branch conductances in the order
  % (1,2), (1,3), ..., (n-1,n). With injections i_outer at the outer nodes and node ref at 0 V,
  % v are the outer voltages from the reduced system and vs the centre voltage by back-substitution.
  n = numel(g);
  G = laplacian(1:n, (n + 1) * ones(1, n), g, n + 1);
  k = 1:n;
  s = n + 1;
  Gred = G(k, k) - G(k, s) * (G(s, s) \ G(s, k));
  gdelta = [];
  for i = 1:n - 1
    gdelta = [gdelta, -Gred(i, i + 1:n)];  % branch (i, j) of the delta is -Gred(i, j)
  end
  if nargin > 1
    keep = setdiff(1:n, ref);
    v = zeros(n, 1);
    v(keep) = Gred(keep, keep) \ i_outer(keep);
    vs = -G(s, k) * v / G(s, s);
  end
end

%!test
%! [Gred, gdelta, v, vs] = star_delta([2 3 5], [1; -0.4; -0.6], 3);
%! assert(Gred, [1.6 -0.6 -1; -0.6 2.1 -1.5; -1 -1.5 2.5], 1e-12)
%! assert(sum(Gred, 2), zeros(3, 1), 1e-12)              % again a Laplacian
%! assert(gdelta, [0.6 1.0 1.5], 1e-12)                   % g_ab, g_ac, g_bc
%! assert(v, [0.62; -1/75; 0], 1e-12)
%! assert(vs, 0.12, 1e-12)
%! % the full system with the centre kept, node c (3) grounded: unknowns v_a, v_b, v_s
%! G = laplacian([1 2 3], [4 4 4], [2 3 5], 4);
%! u = G([1 2 4], [1 2 4]) \ [1; -0.4; 0];
%! assert(u, [v(1:2); vs], 1e-12)
%!test
%! [~, gdelta] = star_delta([1 2 3 4]);
%! assert(gdelta, [0.2 0.3 0.4 0.6 0.8 1.2], 1e-12)      % (1,2) (1,3) (1,4) (2,3) (2,4) (3,4)
%!test
%! for n = 2:8
%!   [~, gdelta] = star_delta(ones(1, n));
%!   assert(numel(gdelta), n * (n - 1) / 2)
%! end
