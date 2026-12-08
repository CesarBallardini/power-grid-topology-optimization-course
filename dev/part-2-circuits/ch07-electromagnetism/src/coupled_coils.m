function r = coupled_coils(l1, l2, m, i1, i2, f)
  % Two coupled coils (Chapter 7, Exercise 6): inductances in henries, currents in amperes signed by the dot
  % convention (positive into the dotted terminal), frequency f in hertz. Fields of r:
  % k = M / sqrt(L1 L2); l_aid, l_opp = L1 + L2 +/- 2M; m_series = (l_aid - l_opp) / 4;
  % w = 1/2 L1 i1^2 + 1/2 L2 i2^2 + M i1 i2 (w_rev with i2 reversed);
  % i2_min = -M i1 / L2 and w_min = 1/2 (L1 - M^2 / L2) i1^2, the minimum of w for that i1;
  % x1 = 2 pi f L1 and x_sc = 2 pi f (L1 - M^2 / L2), coil 1 seen with coil 2 short-circuited.
  energy = @(a, b) 0.5 * l1 * a.^2 + 0.5 * l2 * b.^2 + m * a .* b;
  r.k = m / sqrt(l1 * l2);
  r.l_aid = l1 + l2 + 2 * m;
  r.l_opp = l1 + l2 - 2 * m;
  r.m_series = (r.l_aid - r.l_opp) / 4;
  r.w = energy(i1, i2);
  r.w_rev = energy(i1, -i2);
  r.i2_min = -m * i1 / l2;
  r.w_min = energy(i1, r.i2_min);
  r.x1 = 2 * pi * f * l1;
  r.x_sc = 2 * pi * f * (l1 - m^2 / l2);
end

%!test
%! r = coupled_coils(40e-3, 90e-3, 54e-3, 10, 4, 50);
%! assert(r.k, 0.9, 1e-12)
%! assert([r.l_aid r.l_opp r.m_series], [238e-3 22e-3 54e-3], 1e-12)
%! assert([r.w r.w_rev], [4.88 0.56], 1e-12)
%! assert([r.i2_min r.w_min], [-6 0.38], 1e-12)
%! assert([r.x1 r.x_sc], [12.566 2.388], 5e-4)
%! assert(r.x_sc / r.x1, 1 - r.k^2, 1e-12)

%!test
%! % M above sqrt(L1 L2) = 60 mH: the energy would go negative, so no such pair exists
%! r = coupled_coils(40e-3, 90e-3, 70e-3, 10, 4, 50);
%! assert([r.i2_min r.w_min], [-7.778 -0.722], 5e-4)
%! assert(r.k > 1)
