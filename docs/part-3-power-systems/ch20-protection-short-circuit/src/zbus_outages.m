function [Znew, den] = zbus_outages(Z, i, j, x)
  % Z_bus after removing branch i-j of reactance x (ohm), by Sherman-Morrison (Chapter 20, Exercise 7):
  % Z' = Z + (Z a)(Z a)' / (x - a' Z a), a the incidence column. den = 0 means a bridge: Znew is empty.
  za = Z(:, i) - Z(:, j);
  den = x - (za(i) - za(j));
  if abs(den) <= 1e-9 * x
    Znew = [];
  else
    Znew = Z + (za * za') / den;
  end
end

%!function Y = radial_ybus(keep)
%!  % Exercise 2's five buses plus the radial 15 ohm line 4-6; keep selects the branches in service
%!  br = [1 2 8; 2 3 6; 3 4 6; 4 5 8; 2 4 10; 1 3 12; 4 6 15];
%!  br = br(keep, :);
%!  Y = zeros(6);
%!  for k = 1:rows(br)
%!    i = br(k, 1); j = br(k, 2); y = 1 / br(k, 3);
%!    Y([i j], [i j]) += [y -y; -y y];
%!  end
%!  Y(1, 1) += 1 / 2; Y(5, 5) += 1 / 3;
%!endfunction

%!test
%! ik = @(z) 1.1 * 110 ./ (sqrt(3) * z);
%! Z = inv(radial_ybus(true(1, 7)));
%! assert(ik(diag(Z))', [38.47 12.84 12.37 12.86 27.02 3.42], 0.005)

%!test
%! br = [1 2 8; 2 3 6; 3 4 6; 4 5 8; 2 4 10; 1 3 12; 4 6 15];
%! Z = inv(radial_ybus(true(1, 7)));
%! for k = 1:6
%!   keep = true(1, 7); keep(k) = false;
%!   Znew = zbus_outages(Z, br(k, 1), br(k, 2), br(k, 3));
%!   assert(Znew, inv(radial_ybus(keep)), 1e-12)
%! end
%! Znew = zbus_outages(Z, 4, 5, 8);
%! assert(1.1 * 110 / (sqrt(3) * Znew(4, 4)), 6.51, 0.005)   % line 4-5 out: bus 4 drops 49 %

%!test
%! Z = inv(radial_ybus(true(1, 7)));
%! [Znew, den] = zbus_outages(Z, 4, 6, 15);   % the radial line is a bridge to a source-free bus
%! assert(isempty(Znew))
%! assert(abs(den) < 1e-12)
