function [series, shunt] = trafo_test_data(vk_pct, psc_kw, i0_pct, poc_kw, sn_mva, v_kv, base_mva)
  % Equivalent circuit of a transformer from its short-circuit test (voltage vk_pct in % of rated, input
  % psc_kw) and open-circuit test (current i0_pct in % of rated, input poc_kw), rating sn_mva (Chapter 11,
  % Exercise 7). Rows of series = [r x]: pu on the rating, ohms at v_kv, pu on base_mva. Rows of
  % shunt = [g b]: pu on the rating, siemens at v_kv, pu on base_mva; b is the magnitude of the inductive
  % magnetizing susceptance.
  r = psc_kw / (1000 * sn_mva);
  x = sqrt((vk_pct / 100)^2 - r^2);
  g = poc_kw / (1000 * sn_mva);
  b = sqrt((i0_pct / 100)^2 - g^2);
  zbase = v_kv^2 / sn_mva;
  series = [r x; [r x] * zbase; [r x] * base_mva / sn_mva];
  shunt = [g b; [g b] / zbase; [g b] * sn_mva / base_mva];
end

%!test
%! [series, shunt] = trafo_test_data(11.5, 600, 0.25, 120, 250, 220, 100);
%! assert(series(1, :), [0.0024 0.11497], 5e-6)
%! assert(series(2, :), [0.465 22.259], 5e-4)
%! assert(series(3, :), [0.00096 0.04599], 5e-6)
%! assert(shunt(1, :), [0.00048 0.00245], 5e-6)
%! assert(shunt(2, :) * 1e6, [2.479 12.673], 5e-4)   % microsiemens
%! assert(shunt(3, :), [0.0012 0.00613], 5e-6)
%! assert(hypot(series(1, 1), series(1, 2)), 0.115, 1e-12)   % |z| is the short-circuit voltage
%! assert(100 * series(1, 1) / series(1, 2), 2.09, 5e-3)     % r/x in percent
