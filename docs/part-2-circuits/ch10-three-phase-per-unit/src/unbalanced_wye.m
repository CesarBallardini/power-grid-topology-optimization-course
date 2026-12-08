function r = unbalanced_wye(z_abc, v_ll, neutral)
  % An unbalanced Y load on a balanced positive-sequence source of v_ll volts line to line (Chapter 10,
  % Exercise 8). Without neutral (neutral = false) the star point floats at V_N = sum(V .* Y) / sum(Y);
  % with it, V_N = 0. Returns the star point, line currents, voltages across the load, total complex power,
  % neutral current and the sequence components I_012 = A \ I_abc.
  a = exp(2i * pi / 3);
  v_abc = v_ll / sqrt(3) * [1; a^2; a];
  y = 1 ./ z_abc(:);
  if neutral
    r.v_n = 0;
  else
    r.v_n = sum(v_abc .* y) / sum(y);
  end
  r.v_load = v_abc - r.v_n;
  r.i_abc = r.v_load .* y;
  r.s_va = sum(r.v_load .* conj(r.i_abc));
  r.i_neutral = sum(r.i_abc);
  A = [1 1 1; 1 a^2 a; 1 a a^2];
  r.i_012 = A \ r.i_abc;
end

%!test
%! z = [20 20 40] * exp(1i * deg2rad(36.87));
%! r = unbalanced_wye(z, 400, false);
%! assert(abs(r.v_n), 46.19, 5e-3)
%! assert(rad2deg(angle(r.v_n)), -60.0, 5e-3)
%! assert(abs(r.i_abc), [10.58; 10.58; 6.93], 5e-3)
%! assert(rad2deg(angle(r.i_abc)), [-25.98; -167.76; 83.13], 5e-3)
%! assert(abs(r.v_load), [211.7; 211.7; 277.1], 0.05)
%! assert([real(r.s_va), imag(r.s_va)] / 1e3, [5.12 3.84], 5e-3)
%! assert(abs(r.i_012), [0; 9.24; 2.31], 5e-3)
%!test
%! z = [20 20 40] * exp(1i * deg2rad(36.87));
%! r = unbalanced_wye(z, 400, true);
%! assert(abs(r.i_abc), [11.55; 11.55; 5.77], 5e-3)
%! assert(abs(r.i_neutral), 5.77, 5e-3)
%! assert([real(r.s_va), imag(r.s_va)] / 1e3, [5.33 4.00], 5e-3)
