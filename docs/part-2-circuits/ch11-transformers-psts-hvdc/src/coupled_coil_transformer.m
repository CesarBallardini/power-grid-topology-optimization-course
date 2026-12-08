function [k, tee, x_sc, i0, mesh, series] = coupled_coil_transformer(v1, l1, l2, m, a, z_load, f_hz)
  % A transformer as two lossless coupled coils (Chapter 11, Exercise 9). k = M / sqrt(L1 L2);
  % tee = [L1 - aM, a^2 L2 - aM, aM] in henries, referred to side 1; x_sc = w (L1 - M^2 / L2), the
  % reactance seen from side 1 with side 2 short-circuited; i0 = V1 / (w L1), the no-load current;
  % mesh = [I1 I2 V2] from V1 = jwL1 I1 - jwM I2, 0 = -jwM I1 + (jwL2 + Z) I2, V2 = Z I2;
  % series = [I1 V2] of a model that keeps only x_sc in front of an ideal ratio a.
  w = 2 * pi * f_hz;
  k = m / sqrt(l1 * l2);
  tee = [l1 - a * m, a^2 * l2 - a * m, a * m];
  x_sc = w * (l1 - m^2 / l2);
  i0 = v1 / (w * l1);
  currents = [1j * w * l1, -1j * w * m; -1j * w * m, 1j * w * l2 + z_load] \ [v1; 0];
  mesh = [currents.', z_load * currents(2)];
  i1 = v1 / (1j * x_sc + a^2 * z_load);
  series = [i1, (v1 - 1j * x_sc * i1) / a];
end

%!test
%! [k, tee, x_sc, i0, mesh, series] = coupled_coil_transformer(10e3, 320, 0.512, 12.797, 25, 1.6, 50);
%! assert(k, 0.99977, 5e-6)
%! assert(tee, [0.075 0.075 319.925], 1e-9)
%! assert(x_sc, 47.12, 5e-3)
%! assert(x_sc / 1000, 0.0471, 5e-5)                 % pu on Zbase = 1000 ohm
%! assert(i0, 0.0995, 5e-5)
%! assert(abs(mesh), [9.989 249.66 399.46], [5e-4 5e-3 5e-3])
%! assert(angle(mesh(1)) * 180 / pi, -3.27, 5e-3)
%! assert(abs(series), [9.989 399.56], [5e-4 5e-3])
%! assert(angle(series(1)) * 180 / pi, -2.70, 5e-3)
