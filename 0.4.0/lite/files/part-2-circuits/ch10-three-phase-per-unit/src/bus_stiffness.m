function r = bus_stiffness(s_sc_mva)
  % A 110 kV bus behind a grid of short-circuit power s_sc_mva (MVA) and X/R = 8 at 1.0 pu, on 100 MVA
  % (Chapter 10, Exercise 7): the Thevenin impedance, the bus voltage with 80 MW + 40 Mvar of constant-power
  % load, and with a 40 Mvar capacitor bank added as a constant susceptance. Fixed-point iteration of
  % V = 1 - z_th * (conj(S / V) + 1i * b * V).
  s_base = 100;
  v_kv = 110;
  z_abs = s_base / s_sc_mva;
  rr = z_abs / sqrt(1 + 8^2);
  r.z_th = rr + 8i * rr;
  r.z_th_ohm = r.z_th * v_kv^2 / s_base;
  s_load = (80 + 40i) / s_base;
  b = 40 / s_base;
  r.v_load = solve_bus(r.z_th, s_load, 0);
  r.v_bank = solve_bus(r.z_th, s_load, b);
  r.drop = 1 - abs(r.v_load);
  r.drop_approx = real(r.z_th) * real(s_load) + imag(r.z_th) * imag(s_load);
  r.bank_mvar = b * abs(r.v_bank)^2 * s_base;
  r.rise = abs(r.v_bank) - abs(r.v_load);
  % capacitance per phase of the bank, in microfarad, connected in Y and in delta
  c_y = 40e6 / (2 * pi * 50 * (v_kv * 1e3)^2);
  r.c_uf = 1e6 * [c_y, c_y / 3];
end

function v = solve_bus(z_th, s_load, b)
  v = 1;
  for k = 1:200
    v_new = 1 - z_th * (conj(s_load / v) + 1i * b * v);
    if abs(v_new - v) < 1e-12
      v = v_new;
      return
    end
    v = v_new;
  end
  error('bus_stiffness: the fixed-point iteration did not converge');
end

%!test
%! r = bus_stiffness(2500);
%! assert([real(r.z_th), imag(r.z_th)], [0.00496 0.03969], 5e-6)
%! assert([real(r.z_th_ohm), imag(r.z_th_ohm)], [0.600 4.803], 5e-4)
%! assert(abs(r.v_load), 0.9793, 5e-5)
%! assert(rad2deg(angle(r.v_load)), -1.74, 5e-3)
%! assert([r.drop, r.drop_approx], [0.0207 0.0198], 5e-5)
%! assert(r.c_uf, [10.52 3.51], 5e-3)
%! assert(abs(r.v_bank), 0.9954, 5e-5)
%! assert(r.bank_mvar, 39.63, 5e-3)
%! assert(r.rise, 0.0161, 5e-5)
%!test
%! r = bus_stiffness(500);
%! assert([real(r.z_th_ohm), imag(r.z_th_ohm)], [3.00 24.01], 5e-3)
%! assert(abs(r.v_load), 0.8714, 5e-5)
%! assert(rad2deg(angle(r.v_load)), -9.83, 5e-3)
%! assert(abs(r.v_bank), 0.9590, 5e-5)
%! assert(r.bank_mvar, 36.79, 5e-3)
%! assert(r.rise, 0.088, 5e-4)
