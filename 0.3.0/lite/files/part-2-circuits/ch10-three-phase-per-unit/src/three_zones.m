function r = three_zones()
  % Per unit across three voltage zones (Chapter 10, Exercise 6): a 20 kV generator, a 600 MVA 20/400 kV
  % step-up transformer (x = 0.14 pu), a 120 km line (0.03 + j0.3 ohm/km), a 300 MVA 380/110 kV transformer
  % (x = 0.12 pu) and 200 MW at power factor 0.9 lagging held at 110 kV. System base 100 MVA, 380 kV in the
  % line zone. Returns the zone bases, the series elements in pu, the currents in A, the generator voltage
  % and the generator's complex power.
  s_base = 100;
  v_line = 380;
  r.bases_kv = [v_line * 20 / 400, v_line, v_line * 110 / 380];     % generator, line, load zones
  % each transformer's x moves from its own (rating, high-voltage nameplate) base to the system base
  r.x_t1 = 0.14 * (400 / v_line)^2 * s_base / 600;
  r.z_line = (0.03 + 0.3i) * 120 / (v_line^2 / s_base);
  r.x_t2 = 0.12 * (380 / v_line)^2 * s_base / 300;
  q_load = 200 * tan(acos(0.9));
  v_load = 1;
  i_pu = conj((200 + 1i * q_load) / s_base / v_load);                % one current through all zones
  r.i_a = abs(i_pu) * 1e3 * s_base ./ (sqrt(3) * r.bases_kv);
  r.v_gen_pu = v_load + i_pu * (1i * r.x_t1 + r.z_line + 1i * r.x_t2);
  r.v_gen_kv = abs(r.v_gen_pu) * r.bases_kv(1);
  r.angle_deg = rad2deg(angle(r.v_gen_pu) - angle(v_load));
  r.s_gen_mva = r.v_gen_pu * conj(i_pu) * s_base;
end

%!test
%! r = three_zones();
%! assert(r.bases_kv, [19 380 110], 1e-12)
%! assert([r.x_t1, real(r.z_line), imag(r.z_line), r.x_t2], [0.0259 0.0025 0.0249 0.0400], 5e-5)
%! assert(r.i_a, [6752.6 337.6 1166.4], 0.05)
%! assert(abs(r.v_gen_pu), 1.1075, 5e-5)
%! assert(r.v_gen_kv, 21.043, 5e-4)
%! assert(r.angle_deg, 9.31, 5e-3)
%! assert([real(r.s_gen_mva), imag(r.s_gen_mva)], [201.23 141.70], 5e-3)
%!test
%! % pandapower's view of the step-up transformer: tau = 400/380 at the 380 kV side and x on its own rating
%! % moved for power only; referred through the tap it is the same reactance
%! r = three_zones();
%! tau = 400 / 380;
%! assert(tau^2 * 0.14 * 100 / 600, r.x_t1, 1e-12)
