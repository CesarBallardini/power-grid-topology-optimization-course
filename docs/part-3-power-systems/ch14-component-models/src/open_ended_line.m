function r = open_ended_line(length_km, x_ohm_per_km, c_nf_per_km, v_kv)
  % A lossless line or cable energized at v_kv from one end and open at the other (Chapter 14). With
  % beta*l = sqrt(x*b)*l and Zc = sqrt(x/b): open-end voltage 1/cos(beta*l) pu, reactive power delivered into
  % the source v_kv^2 * tan(beta*l)/Zc (Mvar), and the shunt reactor at the open end that brings its voltage
  % back to v_kv, X = Zc/tan(beta*l/2) (ohm), q_reactor = v_kv^2/X (Mvar).
  b = 2 * pi * 50 * 1e-9 * c_nf_per_km;
  bl = sqrt(x_ohm_per_km * b) * length_km;
  zc = sqrt(x_ohm_per_km / b);
  r.beta_l_deg = rad2deg(bl);
  r.zc = zc;
  r.v_open = 1 / cos(bl);
  r.q_charging = v_kv^2 * tan(bl) / zc;
  r.x_reactor = zc / tan(bl / 2);
  r.q_reactor = v_kv^2 / r.x_reactor;
  % check: with the reactor, V_S / V_R = cos(bl) + Zc sin(bl) / X
  r.v_open_with_reactor = 1 / abs(cos(bl) + zc * sin(bl) / r.x_reactor);
end

%!test
%! % the 4-bundle line of line_parameters.m, 200 km at 400 kV
%! p = line_parameters(4, 0.4);
%! r = open_ended_line(200, p.x, p.c, 400);
%! assert(r.v_open, 1.0227, 5e-5)
%! assert(r.q_charging, 135.8, 0.05)
%! assert(r.x_reactor, 2382, 0.5)
%! assert(r.q_reactor, 67.2, 0.05)
%! assert(r.v_open_with_reactor, 1, 1e-12)
%!test
%! % the 40 km cable
%! r = open_ended_line(40, 0.12, 200, 400);
%! assert(r.v_open, 1.0061, 5e-5)
%! assert(r.q_charging, 403.7, 0.05)
%! assert(r.q_reactor, 201.3, 0.05)
