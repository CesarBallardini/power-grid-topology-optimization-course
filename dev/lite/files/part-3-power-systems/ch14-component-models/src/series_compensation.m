function r = series_compensation(length_km, z_per_km, y_per_km, x_c, v_kv)
  % A long line with a series capacitor, as a cascade of two-ports (Chapter 14, Exercise 8). The line is the
  % exact long-line ABCD (gamma = sqrt(z*y), Zc = sqrt(z/y)), the capacitor [1, -j*x_c; 0, 1]. Returns the
  % ABCD matrices of the bare line (r.line), the capacitor at mid-line (r.mid = half*cap*half) and at the
  % sending end (r.sending = cap*line), and for each one the equivalent pi (series B, sending shunt (D-1)/B,
  % receiving shunt (A-1)/B, in r.pi_*), the transfer limit v_kv^2/Im(B) in MW (r.p_max) and the no-load
  % receiving-end voltage 1/|A| in pu (r.v_open).
  cap = [1, -1j * x_c; 0, 1];
  half = line_abcd(length_km / 2, z_per_km, y_per_km);
  r.line = line_abcd(length_km, z_per_km, y_per_km);
  r.mid = half * cap * half;
  r.sending = cap * r.line;
  names = {'line', 'mid', 'sending'};
  for k = 1:3
    m = r.(names{k});
    r.(['pi_' names{k}]) = [m(1, 2), (m(2, 2) - 1) / m(1, 2), (m(1, 1) - 1) / m(1, 2)];
    r.p_max(k) = v_kv^2 / imag(m(1, 2));
    r.v_open(k) = 1 / abs(m(1, 1));
  end
end

function m = line_abcd(length_km, z, y)
  gl = sqrt(z * y) * length_km;
  zc = sqrt(z / y);
  m = [cosh(gl), zc * sinh(gl); sinh(gl) / zc, cosh(gl)];
end

%!test
%! % the exercise's 400 kV, 300 km line with 48 ohm of series capacitors
%! r = series_compensation(300, 0.03 + 0.32j, 3.6e-6j, 48, 400);
%! assert(r.line(1, 2), 8.69 + 94.36j, 0.005)
%! assert(r.mid(1, 1), r.mid(2, 2), 1e-12)
%! assert(r.mid(1, 2), 8.81 + 47.60j, 0.005)
%! assert(r.sending(1, 1), 0.9996 + 0.0049j, 1e-4)
%! assert(r.sending(2, 2), 0.9486 + 0.0048j, 1e-4)
%! assert(det(r.mid), 1, 1e-14)
%! assert(det(r.sending), 1, 1e-14)
%!test
%! r = series_compensation(300, 0.03 + 0.32j, 3.6e-6j, 48, 400);
%! assert(r.pi_mid(2), r.pi_mid(3), 1e-12)
%! assert(1e3 * r.pi_sending(2:3), [-0.091 + 1.036j, 0.095 + 0.026j], 1e-3)
%! assert(round(r.p_max), [1696, 3362, 3277])
%! assert(r.v_open, [1.054, 1.027, 1.000], 5e-4)
