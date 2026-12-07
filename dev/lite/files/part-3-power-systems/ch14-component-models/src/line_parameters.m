function p = line_parameters(n, spacing_m)
  % Per-kilometre reactance and capacitance, surge impedance and surge impedance loading of a 380 kV, 50 Hz
  % line with its phases in a horizontal row 10 m apart, fully transposed, and n sub-conductors of 30.6 mm per
  % phase at the corners of a regular polygon of side spacing_m (Chapter 14). Returns a struct with the
  % geometric mean distance and radii (m), x (ohm/km), c (nF/km), zc (ohm) and sil (MW).
  f = 50;  v_kv = 380;  d = 10;  r = 30.6e-3 / 2;
  eps0 = 8.8541878128e-12;
  p.gmd = (d * d * 2 * d)^(1 / 3);
  p.gmr_l = bundle_gmr(exp(-0.25) * r, n, spacing_m);
  p.gmr_c = bundle_gmr(r, n, spacing_m);
  l = 1e3 * 2e-7 * log(p.gmd / p.gmr_l);           % H/km
  c = 1e3 * 2 * pi * eps0 / log(p.gmd / p.gmr_c);  % F/km
  p.x = 2 * pi * f * l;
  p.c = 1e9 * c;
  p.zc = sqrt(l / c);
  p.sil = v_kv^2 / p.zc;
end

function g = bundle_gmr(rho, n, spacing_m)
  if n == 1
    g = rho;
  else
    radius = spacing_m / (2 * sin(pi / n));
    g = (n * rho * radius^(n - 1))^(1 / n);
  end
end

%!test
%! p1 = line_parameters(1, 0);  p2 = line_parameters(2, 0.4);  p4 = line_parameters(4, 0.4);
%! assert(p1.gmd, 12.60, 5e-3)
%! assert([p1.x p2.x p4.x], [0.4375 0.3271 0.2665], 5e-5)
%! assert([p1.c p2.c p4.c], [8.29 10.95 13.31], 5e-3)
%! assert([p1.zc p2.zc p4.zc], [410 308 252], 0.5)
%! assert([p1.sil p2.sil p4.sil], [352 468 572], 0.5)
