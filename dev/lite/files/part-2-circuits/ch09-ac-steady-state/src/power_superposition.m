function [IL, I1] = power_superposition(E1, E2, Z1, Z2, ZL)
  % Two sources E1 behind Z1 and E2 behind Z2 feeding a common node loaded by ZL (Chapter 9,
  % Exercise 8). Returns the load current V / ZL and the current (E1 - V) / Z1 out of source 1,
  % with the node voltage V from Millman's theorem. A source set to zero is a short circuit.
  V = (E1 / Z1 + E2 / Z2) / (1 / Z1 + 1 / Z2 + 1 / ZL);
  IL = V / ZL;
  I1 = (E1 - V) / Z1;
end

%!test
%! E1 = 230; E2 = 225 * exp(-1i * pi / 18); Z1 = 0.5 + 2i; Z2 = 0.8 + 2.5i; ZL = 10 + 4i; R = real(ZL);
%! [Ia, I1a] = power_superposition(E1, 0, Z1, Z2, ZL);
%! [Ib, I1b] = power_superposition(0, E2, Z1, Z2, ZL);
%! [I, I1] = power_superposition(E1, E2, Z1, Z2, ZL);
%! assert(I, Ia + Ib, 1e-12)                              % currents superpose
%! assert([abs(I), angle(I) * 180 / pi], [19.773, -30.74], 5e-3)
%! assert(R * [abs(Ia)^2, abs(Ib)^2, abs(I)^2], [1254.0, 740.3, 3909.7], 0.05)
%! assert(2 * real(Ia * conj(Ib)) * R, 1915.4, 0.05)      % the cross term powers lack
%! assert([abs(I1a), abs(I1b), abs(I1)], [53.78, 44.95, 18.65], 5e-3)
%!test
%! E1 = 230; E2 = 225 * exp(-1i * pi / 18); R = 10;
%! [Ia, ~] = power_superposition(E1, 0, 0.5 + 2i, 0.8 + 2.5i, 10 + 4i);
%! [Ib, ~] = power_superposition(0, E2, 0.5 + 6i, 0.8 + 7.5i, 10 + 12i);    % E2 at 150 Hz
%! assert(R * abs(Ib)^2, 292.2, 0.05)
%! t = (0:19999) / (20000 * 50);
%! w = 2 * pi * 50;
%! i = sqrt(2) * (abs(Ia) * cos(w * t + angle(Ia)) + abs(Ib) * cos(3 * w * t + angle(Ib)));
%! assert(mean(R * i.^2), R * (abs(Ia)^2 + abs(Ib)^2), 1e-6)
