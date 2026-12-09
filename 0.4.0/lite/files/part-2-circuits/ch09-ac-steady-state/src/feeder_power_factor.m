function [Q, I, Sloss, Vs, Ss, drop, drop_approx] = feeder_power_factor(P, pf, Vr, Z)
  % Single-phase feeder of impedance Z feeding a load P at power factor pf (lagging, a vector is
  % allowed) whose voltage Vr is held at angle zero (Chapter 9, Exercise 7). Returns the load's Q,
  % the current magnitude, the feeder losses |I|^2 Z, the sending-end voltage magnitude and complex
  % power, the magnitude drop |Vs| - Vr and its approximation (R P + X Q) / Vr.
  Q = P * tan(acos(pf));
  Ic = conj((P + 1i * Q) / Vr);
  I = abs(Ic);
  Sloss = I.^2 * Z;
  Vs_ph = Vr + Z * Ic;
  Vs = abs(Vs_ph);
  Ss = Vs_ph .* conj(Ic);
  drop = Vs - Vr;
  drop_approx = (real(Z) * P + imag(Z) * Q) / Vr;
end

%!test
%! pf = [0.70 0.85 0.95 1.0];
%! [Q, I, Sloss, Vs, Ss, drop, drop_approx] = feeder_power_factor(1.2e6, pf, 11e3, 1.5 + 3i);
%! assert(Q / 1e3, [1224.2 743.7 394.4 0], 0.05)
%! assert(I, [155.84 128.34 114.83 109.09], 5e-3)
%! assert(real(Sloss) / 1e3, [36.43 24.71 19.78 17.85], 5e-3)
%! assert(imag(Sloss) / 1e3, [72.86 49.42 39.56 35.70], 5e-3)
%! assert(Vs, [11498.6 11368.7 11274.5 11168.4], 0.05)
%! assert(drop_approx, [497.5 366.5 271.2 163.6], 0.05)
%! assert(Ss, 1.2e6 + 1i * Q + Sloss, 1e-6)           % complex power is conserved along the feeder
%! assert(Ss(1) / 1e3, 1236.4 + 1297.1i, 0.06)
%! assert(real(Sloss) / real(Sloss(end)), 1 ./ pf.^2, 1e-12)
%!test
%! Qc = 1.2e6 * (tan(acos(0.70)) - tan(acos(0.95)));    % capacitor at the load end, 0.70 -> 0.95
%! C = Qc / (2 * pi * 50 * 11e3^2);
%! assert(Qc / 1e3, 829.8, 0.05)
%! assert(C * 1e6, 21.8, 0.05)
