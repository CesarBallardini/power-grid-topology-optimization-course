function [d, rms_pu] = coupler_voltage(V1, V2, f_hz, samples)
  % Voltage across an open bus coupler between two busbar halves at the phasors V1 and V2 (pu, RMS)
  % (Chapter 1, Exercise 6): d = V1 - V2, and the RMS of v1(t) - v2(t) sampled over one period, where
  % v(t) = sqrt(2) |V| cos(2 pi f t + angle(V)).
  if nargin < 3, f_hz = 50; end
  if nargin < 4, samples = 1000; end
  d = V1 - V2;
  t = (0:samples - 1) / (samples * f_hz);
  w = 2 * pi * f_hz;
  v1 = sqrt(2) * abs(V1) * cos(w * t + angle(V1));
  v2 = sqrt(2) * abs(V2) * cos(w * t + angle(V2));
  rms_pu = sqrt(mean((v1 - v2) .^ 2));
end

%!test
%! base_kv = 400 / sqrt(3);
%! [d, rms_pu] = coupler_voltage(1.02, 0.97 * exp(-1i * 18 * pi / 180));
%! assert(abs(d), 0.3152, 5e-5)
%! assert(angle(d) * 180 / pi, 72.0, 0.05)
%! assert(abs(d) * base_kv, 72.8, 0.05)
%! assert(rms_pu, abs(d), 1e-12)   % the sampled waveform has the phasor's RMS
%!test
%! dtheta = [10 20 30 60];
%! gap = arrayfun(@(a) abs(coupler_voltage(1, exp(-1i * a * pi / 180))), dtheta);
%! assert(gap, 2 * sin(dtheta * pi / 360), 1e-12)   % |V1 - V2| = 2 sin(dtheta / 2)
%! assert(gap, [0.1743 0.3473 0.5176 1.0000], 5e-5)
%! assert(dtheta * pi / 180, [0.1745 0.3491 0.5236 1.0472], 5e-5)   % small-angle value, always larger
%!test
%! gap = abs(coupler_voltage(1, exp(-1i * 20 * pi / 180)));   % ToOp's 20 degree limit
%! assert([gap * 400 / sqrt(3), gap * 400], [80.2, 138.9], 0.05)
