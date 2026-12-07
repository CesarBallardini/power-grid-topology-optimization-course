function [ik3, ik1, z1, z0] = zero_sequence(state)
  % Three-phase and single line-to-ground I''k (kA) at bus 2 of Chapter 20, Exercise 8, and |Z1|, |Z0| (ohm).
  % state: 'out' (transformer out of service), 'YNd' or 'YNyn' (LV neutral ungrounded).
  un = 220; c = 1.1;
  z1 = 1j * c * un^2 / 10000 + 60 * 0.4j;   % external grid S''kQ = 10 GVA plus 60 km of line
  z0 = 8j + 60 * 1.2j;                       % external grid Z0 plus the line's Z0
  if strcmp(state, 'YNd')
    zt = 1j * 0.12 * un^2 / 250;             % leakage reactance at 220 kV, a path to ground through the delta
    z0 = z0 * zt / (z0 + zt);
  end
  e = c * un / sqrt(3);
  ik3 = abs(e / z1);
  ik1 = abs(3 * e / (2 * z1 + z0));
  z1 = abs(z1); z0 = abs(z0);
end

%!test
%! [ik3, ik1, z1, z0] = zero_sequence('out');
%! assert([z1 z0], [29.324 80], 1e-3)
%! assert([ik3 ik1], [4.765 3.023], 1e-3)

%!test
%! [ik3, ik1, z1, z0] = zero_sequence('YNd');
%! assert(z0, 18.00, 0.005)
%! assert(ik3, 4.765, 1e-3)
%! assert(ik1, 5.47, 0.005)
%! assert(ik1 / ik3, 1.15, 0.005)

%!test
%! [~, ik1] = zero_sequence('YNyn');
%! [~, ik1_out] = zero_sequence('out');
%! assert(ik1, ik1_out)
