function r = corridor_limits(len_km, p_mw, n_lines)
  % Transfer limits of n_lines identical, lossless 400 kV lines of len_km in parallel, by heat and by angle
  % (Chapter 19, Exercise 11): x = 0.2665 ohm/km, c = 13.3 nF/km at 50 Hz, 2.5 kA per line, criterion
  % Vs = 1.0 pu, Vr = 0.95 pu and at most 35 degrees across the corridor. X' = Zc sin(beta len) is the series
  % reactance of the exact pi equivalent. p_mw is a schedule checked with one line out; r.crossover_km is
  % the length below which heat, not angle, limits each line.
  if nargin < 1, len_km = 300; end
  if nargin < 2, p_mw = 2800; end
  if nargin < 3, n_lines = 3; end
  x = 0.2665; b = 2 * pi * 50 * 13.3e-9;          % ohm/km and S/km
  v = 400; vs = 1.0; vr = 0.95; dmax = 35;         % kV, pu, pu, degrees
  r.zc = sqrt(x / b);                              % surge impedance, ohm
  r.beta = sqrt(x * b);                            % phase constant, rad/km
  r.xeq = r.zc * sin(r.beta * len_km);             % ohm
  r.heat = sqrt(3) * v * 2.5;                      % MW per line at unity power factor and rated voltage
  r.angle = vs * vr * v^2 * sind(dmax) / r.xeq;    % MW per line at dmax
  r.n0 = n_lines * [r.heat r.angle];               % corridor capability [heat angle], all lines in
  r.n1 = (n_lines - 1) * [r.heat r.angle];         % one line out
  r.per_line = p_mw / (n_lines - 1);               % MW on each remaining line after one outage
  r.loading = r.per_line / r.heat;                 % what a thermal-only DC N-1 check sees
  r.delta = asind(r.per_line * r.xeq / (vs * vr * v^2));   % degrees across the corridor, one line out
  xstar = vs * vr * v^2 * sind(dmax) / r.heat;     % X' at which both limits meet
  r.crossover_km = asin(xstar / r.zc) / r.beta;
end

%!test
%! r = corridor_limits();
%! assert([r.zc r.xeq], [252.6 78.6], 0.05)
%! assert(r.beta * 300, 0.3166, 5e-5)
%! assert([r.heat r.angle], [1732 1109], 0.5)
%! assert(r.n0, [5196 3327], 0.5)
%! assert(r.n1, [3464 2218], 0.5)
%! assert(r.per_line, 1400, 1e-9)
%! assert(100 * r.loading, 80.8, 0.05)      % the DC check passes
%! assert(r.delta, 46.4, 0.05)              % the angle criterion fails
%! assert(r.crossover_km, 190.1, 0.05)

%!test
%! r = corridor_limits(150);
%! assert(r.delta, 21.5, 0.05)
%! assert(r.angle > r.heat)                 % below the crossover, heat is the binding limit
