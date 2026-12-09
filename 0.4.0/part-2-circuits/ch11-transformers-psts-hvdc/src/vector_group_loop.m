function [dc, current, s1, s2, vlv] = vector_group_loop(shift_deg, x1, x2)
  % Two transformers in parallel between the same buses, the second with a phase shift of shift_deg degrees
  % (Chapter 11, Exercise 8). 1 pu on the high-voltage side, nothing on the low-voltage side. dc is the DC
  % estimate alpha / (x1 + x2); current the circulating current; s1, s2 the complex power entering each unit on
  % its high-voltage side (pu); vlv the low-voltage bus voltage.
  alpha = shift_deg * pi / 180;
  dc = alpha / (x1 + x2);
  e0 = 1;
  e1 = exp(-1i * alpha);
  vlv = (e0 / x1 + e1 / x2) / (1 / x1 + 1 / x2);
  i0 = (e0 - vlv) / (1i * x1);
  i1 = (e1 - vlv) / (1i * x2);
  current = abs(i0);
  s1 = e0 * conj(i0);
  s2 = e1 * conj(i1);
end

%!test
%! [dc, current, s1, s2, vlv] = vector_group_loop(30, 0.12, 0.12);
%! assert(dc, 2.18, 5e-3)
%! assert(current, 2.157, 5e-4)
%! assert(current, abs(1 - exp(1i * pi / 6)) / 0.24, 1e-12)
%! assert([real(s1) real(s2)], [208.3 -208.3] / 100, 5e-4)   % MW / 100 MVA
%! assert([imag(s1) imag(s2)], [55.8 55.8] / 100, 5e-4)
%! assert(abs(vlv), cos(pi / 12), 1e-12)

%!test
%! [dc, current, s1] = vector_group_loop(150, 0.12, 0.12);
%! assert(dc, 10.9, 0.05)
%! assert(current, 8.049, 5e-4)
%! assert(real(s1), sin(5 * pi / 6) / 0.24, 1e-12)   % the same active power as at 30 degrees
