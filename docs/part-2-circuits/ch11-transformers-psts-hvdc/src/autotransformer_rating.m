function [s_auto, currents, split, x_auto, flows, total] = autotransformer_rating(s_2w, v_s, v_c, x_2w, x_other_pu100, rating_other, p_total, base_mva)
  % The windings of a v_s/v_c kV transformer rated s_2w MVA, x_2w pu on its rating, reconnected as a
  % (v_s + v_c)/v_c kV autotransformer (Chapter 11, Exercise 10). s_auto = s_2w (v_s + v_c) / v_s;
  % currents = [high terminal, low terminal, common winding] in A; split = [conduction, induction] in MVA;
  % x_auto = [ohms from the high side, pu on s_auto, pu on base_mva]. In parallel with a unit of
  % x_other_pu100 (pu on base_mva) and rating_other MVA, flows = DC share of p_total MW and total = the
  % total at which the first of the two reaches its rating.
  v_h = v_s + v_c;
  s_auto = s_2w * v_h / v_s;
  i_h = s_auto * 1e3 / (sqrt(3) * v_h);
  i_l = s_auto * 1e3 / (sqrt(3) * v_c);
  currents = [i_h, i_l, i_l - i_h];
  split = [s_auto * v_c / v_h, s_auto * (1 - v_c / v_h)];
  x_ohm = x_2w * v_s^2 / s_2w;
  x_pu = x_ohm / (v_h^2 / s_auto);
  x_auto = [x_ohm, x_pu, x_pu * base_mva / s_auto];
  b = 1 ./ [x_auto(3), x_other_pu100];
  share = b / sum(b);
  flows = p_total * share;
  total = min([s_auto, rating_other] ./ share);
end

%!test
%! [s, currents, split, x_auto, flows, total] = autotransformer_rating(225, 180, 220, 0.12, 0.024, 500, 600, 100);
%! assert(s, 500, 1e-9)
%! assert(currents, [721.7 1312.2 590.5], 0.05)
%! assert(split, [275 225], 1e-9)
%! assert(x_auto, [17.28 0.054 0.0108], 1e-9)
%! assert(x_auto(2), 0.12 * (1 - 220 / 400), 1e-12)
%! assert(flows, [413.8 186.2], 0.05)
%! assert(total, 725, 1e-9)
