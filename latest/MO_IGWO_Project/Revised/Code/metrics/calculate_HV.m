function hv = calculate_HV(F_norm, ref)
%CALCULATE_HV  Exact 2D hypervolume (minimization) in normalized [0,1]^2.
if nargin < 2 || isempty(ref), ref = [1.05, 1.05]; end
if isempty(F_norm), hv = 0.0; return; end
F = pareto_nd_2d(F_norm);
F = F(F(:, 1) <= ref(1) & F(:, 2) <= ref(2), :);
if isempty(F), hv = 0.0; return; end
hv = 0.0;
prev2 = ref(2);
for i = size(F, 1):-1:1
    hv = hv + max(0.0, ref(1) - F(i, 1)) * max(0.0, prev2 - F(i, 2));
    prev2 = F(i, 2);
end
end
