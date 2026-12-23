function Fn = normalize_objectives(F_min, N, C_min, C_max)
%NORMALIZE_OBJECTIVES  Fixed theoretical normalization to [0, 1]^2.
%   F_min is m x 2 in minimization space: [-sigma_P, g_2].
%   f1_tilde = 1 - sigma_P / N = 1 + F_min(:,1) / N
%   f2_tilde = (g_2 - C_min) / (C_max - C_min)  (0 if degenerate)

if isempty(F_min)
    Fn = zeros(0, 2);
    return;
end
f1 = 1.0 + double(F_min(:, 1)) / double(N);
if C_max > C_min
    f2 = (double(F_min(:, 2)) - double(C_min)) / double(C_max - C_min);
else
    f2 = zeros(size(F_min, 1), 1);
end
tol = 1e-7;
if any(f1 < -tol) || any(f1 > 1 + tol) || any(f2 < -tol) || any(f2 > 1 + tol)
    error('normalize_objectives:OutOfBounds', ...
        'Normalized objective outside [0,1]: f1=[%.6f,%.6f], f2=[%.6f,%.6f]', ...
        min(f1), max(f1), min(f2), max(f2));
end
Fn = [min(max(f1, 0.0), 1.0), min(max(f2, 0.0), 1.0)];
end
