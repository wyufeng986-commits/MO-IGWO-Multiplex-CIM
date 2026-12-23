function gdp = calculate_GDplus(F_norm, ref_norm)
%CALCULATE_GDPLUS  Modified generational distance GD+ (minimization).
if isempty(F_norm) || isempty(ref_norm), gdp = inf; return; end
d = 0.0;
for i = 1:size(F_norm, 1)
    dp = max(F_norm(i, :) - ref_norm, 0.0);
    d = d + min(sqrt(sum(dp.^2, 2)));
end
gdp = d / size(F_norm, 1);
end
