function igdp = calculate_IGDplus(F_norm, ref_norm)
%CALCULATE_IGDPLUS  Weakly Pareto-compliant IGD+ (Ishibuchi et al., 2015).
if isempty(F_norm) || isempty(ref_norm), igdp = inf; return; end
d = 0.0;
for i = 1:size(ref_norm, 1)
    dp = max(F_norm - ref_norm(i, :), 0.0);
    d = d + min(sqrt(sum(dp.^2, 2)));
end
igdp = d / size(ref_norm, 1);
end
