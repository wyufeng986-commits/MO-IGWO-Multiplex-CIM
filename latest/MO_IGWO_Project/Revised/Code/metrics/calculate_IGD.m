function igd = calculate_IGD(F_norm, ref_norm)
%CALCULATE_IGD  Inverted generational distance (Euclidean, minimization).
if isempty(F_norm) || isempty(ref_norm), igd = inf; return; end
d = 0.0;
for i = 1:size(ref_norm, 1)
    d = d + min(sqrt(sum((F_norm - ref_norm(i, :)).^2, 2)));
end
igd = d / size(ref_norm, 1);
end
