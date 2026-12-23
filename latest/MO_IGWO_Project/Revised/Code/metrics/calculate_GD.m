function gd = calculate_GD(F_norm, ref_norm)
%CALCULATE_GD  Generational distance (Euclidean, minimization).
if isempty(F_norm) || isempty(ref_norm), gd = inf; return; end
d = 0.0;
for i = 1:size(F_norm, 1)
    d = d + min(sqrt(sum((ref_norm - F_norm(i, :)).^2, 2)));
end
gd = d / size(F_norm, 1);
end
