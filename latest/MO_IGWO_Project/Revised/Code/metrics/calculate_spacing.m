function sp = calculate_spacing(F_norm)
%CALCULATE_SPACING  Schott's spacing metric (L1 nearest-neighbor std).
n = size(F_norm, 1);
if n < 2, sp = 0.0; return; end
d = zeros(n, 1);
for i = 1:n
    dist = sum(abs(F_norm - F_norm(i, :)), 2);
    dist(i) = inf;
    d(i) = min(dist);
end
sp = sqrt(mean((d - mean(d)).^2));
end
