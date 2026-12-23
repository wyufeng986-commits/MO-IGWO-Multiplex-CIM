function [Fnd, idxKeep] = pareto_nd_2d(C)
%PARETO_ND_2D  Exact 2D non-dominated filter (minimization), sorted by col 2 asc.
if isempty(C)
    Fnd = zeros(0, 2);
    idxKeep = zeros(0, 1);
    return;
end
[~, ord] = sortrows(C, [2, 1]);
Cs = C(ord, :);
keep = false(size(Cs, 1), 1);
best1 = inf;
for i = 1:size(Cs, 1)
    if Cs(i, 1) < best1 - 1e-12
        keep(i) = true;
        best1 = Cs(i, 1);
    end
end
Fnd = Cs(keep, :);
idxKeep = ord(keep);
end
