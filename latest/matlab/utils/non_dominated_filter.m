function nd_mask = non_dominated_filter(P)
%NON_DOMINATED_FILTER  Logical mask of non-dominated rows (minimization).
%
%   P: n-by-m objective matrix (rows = solutions). Smaller is better in every
%   column. Row i is dominated if some j is <= in all objectives and < in at
%   least one.

if isempty(P)
    nd_mask = false(0, 1);
    return;
end

n = size(P, 1);
nd_mask = true(n, 1);
for i = 1:n
    for j = 1:n
        if i ~= j && all(P(j, :) <= P(i, :)) && any(P(j, :) < P(i, :))
            nd_mask(i) = false;
            break;
        end
    end
end
end
