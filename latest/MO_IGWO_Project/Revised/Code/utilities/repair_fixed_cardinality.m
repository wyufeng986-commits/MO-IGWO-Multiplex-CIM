function S_new = repair_fixed_cardinality(S_cand, U, kP, nodeScore)
%REPAIR_FIXED_CARDINALITY  Enforce S_new subseteq U, |S_new| = kP, sorted unique.
%   1. Keep only unique elements belonging to U.
%   2. If > kP, keep top-kP by nodeScore (or random if empty).
%   3. If < kP, fill missing slots from U \ S_new (weighted/top or uniform random).
if nargin < 4, nodeScore = []; end
S = unique(S_cand(:)');
S = intersect(S, U, 'stable');

if numel(S) > kP
    if ~isempty(nodeScore)
        [~, ord] = sort(nodeScore(S), 'descend');
        S = S(ord(1:kP));
    else
        S = S(randperm(numel(S), kP));
    end
elseif numel(S) < kP
    need = kP - numel(S);
    rem = setdiff(U, S, 'stable');
    if numel(rem) < need
        error('repair_fixed_cardinality:Infeasible', 'Cannot fill %d seeds from %d remaining nodes.', need, numel(rem));
    end
    if ~isempty(nodeScore)
        w = max(double(nodeScore(rem)), 1e-12);
        keys = rand(numel(rem), 1) .^ (1.0 ./ w(:));
        [~, ord] = sort(keys, 'descend');
        S = [S, rem(ord(1:need))];
    else
        S = [S, rem(randperm(numel(rem), need))];
    end
end
S_new = sort(S(:)');
end
