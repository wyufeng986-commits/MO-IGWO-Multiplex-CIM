function S = ensure_unique_seedset(S, k, N, S_neg, out_deg)
%ENSURE_UNIQUE_SEEDSET  Force unique length-k seed set avoiding S_neg.
S_neg = unique(S_neg(:)', 'stable');
S = unique(S(:)', 'stable');
S = setdiff(S, S_neg, 'stable');

if nargin < 5 || isempty(out_deg)
    out_deg = ones(1, N);
end
out_deg = out_deg(:)';

% Prefer filling with positive out-degree nodes when available
pool = setdiff(1:N, [S, S_neg], 'stable');
if ~isempty(pool)
    [~, ord] = sort(out_deg(pool), 'descend');
    pool = pool(ord);
end

guard = 0;
while numel(S) < k && ~isempty(pool) && guard < 2 * N
    guard = guard + 1;
    S(end + 1) = pool(1); %#ok<AGROW>
    pool(1) = [];
end
if numel(S) < k
    rest = setdiff(1:N, [S, S_neg], 'stable');
    need = k - numel(S);
    S = [S, rest(1:min(need, numel(rest)))];
end
if numel(S) > k
    % Drop lowest out-degree extras first (keep influencers)
    [~, ord] = sort(out_deg(S), 'descend');
    S = S(ord(1:k));
end
S = unique(S(:)', 'stable');
if numel(S) < k
    rest = setdiff(1:N, [S, S_neg], 'stable');
    S = [S, rest(1:min(k - numel(S), numel(rest)))];
end
S = S(1:min(k, numel(S)));
S = S(:)';
end
