function pos = high_degree_position(N, k, out_deg, S_neg, rank_frac)
%HIGH_DEGREE_POSITION  Random key that ranks a degree-window into the top-k.
% rank_frac = 0 selects the highest out-degree nodes; larger values slide
% the window down the ranking so a cohort covers the high-cost tail.
    if nargin < 5 || isempty(rank_frac)
        rank_frac = 0;
    end
    rank_frac = min(max(rank_frac, 0), 1);
    out_deg = out_deg(:)';
    S_neg = unique(S_neg(:)');
    score = out_deg;
    score(S_neg) = -inf;
    [~, ord] = sort(score, 'descend');
    ord = ord(isfinite(score(ord)) & score(ord) > 0);
    if isempty(ord)
        pos = rand(1, N);
        return;
    end
    k_use = min(k, numel(ord));
    max_shift = max(numel(ord) - k_use, 0);
    shift = round(rank_frac * max_shift);
    pick = ord(shift + (1:k_use));
    pos = rand(1, N) * 0.22;
    pos(pick) = 0.72 + rand(1, numel(pick)) * 0.28;
    pos = max(0, min(1, pos));
end
