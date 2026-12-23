function pop = InitPopulationContinuous(N, k, nPop, CentralityScores, S_neg, candidate_frac)
    % InitPopulationContinuous 初始化连续编码种群 (Top-k 解码)
    if nargin < 6 || isempty(candidate_frac)
        candidate_frac = 0.20;
    end
    S_neg = unique(S_neg(:)', 'stable');
    cs = CentralityScores(:)';
    if isempty(cs) || all(cs == 0)
        cs = ones(1, N);
    end
    norm_cs = cs / max(cs);
    norm_cs(S_neg) = 0;

    cand_n = max(k + 5, round(N * candidate_frac));
    [~, ord] = sort(norm_cs, 'descend');
    avail = ord(norm_cs(ord) > 0);
    if numel(avail) > cand_n
        cand_pool = avail(1:cand_n);
    else
        cand_pool = avail;
    end

    pop = repmat(struct('Position', [], 'Velocity', [], 'SeedSet', [], 'Cost', []), nPop, 1);
    for i = 1:nPop
        pos = rand(1, N) * 0.35;
        pick = cand_pool(randperm(numel(cand_pool), min(k, numel(cand_pool))));
        pos(pick) = 0.75 + rand(1, numel(pick)) * 0.25;
        if i > floor(nPop * 0.4)
            pos = pos + rand(1, N) * 0.25;
        end
        pos = max(0, min(1, pos));
        pop(i).Position = pos;
        pop(i).Velocity = (rand(1, N) - 0.5) * 0.08;
        pop(i).SeedSet = DecodeSeedSet(pos, N, k, S_neg);
    end
end
