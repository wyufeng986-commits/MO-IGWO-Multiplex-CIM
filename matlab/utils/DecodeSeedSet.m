function [seedSet, pos] = DecodeSeedSet(pos, N, k, forbidNodes)
    % DecodeSeedSet 连续向量 → 固定 k 个种子 (可选排除 forbidNodes, 如 S_neg)
    if nargin < 4
        forbidNodes = [];
    end
    pos = max(0, min(1, pos(:)'));
    if numel(pos) < N
        pos = [pos, rand(1, N - numel(pos))];
    elseif numel(pos) > N
        pos = pos(1:N);
    end

    forbidNodes = unique(forbidNodes(:)', 'stable');
    [~, sort_idx] = sort(pos, 'descend');
    avail = sort_idx(~ismember(sort_idx, forbidNodes));

    if numel(avail) >= k
        seedSet = avail(1:k);
    else
        seedSet = avail;
        pool = setdiff(1:N, [seedSet, forbidNodes], 'stable');
        need = k - numel(seedSet);
        take = min(need, numel(pool));
        if take > 0
            seedSet = [seedSet, pool(1:take)];
        end
    end
    seedSet = sort(seedSet(:)', 'ascend');
end
