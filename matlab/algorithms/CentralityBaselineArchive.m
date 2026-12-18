function Archive = CentralityBaselineArchive(ObjFunc, A, N, k, S_neg, metric)
    % CentralityBaselineArchive 结构中心性 Top-k 启发式基线
    % metric: 'DC' | 'BC' | 'CC' | 'PR' | 'KS'
    %
    % 每种度量产生一个档案解 (单点), 用于与 MO 算法帕累托前沿对比

    if nargin < 6 || isempty(metric)
        metric = 'DC';
    end
    S_neg = unique(S_neg(:)', 'stable');
    scores = ComputeNetworkCentralities(A, metric);
    scores(S_neg) = -inf;

    [~, ord] = sort(scores, 'descend');
    avail = ord(isfinite(scores(ord)) & scores(ord) > -inf);
    if isempty(avail)
        avail = setdiff(1:N, S_neg, 'stable');
    end
    seedSet = avail(1:min(k, numel(avail)));
    seedSet = sort(seedSet(:)', 'ascend');

    pos = rand(1, N) * 0.35;
    pos(seedSet) = 0.85 + rand(1, numel(seedSet)) * 0.15;

    [f1, f2] = ObjFunc(seedSet);
    sol = struct('Position', pos, 'SeedSet', seedSet, 'Cost', [-f1; f2]);
    Archive = sol;
end

function Archive = CentralityBaselineArchiveAll(ObjFunc, A, N, k, S_neg)
    % 合并 DC/BC/CC/PR/KS 五个中心性基线为单一档案
    metrics = {'DC', 'BC', 'CC', 'PR', 'KS'};
    Archive = [];
    for m = 1:numel(metrics)
        sol = CentralityBaselineArchive(ObjFunc, A, N, k, S_neg, metrics{m});
        Archive = UpdateArchive(Archive, sol, max(10, numel(metrics) * 2));
    end
end
