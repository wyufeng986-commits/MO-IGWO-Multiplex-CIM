function scores = ComputeNetworkCentralities(A, metric)
    % ComputeNetworkCentralities 在合并邻接矩阵上计算结构中心性 (张凯伦论文对比基线)
    % metric: 'DC' | 'BC' | 'CC' | 'PR' | 'KS'
    A = spones(A);
    A = A - spdiags(diag(A), 0, size(A, 1), size(A, 2));
    G = graph(A, 'upper');

    switch upper(metric)
        case 'DC'
            scores = degree(G)';
        case 'BC'
            scores = centrality(G, 'betweenness')';
        case 'CC'
            scores = centrality(G, 'closeness')';
        case 'PR'
            scores = centrality(G, 'pagerank')';
        case 'KS'
            scores = kshell_scores(full(A));
        otherwise
            error('ComputeNetworkCentralities:UnknownMetric', 'Unknown metric: %s', metric);
    end

    scores = scores(:)';
    scores(~isfinite(scores)) = 0;
end

function ks = kshell_scores(A)
    % K-shell 分解 (Kitsak et al., 2010)
    n = size(A, 1);
    deg = sum(A > 0, 2);
    ks = zeros(1, n);
    remaining = true(1, n);
    shell = 1;

    while any(remaining)
        idx = find(remaining);
        min_deg = min(deg(idx));
        if min_deg > shell
            shell = min_deg;
        end
        peel = idx(deg(idx) <= shell);
        if isempty(peel)
            [~, ord] = sort(deg(idx));
            peel = idx(ord(1));
        end
        ks(peel) = shell;
        remaining(peel) = false;
        for v = peel
            nbrs = find(A(v, :) > 0);
            deg(nbrs) = deg(nbrs) - 1;
        end
        shell = shell + 1;
    end
end
