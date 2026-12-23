function S_neg = fair_choose_antagonist(A_ml, outDeg, k, mode, rngSeed)
%FAIR_CHOOSE_ANTAGONIST  Choose k antagonist seeds for a sensitivity run.
mode = lower(strtrim(char(mode)));
outDeg = outDeg(:);
N = numel(outDeg);
if strcmp(mode, 'degree')
    [~, order] = sort(outDeg, 'descend');
    S_neg = order(1:k)';
    return;
end
if strcmp(mode, 'random')
    stream = RandStream('mt19937ar', 'Seed', rngSeed + 100000);
    [~, order] = sort(rand(stream, N, 1));
    S_neg = order(1:k)';
    return;
end
B = sparse(N, N);
for l = 1:numel(A_ml)
    B = B + spones(A_ml{l});
end
if strcmp(mode, 'pagerank')
    score = centrality(digraph(spones(B)), 'pagerank');
    [~, order] = sortrows([-(score(:)), -(outDeg), (1:N)']);
    S_neg = order(1:k)';
    return;
end
if strcmp(mode, 'kshell')
    U = spones(B + B');
    U = U - diag(diag(U));
    ks = fair_kshell(U);
    [~, order] = sortrows([-(ks(:)), -(outDeg), (1:N)']);
    S_neg = order(1:k)';
    return;
end
error('Fair:Antagonist', 'Unknown antagonist mode "%s".', mode);
end
