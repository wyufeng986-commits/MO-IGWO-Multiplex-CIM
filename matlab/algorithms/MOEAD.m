function Archive = MOEAD(ObjFunc, N, k, SearchAgents_no, Max_iter, ArchiveSize, CentralityScores, S_neg)
%MOEAD  Decomposition-based multi-objective EA (Zhang & Li, 2007).
% Random-key encoding and competitor-aware Top-k decoding, same CLTM oracle
% as MOPSO / MOGWO / NSGA-II.

    if nargin < 8
        S_neg = [];
    end
    if nargin < 7
        CentralityScores = []; %#ok<NASGU>
    end
    S_neg = unique(S_neg(:)');

    nPop = SearchAgents_no;
    Tnb = min(10, nPop);
    F = 0.5;
    CR = 0.9;

    W = zeros(nPop, 2);
    for i = 1:nPop
        if nPop <= 1
            w1 = 0.5;
        else
            w1 = (i - 1) / (nPop - 1);
        end
        W(i, :) = [w1, 1 - w1];
    end
    distW = zeros(nPop, nPop);
    for ii = 1:nPop
        for jj = 1:nPop
            distW(ii, jj) = norm(W(ii, :) - W(jj, :));
        end
    end
    [~, B] = sort(distW, 2, 'ascend');
    B = B(:, 1:min(Tnb, nPop));

    pop = repmat(struct('Position', [], 'SeedSet', [], 'Cost', []), nPop, 1);
    Z = [inf, inf];
    for i = 1:nPop
        pop(i).Position = rand(1, N);
        pop(i) = evaluate_wolf(pop(i), ObjFunc, N, k, S_neg);
        Z = min(Z, pop(i).Cost');
    end

    try
    for iter = 1:Max_iter
        if fair_budget_stop('full')
            fprintf('MOEA/D stopped at the evaluation budget\n');
            break;
        end
        fprintf('MOEA/D | Iter %d/%d\n', iter, Max_iter);
        for i = 1:nPop
            P = B(i, :);
            r = P(randperm(numel(P), min(3, numel(P))));
            while numel(r) < 3
                r = [r, P(randi(numel(P)))];
            end
            y = pop(r(1)).Position + F * (pop(r(2)).Position - pop(r(3)).Position);
            jrand = randi(N);
            for j = 1:N
                if rand() > CR && j ~= jrand
                    y(j) = pop(i).Position(j);
                end
            end
            y = max(0, min(1, y));
            child = struct('Position', y, 'SeedSet', [], 'Cost', []);
            child = evaluate_wolf(child, ObjFunc, N, k, S_neg);
            Z = min(Z, child.Cost');
            for jj = 1:numel(P)
                idx = P(jj);
                g_old = tchebycheff(pop(idx).Cost', W(idx, :), Z);
                g_new = tchebycheff(child.Cost', W(idx, :), Z);
                if g_new <= g_old
                    pop(idx) = child;
                end
            end
        end
    end
    catch ME
        if ~fair_is_budget(ME)
            rethrow(ME);
        end
        fprintf('MOEA/D stopped inside a generation at the evaluation cap\n');
    end

    Archive = [];
    Archive = UpdateArchive(Archive, pop, ArchiveSize);
end

function ind = evaluate_wolf(ind, ObjFunc, N, k, S_neg)
    ind.SeedSet = DecodeSeedSet(ind.Position, N, k, S_neg);
    [f1, f2] = ObjFunc(ind.SeedSet);
    ind.Cost = [-f1; f2];
end

function g = tchebycheff(cost, w, Z)
    g = max(w .* abs(cost - Z));
end
