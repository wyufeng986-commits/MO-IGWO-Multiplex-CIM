function Archive = NSGA2(ObjFunc, N, k, SearchAgents_no, Max_iter, ArchiveSize, CentralityScores, S_neg)
    % NSGA2 非支配排序遗传算法 II (Deb et al., 2002)
    % 连续随机键编码 + Top-k 解码; 与 MOPSO/MOGWO 统一 CLTM 目标接口

    if nargin < 8
        S_neg = [];
    end
    if nargin < 7 || isempty(CentralityScores)
        CentralityScores = ones(N, 1);
    end

    nVar = N;
    nPop = SearchAgents_no;
    pCrossover = 0.9;
    nCrossover = 2 * round(pCrossover * nPop / 2);
    pMutation = 1 / nVar;
    mu = 20;
    sigma = 0.1;

    pop = InitPopulationContinuous(N, k, nPop, CentralityScores, S_neg, 0.20);
    pop = EvaluatePopulation(pop, ObjFunc, N, k, S_neg);
    pop = strip_pop_fields(pop);

    try
    for iter = 1:Max_iter
        if fair_budget_stop('full') || fair_budget_stop('nsga')
            fprintf('NSGA-II stopped at the evaluation budget\n');
            break;
        end
        [pop, F1] = NonDominatedSort(pop);
        pop = CalcCrowdingDistanceAll(pop);
        fprintf('NSGA-II | Iter %d/%d | Archive(F1): %d\n', iter, Max_iter, numel(F1));

        popc = repmat(pop(1), nCrossover, 1);
        for c = 1:2:nCrossover
            p1 = TournamentSelect(pop);
            p2 = TournamentSelect(pop);
            [popc(c).Position, popc(c+1).Position] = SBXCrossover(p1.Position, p2.Position, mu);
        end
        popc = EvaluatePopulation(popc, ObjFunc, N, k, S_neg);
        popc = strip_pop_fields(popc);

        popm = repmat(pop(1), nPop, 1);
        nMut = min(nPop, numel(pop));
        for m = 1:nMut
            popm(m).Position = PolynomialMutation(pop(m).Position, pMutation, mu, sigma);
        end
        if nMut < nPop
            popm = popm(1:nMut);
        end
        popm = EvaluatePopulation(popm, ObjFunc, N, k, S_neg);
        popm = strip_pop_fields(popm);

        pop = [pop(:); popc(:); popm(:)];
        [pop, ~] = NonDominatedSort(pop);
        pop = CalcCrowdingDistanceAll(pop);
        pop = environmental_select(pop, nPop);
    end
    catch ME
        if ~fair_is_budget(ME)
            rethrow(ME);
        end
        fprintf('NSGA-II stopped inside a generation at the evaluation cap\n');
    end

    Archive = [];
    Archive = UpdateArchive(Archive, pop, ArchiveSize);
end

function pop = EvaluatePopulation(pop, ObjFunc, N, k, S_neg)
    for i = 1:numel(pop)
        pop(i).SeedSet = DecodeSeedSet(pop(i).Position, N, k, S_neg);
        [f1, f2] = ObjFunc(pop(i).SeedSet);
        pop(i).Cost = [-f1; f2];
    end
    pop = strip_pop_fields(pop);
end

function [pop, F1] = NonDominatedSort(pop)
    n = numel(pop);
    S = cell(1, n);
    nDom = zeros(1, n);
    rank = inf(1, n);
    F1 = [];

    for p = 1:n
        for q = 1:n
            if p == q
                continue;
            end
            if Dominates(pop(p).Cost, pop(q).Cost)
                S{p} = [S{p}, q]; %#ok<AGROW>
            elseif Dominates(pop(q).Cost, pop(p).Cost)
                nDom(p) = nDom(p) + 1;
            end
        end
        if nDom(p) == 0
            rank(p) = 1;
            F1 = [F1, p]; %#ok<AGROW>
        end
    end

    fronts = {F1};
    fi = 1;
    while ~isempty(fronts{fi})
        Q = [];
        for pp = 1:numel(fronts{fi})
            p = fronts{fi}(pp);
            for qq = 1:numel(S{p})
                q = S{p}(qq);
                nDom(q) = nDom(q) - 1;
                if nDom(q) == 0
                    rank(q) = fi + 1;
                    Q = [Q, q]; %#ok<AGROW>
                end
            end
        end
        fi = fi + 1;
        fronts{fi} = Q; %#ok<AGROW>
    end

    for p = 1:n
        pop(p).Rank = rank(p);
        if ~isfinite(pop(p).Rank)
            pop(p).Rank = max(rank(isfinite(rank))) + 1;
        end
    end
    F1 = find([pop.Rank] == 1);
end

function pop = CalcCrowdingDistance(pop, F1)
    nF = numel(F1);
    for ii = 1:nF
        pop(F1(ii)).CrowdingDistance = 0;
    end
    if nF < 2
        if nF == 1
            pop(F1(1)).CrowdingDistance = inf;
        end
        return;
    end
    costs = reshape([pop(F1).Cost], 2, nF)';
    for m = 1:2
        [~, ord] = sort(costs(:, m));
        pop(F1(ord(1))).CrowdingDistance = inf;
        pop(F1(ord(end))).CrowdingDistance = inf;
        cmin = costs(ord(1), m);
        cmax = costs(ord(end), m);
        if cmax - cmin < eps
            continue;
        end
        for j = 2:nF-1
            pop(F1(ord(j))).CrowdingDistance = pop(F1(ord(j))).CrowdingDistance + ...
                (costs(ord(j+1), m) - costs(ord(j-1), m)) / (cmax - cmin);
        end
    end
end

function p = TournamentSelect(pop)
    i1 = randi(numel(pop));
    i2 = randi(numel(pop));
    if pop(i1).Rank < pop(i2).Rank
        p = pop(i1);
    elseif pop(i2).Rank < pop(i1).Rank
        p = pop(i2);
    elseif pop(i1).CrowdingDistance > pop(i2).CrowdingDistance
        p = pop(i1);
    else
        p = pop(i2);
    end
end

function [c1, c2] = SBXCrossover(x1, x2, eta)
    c1 = x1; c2 = x2;
    for j = 1:numel(x1)
        if rand() > 0.5
            continue;
        end
        if abs(x1(j) - x2(j)) > eps
            if x1(j) < x2(j)
                y1 = x1(j); y2 = x2(j);
            else
                y1 = x2(j); y2 = x1(j);
            end
            u = rand();
            beta = 1 + 2 * min(y1, 1 - y2) / (y2 - y1);
            alpha = 2 - beta^(-(eta + 1));
            if u <= 1 / alpha
                betaq = (u * alpha)^(1 / (eta + 1));
            else
                betaq = (1 / (2 - u * alpha))^(1 / (eta + 1));
            end
            c1(j) = 0.5 * ((y1 + y2) - betaq * (y2 - y1));
            c2(j) = 0.5 * ((y1 + y2) + betaq * (y2 - y1));
            c1(j) = max(0, min(1, c1(j)));
            c2(j) = max(0, min(1, c2(j)));
        end
    end
end

function y = PolynomialMutation(x, pm, eta, sigma)
    y = x;
    for j = 1:numel(x)
        if rand() >= pm
            continue;
        end
        u = rand();
        if u < 0.5
            delta = (2 * u)^(1 / (eta + 1)) - 1;
        else
            delta = 1 - (2 * (1 - u))^(1 / (eta + 1));
        end
        y(j) = x(j) + delta * sigma;
        y(j) = max(0, min(1, y(j)));
    end
end

function dom = Dominates(x, y)
    dom = all(x <= y) && any(x < y);
end

function pop = strip_pop_fields(pop)
    if isempty(pop)
        return;
    end
    pop = pop(:);
    Q = repmat(struct('Position', [], 'SeedSet', [], 'Cost', [], 'Rank', inf, 'CrowdingDistance', 0), numel(pop), 1);
    for i = 1:numel(pop)
        Q(i).Position = pop(i).Position(:)';
        if isfield(pop, 'SeedSet')
            Q(i).SeedSet = pop(i).SeedSet;
        end
        if isfield(pop, 'Cost') && ~isempty(pop(i).Cost)
            c = pop(i).Cost(:);
            Q(i).Cost = c(1:min(2, numel(c)));
        end
        if isfield(pop, 'Rank') && ~isempty(pop(i).Rank)
            Q(i).Rank = pop(i).Rank;
        end
        if isfield(pop, 'CrowdingDistance') && ~isempty(pop(i).CrowdingDistance)
            Q(i).CrowdingDistance = pop(i).CrowdingDistance;
        end
    end
    pop = Q;
end

function pop = CalcCrowdingDistanceAll(pop)
    for i = 1:numel(pop)
        pop(i).CrowdingDistance = 0;
    end
    ranks = [pop.Rank];
    for r = unique(ranks)
        idx = find(ranks == r);
        pop = CalcCrowdingDistance(pop, idx);
    end
end

function selected = environmental_select(pop, nPop)
    if numel(pop) <= nPop
        selected = pop(:);
        return;
    end
    ranks = [pop.Rank];
    selected = [];
    for r = unique(ranks)
        idx = find(ranks == r);
        Fr = pop(idx);
        if numel(selected) + numel(Fr) <= nPop
            selected = [selected; Fr(:)]; %#ok<AGROW>
        else
            crowd = [Fr.CrowdingDistance];
            [~, ord] = sort(crowd, 'descend');
            need = nPop - numel(selected);
            selected = [selected; Fr(ord(1:need))]; %#ok<AGROW>
            break;
        end
    end
end
