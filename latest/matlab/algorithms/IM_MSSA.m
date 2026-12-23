function Archive = IM_MSSA(ObjFunc, N, k, SearchAgents_no, Max_iter, ArchiveSize, CentralityScores, S_neg)
    % IM_MSSA 改进多目标樽海鞘算法 (张凯伦, 2022; 混沌映射 + 维多样性自适应权重)
    % 对应论文: 基于樽海鞘算法的线性阈值影响力传播最大化研究, 第3–4章 IM-MSSA 框架

    if nargin < 8
        S_neg = [];
    end
    if nargin < 7 || isempty(CentralityScores)
        CentralityScores = ones(N, 1);
    end

    Salps = InitPopulationContinuous(N, k, SearchAgents_no, CentralityScores, S_neg, 0.20);
    Salps = EvaluateSalps(Salps, ObjFunc, N, k, S_neg);

    Archive = [];
    Archive = UpdateArchive(Archive, Salps, ArchiveSize);

    chaos_s = rand();
    chaos_u = rand();

    for iter = 1:Max_iter
        fprintf('IM-MSSA | Iter %d/%d | Archive: %d\n', iter, Max_iter, numel(Archive));

        if numel(Archive) >= 1
            Food = SelectLeader(Archive, 4);
        else
            Food = Salps(1);
        end

        c1 = 2 * exp(-(4 * iter / Max_iter)^2);
        w = adaptive_dimension_weights(Salps, iter, Max_iter);
        y = zaslavsky_chaos(chaos_s, chaos_u, iter);
        nLeader = max(1, floor(SearchAgents_no / 2));

        for i = 1:SearchAgents_no
            if i <= nLeader
                Salps(i) = update_im_leader(Salps(i), Food.Position, c1, w, y);
            else
                Salps(i).Position = 0.5 * (Salps(i).Position + Salps(i-1).Position);
            end
            Salps(i).Position = max(0, min(1, Salps(i).Position));
            Salps(i).SeedSet = DecodeSeedSet(Salps(i).Position, N, k, S_neg);
            [f1, f2] = ObjFunc(Salps(i).SeedSet);
            Salps(i).Cost = [-f1; f2];
        end

        if rand() < 0.1
            Salps = boundary_perturbation(Salps, 0.05);
            Salps = EvaluateSalps(Salps, ObjFunc, N, k, S_neg);
        end

        Archive = UpdateArchive(Archive, Salps, ArchiveSize);
    end
end

function Salps = EvaluateSalps(Salps, ObjFunc, N, k, S_neg)
    for i = 1:numel(Salps)
        Salps(i).SeedSet = DecodeSeedSet(Salps(i).Position, N, k, S_neg);
        [f1, f2] = ObjFunc(Salps(i).SeedSet);
        Salps(i).Cost = [-f1; f2];
    end
end

function w = adaptive_dimension_weights(Salps, iter, maxIter)
    X = vertcat(Salps.Position);
    d = std(X, 0, 1);
    dmax = max(d);
    if dmax <= eps
        w = ones(1, size(X, 2));
        return;
    end
    prog = iter / maxIter;
    w = (1 - prog) * (1 - d / (dmax + eps)) + 0.5 + 0.4 * exp(-2 * prog);
    w = max(0.3, min(1.5, w));
end

function y = zaslavsky_chaos(s0, u0, l)
    s = s0; u = u0;
    for t = 1:l
        s_next = mod(s + u + 0.4 * sin(2 * pi * u), 1);
        u_next = mod(u + 0.2 + 12 * s, 1);
        s = s_next; u = u_next;
    end
    y = 2 * s - 1;
end

function salp = update_im_leader(salp, foodPos, c1, w, y)
    c2 = rand(); c3 = rand();
    pull = w .* foodPos;
    if c3 >= 0.5
        salp.Position = c1 * pull + c2 * (1 + 0.05 * y);
    else
        salp.Position = c1 * pull - c2 * (1 + 0.05 * y);
    end
    salp.Position = max(0, min(1, salp.Position));
end

function Salps = boundary_perturbation(Salps, amp)
    for i = 1:numel(Salps)
        mask = rand(size(Salps(i).Position)) < 0.1;
        Salps(i).Position(mask) = Salps(i).Position(mask) + amp * (rand(1, sum(mask)) - 0.5);
        Salps(i).Position = max(0, min(1, Salps(i).Position));
    end
end
