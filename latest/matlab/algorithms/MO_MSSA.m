function Archive = MO_MSSA(ObjFunc, N, k, SearchAgents_no, Max_iter, ArchiveSize, CentralityScores, S_neg)
    % MO_MSSA 多目标樽海鞘群算法 (Mirjalili et al., 2017)
    % 参考: 张凯伦 IM-MSSA 论文框架; 本实现采用与 MOPSO 一致的 Top-k 连续编码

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

    for iter = 1:Max_iter
        fprintf('MO-MSSA | Iter %d/%d | Archive: %d\n', iter, Max_iter, numel(Archive));

        if numel(Archive) >= 1
            Food = SelectLeader(Archive, 4);
        else
            Food = Salps(1);
        end

        c1 = 2 * exp(-(4 * iter / Max_iter)^2);
        nLeader = max(1, floor(SearchAgents_no / 2));

        for i = 1:SearchAgents_no
            if i <= nLeader
                Salps(i) = update_leader_salp(Salps(i), Food.Position, c1);
            else
                Salps(i).Position = 0.5 * (Salps(i).Position + Salps(i-1).Position);
            end
            Salps(i).Position = max(0, min(1, Salps(i).Position));
            Salps(i).SeedSet = DecodeSeedSet(Salps(i).Position, N, k, S_neg);
            [f1, f2] = ObjFunc(Salps(i).SeedSet);
            Salps(i).Cost = [-f1; f2];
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

function salp = update_leader_salp(salp, foodPos, c1)
    N = numel(salp.Position);
    c2 = rand(); c3 = rand();
    if c3 >= 0.5
        salp.Position = c1 * foodPos + c2;
    else
        salp.Position = c1 * foodPos - c2;
    end
    salp.Position = max(0, min(1, salp.Position));
end
