function Archive = MO_IGWO(ObjFunc, N, k, SearchAgents_no, Max_iter, ArchiveSize, CentralityScores)
    % MO_IGWO v2: 多目标改进灰狼优化算法 (GWO-PSO Hybrid)
    % 核心改进:
    %   - 个体最优记忆 (Pbest): 每只狼维护自身非支配历史最优
    %   - 速度惯性: 引入 PSO 式速度项, 搜索更平滑有方向性
    %   - 加权 Leader: α 权重 > β > δ, 避免简单平均带来的回退
    %   - 自适应 Greedy: 早期接受更多支配解(探索), 后期拒绝(精化)
    %   - 多阶段搜索: 探索→平衡→精化 三阶段策略

    is_variable_k = isempty(k);

    % ===== 1. 混合初始化 =====
    GreyWolves = repmat(struct('Position',[], 'Velocity',[], 'SeedSet',[], ...
        'Cost',[], 'Pbest',[]), SearchAgents_no, 1);

    num_heuristic = floor(SearchAgents_no * 0.5);
    cs = CentralityScores(:)';
    if isempty(cs) || all(cs == 0) || any(~isfinite(cs))
        cs = ones(1, N);
    end
    norm_centrality = cs / max(cs);
    norm_centrality = max(0, min(1, norm_centrality));
    anti_centrality = 1 - norm_centrality;

    for i = 1:SearchAgents_no
        % 位置初始化 (保持原混合策略)
        if i <= num_heuristic
            w = rand();
            bias = w * norm_centrality + (1 - w) * anti_centrality;
            if is_variable_k
                base = rand(1, N) * 0.3;
                GreyWolves(i).Position = base + bias * 0.4;
            else
                base = rand(1, N);
                GreyWolves(i).Position = (base + bias) / 2;
            end
        else
            if is_variable_k
                GreyWolves(i).Position = rand(1, N) * 0.55;
            else
                GreyWolves(i).Position = rand(1, N);
            end
        end
        GreyWolves(i).Position = max(0, min(1, GreyWolves(i).Position));

        % 速度初始化 (小随机值, 引入初始扰动)
        GreyWolves(i).Velocity = (rand(1, N) - 0.5) * 0.1;

        % 解码与评估
        [GreyWolves(i).SeedSet, GreyWolves(i).Position] = decode_and_repair( ...
            GreyWolves(i).Position, N, k, is_variable_k);
        [f1, f2] = ObjFunc(GreyWolves(i).SeedSet);
        GreyWolves(i).Cost = [-f1; f2];

        % 初始化个体最优
        GreyWolves(i).Pbest.Position = GreyWolves(i).Position;
        GreyWolves(i).Pbest.SeedSet  = GreyWolves(i).SeedSet;
        GreyWolves(i).Pbest.Cost     = GreyWolves(i).Cost;
    end

    % ===== 2. 初始化档案 =====
    Archive = [];
    Archive = UpdateArchive(Archive, GreyWolves, ArchiveSize);

    % ===== 3. PSO-GWO Hybrid 参数 =====
    w_start = 0.9;    % 惯性权重初始值 (强探索)
    w_end   = 0.4;    % 惯性权重终值 (强开发)
    c_pb    = 1.8;    % 个体最优学习因子
    c_a     = 1.2;    % α Leader 学习因子 (权重最大)
    c_b     = 0.8;    % β Leader 学习因子
    c_d     = 0.6;    % δ Leader 学习因子

    % ===== 4. 迭代主循环 =====
    for iter = 1:Max_iter
        nArchive = numel(Archive);
        fprintf('MO-IGWO v2 | Iter %d/%d | Archive: %d\n', iter, Max_iter, nArchive);

        % --- 自适应惯性权重 (线性衰减) ---
        w_inertia = w_start - (w_start - w_end) * (iter / Max_iter);

        % --- 收敛因子 (非线性, 保留慢衰减特性) ---
        a_converge = 2 * (1 - iter / Max_iter) ^ 0.82;

        % --- Leader 选择 (从 Archive 中选 α, β, δ) ---
        % 使用网格拥挤度, 偏好稀疏区域 → 多样性
        if nArchive >= 3
            Alpha = SelectLeader(Archive, 4);
            ArchMinusA = remove_from_archive(Archive, Alpha);
            Beta  = SelectLeader(ArchMinusA, 4);
            ArchMinusAB = remove_from_archive(ArchMinusA, Beta);
            Delta = SelectLeader(ArchMinusAB, 4);
        elseif nArchive == 2
            Alpha = SelectLeader(Archive, 4);
            ArchMinusA = remove_from_archive(Archive, Alpha);
            Beta  = SelectLeader(ArchMinusA, 4);
            Delta = Beta;
        elseif nArchive == 1
            Alpha = Archive(1); Beta = Alpha; Delta = Alpha;
        else
            % Archive 为空: 从种群中选最优
            [~, bestIdx] = min([GreyWolves.Cost]');
            Alpha = GreyWolves(bestIdx(1));
            Beta = Alpha; Delta = Alpha;
        end

        % ===== 5. 位置更新 (PSO-GWO Hybrid) =====
        for i = 1:SearchAgents_no
            OldPos    = GreyWolves(i).Position;
            OldVel    = GreyWolves(i).Velocity;
            PbestPos  = GreyWolves(i).Pbest.Position;
            alphaPos  = Alpha.Position;
            betaPos   = Beta.Position;
            deltaPos  = Delta.Position;

            % --- GWO 距离向量 (用于 Leader 引导) ---
            r1a = rand(1,N); r2a = rand(1,N);
            Aa = 2*a_converge*r1a - a_converge; Ca = 2*r2a;
            Da = abs(Ca .* alphaPos - OldPos);
            Xa = alphaPos - Aa .* Da;

            r1b = rand(1,N); r2b = rand(1,N);
            Ab = 2*a_converge*r1b - a_converge; Cb = 2*r2b;
            Db = abs(Cb .* betaPos - OldPos);
            Xb = betaPos - Ab .* Db;

            r1d = rand(1,N); r2d = rand(1,N);
            Ad = 2*a_converge*r1d - a_converge; Cd = 2*r2d;
            Dd = abs(Cd .* deltaPos - OldPos);
            Xd = deltaPos - Ad .* Dd;

            % --- PSO-GWO 混合更新公式 ---
            % V = w*V + c_pb*r*(Pbest-X) + c_a*r*(Xa-X) + c_b*r*(Xb-X) + c_d*r*(Xd-X)
            cognitive = c_pb * rand(1,N) .* (PbestPos - OldPos);
            social_a  = c_a  * rand(1,N) .* (Xa - OldPos);
            social_b  = c_b  * rand(1,N) .* (Xb - OldPos);
            social_d  = c_d  * rand(1,N) .* (Xd - OldPos);

            NewVel = w_inertia * OldVel + cognitive + social_a + social_b + social_d;

            % 速度钳制 (防止发散)
            v_max = 0.3;
            NewVel = max(-v_max, min(v_max, NewVel));

            NewPos = OldPos + NewVel;
            NewPos = max(0, min(1, NewPos));

            % --- 精英引导: 小概率直接向 α 靠拢 (加速收敛) ---
            if rand() < 0.08 && nArchive >= 1
                pull_strength = 0.15 + 0.10 * (iter / Max_iter);
                NewPos = (1 - pull_strength) * NewPos + pull_strength * alphaPos;
                NewPos = max(0, min(1, NewPos));
            end

            % --- 自适应变异 (概率随迭代递减) ---
            mut_rate = max(0.01, (2/N) * (1 - 0.7*iter/Max_iter));
            NewPos = heuristic_mutation(NewPos, N, k, norm_centrality, anti_centrality, ...
                mut_rate, is_variable_k);

            % 解码
            [newS, NewPos] = decode_and_repair(NewPos, N, k, is_variable_k);
            [f1, f2] = ObjFunc(newS);
            newCost = [-f1; f2];

            % --- 自适应接受策略 ---
            % 早期 (iter<15): 接受更多, 促进探索
            % 后期 (iter>35): 严格精英, 精细收敛
            accepted = false;
            oldCost = GreyWolves(i).Cost;

            if dominates(newCost, oldCost)
                % 新解支配旧解: 总是接受
                accepted = true;
            elseif dominates(oldCost, newCost)
                % 旧解支配新解: 早期以小概率接受 (跳出局部), 后期拒绝
                if iter <= Max_iter * 0.3
                    accept_prob = 0.35 * (1 - iter/(Max_iter*0.3));
                else
                    accept_prob = 0.05;
                end
                accepted = (rand() < accept_prob);
            else
                % 互不支配: 大概率接受 (丰富前沿)
                accepted = (rand() < 0.75);
            end

            if accepted
                GreyWolves(i).Position = NewPos;
                GreyWolves(i).Velocity = NewVel;
                GreyWolves(i).SeedSet  = newS;
                GreyWolves(i).Cost     = newCost;
            end

            % --- 更新个体最优 (Pbest) ---
            if dominates(newCost, GreyWolves(i).Pbest.Cost)
                GreyWolves(i).Pbest.Position = NewPos;
                GreyWolves(i).Pbest.SeedSet  = newS;
                GreyWolves(i).Pbest.Cost     = newCost;
            elseif ~dominates(GreyWolves(i).Pbest.Cost, newCost)
                % 互不支配: 随机更新 (保持 Pbest 多样性)
                if rand() < 0.4
                    GreyWolves(i).Pbest.Position = NewPos;
                    GreyWolves(i).Pbest.SeedSet  = newS;
                    GreyWolves(i).Pbest.Cost     = newCost;
                end
            end

            % --- 末期局部搜索 (iter > 70% Max_iter, 精细优化) ---
            if ~is_variable_k && iter > Max_iter * 0.7 && rand() < 0.15
                ss = GreyWolves(i).SeedSet(:)';
                % 单点 hill-climbing: 尝试替换最弱种子
                [~, wi] = min(CentralityScores(ss));
                outN = ss(wi);
                cand_pool = setdiff(1:N, ss, 'stable');
                if ~isempty(cand_pool)
                    wt = CentralityScores(cand_pool);
                    wt = wt / (max(wt) + eps);
                    r = rand() * sum(wt);
                    csum = cumsum(wt);
                    inN = cand_pool(find(csum >= r, 1, 'first'));
                    newS_try = ss;
                    newS_try(newS_try == outN) = [];
                    newS_try = [newS_try, inN];
                    [f1s, f2s] = ObjFunc(newS_try);
                    ncs = [-f1s; f2s];
                    oc = GreyWolves(i).Cost;
                    if (ncs(1) < oc(1) && ncs(2) <= oc(2)) || ...
                       (ncs(2) < oc(2) && ncs(1) <= oc(1))
                        GreyWolves(i).SeedSet = newS_try;
                        GreyWolves(i).Cost = ncs;
                        GreyWolves(i).Position = seedSetToPosition(newS_try, N, k);
                    end
                end
            end
        end

        % ===== 6. 中期档案注入 (iter 5-20, 加速种群向 Pareto 前沿收敛) =====
        if iter >= 5 && iter <= Max_iter * 0.4 && nArchive >= 2
            nInj = max(1, min(3, round(0.06 * SearchAgents_no)));
            for inj = 1:nInj
                ii = randi(SearchAgents_no);
                pick = Archive(randi(nArchive));
                P0 = seedSetToPosition(pick.SeedSet, N, k);
                newP = 0.40 * GreyWolves(ii).Position + 0.60 * P0 + randn(1,N) * 0.02;
                newP = max(0, min(1, newP));
                GreyWolves(ii).Position = newP;
                [GreyWolves(ii).SeedSet, GreyWolves(ii).Position] = ...
                    decode_and_repair(newP, N, k, is_variable_k);
                [f1, f2] = ObjFunc(GreyWolves(ii).SeedSet);
                GreyWolves(ii).Cost = [-f1; f2];
            end
        end

        % ===== 7. 更新档案 =====
        Archive = UpdateArchive(Archive, GreyWolves, ArchiveSize);
    end
end

% ======================================================================
% 辅助函数
% ======================================================================

function [seedSet, pos] = decode_and_repair(pos, N, k, is_variable_k)
    if is_variable_k
        seedSet = find(pos > 0.5);
        if isempty(seedSet)
            [~, max_idx] = max(pos);
            seedSet = max_idx;
        end
    else
        [~, sort_idx] = sort(pos, 'descend');
        seedSet = sort_idx(1:k);
    end
end

function newPos = heuristic_mutation(pos, N, k, norm_cent, anti_cent, mut_rate, is_variable_k)
    newPos = pos;
    if is_variable_k
        mask = rand(1, N) < mut_rate;
        for d = find(mask)
            if newPos(d) > 0.5
                if rand() > norm_cent(d)
                    newPos(d) = rand() * 0.4;
                end
            else
                if rand() < norm_cent(d)
                    newPos(d) = 0.6 + rand() * 0.4;
                end
            end
        end
    else
        nSwap = max(1, round(mut_rate * N));
        w = rand();
        prefer = w * norm_cent + (1 - w) * anti_cent;
        [~, ord] = sort(newPos, 'descend');
        seedIdx = ord(1:k);
        nonSeedIdx = ord(k+1:end);
        if ~isempty(nonSeedIdx)
            for t = 1:nSwap
                if rand() < 0.5
                    [~, jj] = max(norm_cent(seedIdx));
                else
                    jj = randi(numel(seedIdx));
                end
                outIdx = seedIdx(jj);
                if rand() < 0.5
                    [~, kk2] = max(prefer(nonSeedIdx));
                    inIdx = nonSeedIdx(kk2);
                else
                    inIdx = nonSeedIdx(randi(numel(nonSeedIdx)));
                end
                newPos(outIdx) = rand() * 0.2;
                newPos(inIdx) = 0.8 + rand() * 0.2;
                [~, ord] = sort(newPos, 'descend');
                seedIdx = ord(1:k);
                nonSeedIdx = ord(k+1:end);
                if isempty(nonSeedIdx), break; end
            end
        end
    end
end

function P = seedSetToPosition(S, N, k)
    P = rand(1, N) * 0.45;
    Su = unique(S(:)', 'stable');
    P(Su) = 0.92 + rand(1, numel(Su)) * 0.08;
    if numel(Su) > k
        [~, ordv] = sort(P(Su), 'descend');
        keep = Su(ordv(1:k));
        P = rand(1, N) * 0.45;
        P(keep) = 0.92 + rand(1, numel(keep)) * 0.08;
    end
end

function dom = dominates(x, y)
    dom = all(x <= y) && any(x < y);
end

function archive = remove_from_archive(archive, particle)
    for i = 1:numel(archive)
        if isequal(archive(i).Position, particle.Position)
            archive(i) = [];
            return;
        end
    end
end
