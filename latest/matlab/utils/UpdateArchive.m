function Archive = UpdateArchive(Archive, NewParticles, ArchiveSize)
    % 将新粒子加入档案并维护非支配解集
    % Archive: 结构体数组，包含 Position, Cost, ...
    % NewParticles: 结构体数组
    % ArchiveSize: 最大容量

    % 1. 合并（统一为列向量 + 核心字段，避免 vertcat 维度/字段不一致）
    Archive = normalize_archive_particles(Archive);
    NewParticles = normalize_archive_particles(NewParticles);

    Total = [Archive; NewParticles];
    if isempty(Total)
        Archive = [];
        return;
    end

    % 2. 获取所有 Cost
    Costs = [Total.Cost]; % 假设 Cost 是 2x1 向量
    % Costs 矩阵: 2 x M
    
    % 3. 非支配排序 (简单的两两比较)
    % flag(i) = 1 表示被支配 (剔除)
    M = size(Costs, 2);
    flag = false(1, M);
    
    for i = 1:M
        for j = 1:M
            if i == j
                continue; 
            end
            % 检查 j 是否支配 i
            % 目标：Max f1, Min f2
            % 转化为统一最小化: Cost(1) = -f1, Cost(2) = f2
            % 支配定义: j 优于等于 i 且至少一个严格优于
            if Dominates(Costs(:, j), Costs(:, i))
                flag(i) = true;
                break;
            end
        end
    end
    
    % 保留非支配解
    Archive = Total(~flag);
    
    % --- MOGWO Grid Mechanism Integration ---
    if isempty(Archive)
        return;
    end
    
    Costs = [Archive.Cost];
    nGrid = 12;
    alpha = 0.1;
    
    % 创建网格
    G = CreateHypercubes(Costs, nGrid, alpha);
    
    % 计算每个解的网格索引
    for i = 1:numel(Archive)
        [Archive(i).GridIndex, Archive(i).GridSubIndex] = GetGridIndex(Archive(i), G);
    end
    
    % 4. 截断 (如果超过容量) - 使用 Grid-based 策略
    if numel(Archive) > ArchiveSize
        EXTRA = numel(Archive) - ArchiveSize;
        gamma = 2.5; % 压力参数
        Archive = DeleteFromRep(Archive, EXTRA, gamma);
    end
end

function dom = Dominates(x, y)
    % 判断 x 是否支配 y
    % 假设 Cost 向量已经转化为最小化问题
    % x(k) <= y(k) for all k, and x(k) < y(k) for at least one k
    
    dom = all(x <= y) && any(x < y);
end
