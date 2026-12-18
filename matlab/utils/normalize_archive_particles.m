function P = normalize_archive_particles(P)
%NORMALIZE_ARCHIVE_PARTICLES  统一档案粒子为 N×1 列向量，仅保留核心字段
%
% 避免 UpdateArchive 合并时因 1×n 行向量或 Velocity/Pbest/Grid* 字段不一致
% 导致 vertcat 报「要串联的数组的维度不一致」。

if isempty(P)
    return;
end

P = P(:);
n = numel(P);
Q = repmat(struct('Position', [], 'SeedSet', [], 'Cost', []), n, 1);

for i = 1:n
    if isfield(P, 'Position') && ~isempty(P(i).Position)
        Q(i).Position = P(i).Position;
    end
    if isfield(P, 'SeedSet') && ~isempty(P(i).SeedSet)
        Q(i).SeedSet = P(i).SeedSet(:)';
    end
    if isfield(P, 'Cost') && ~isempty(P(i).Cost)
        c = P(i).Cost(:);
        Q(i).Cost = c(1:min(2, numel(c)));
    end
end

P = Q;
end
