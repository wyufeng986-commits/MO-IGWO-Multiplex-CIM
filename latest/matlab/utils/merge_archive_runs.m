function merged = merge_archive_runs(arch_cell, archive_size)
%MERGE_ARCHIVE_RUNS  Merge multiple run archives → global non-dominated set.
%
%   merged = merge_archive_runs(arch_cell) concatenates all particles from
%   each run, keeps the global non-dominated subset on (g1, g2), and optionally
%   truncates to archive_size using the grid-based DeleteFromRep policy.
%
%   arch_cell: cell array of archive struct arrays (one per independent run).

if nargin < 2 || isempty(archive_size)
    archive_size = inf;
end

Total = [];
for i = 1:numel(arch_cell)
    a = arch_cell{i};
    if isempty(a)
        continue;
    end
    Total = [Total; a(:)]; %#ok<AGROW>
end

if isempty(Total)
    merged = [];
    return;
end

Total = normalize_archive_particles(Total);
Costs = [Total.Cost];
M = size(Costs, 2);
flag = false(1, M);
for i = 1:M
    for j = 1:M
        if i == j
            continue;
        end
        if all(Costs(:, j) <= Costs(:, i)) && any(Costs(:, j) < Costs(:, i))
            flag(i) = true;
            break;
        end
    end
end
merged = Total(~flag);

if ~isfinite(archive_size) || numel(merged) <= archive_size
    return;
end

Costs = [merged.Cost];
nGrid = 12;
alpha = 0.1;
G = CreateHypercubes(Costs, nGrid, alpha);
for i = 1:numel(merged)
    [merged(i).GridIndex, merged(i).GridSubIndex] = GetGridIndex(merged(i), G);
end
EXTRA = numel(merged) - archive_size;
merged = DeleteFromRep(merged, EXTRA, 2.5);

end
