function Archive = fair_spend_swaps(Archive, ObjFunc, N, k, S_neg, out_deg, mode)
%FAIR_SPEND_SWAPS  Spend the remaining fair budget on single-node swaps.
% mode is 'random' or 'cost'. 'cost' drops a highest-cost seed and tries one
% of the cheapest non-seeds. The cost vector is g2 of each node, not a fixed
% out-degree. A trial is kept when the old point does not dominate it.
% Calls stop at the shared evaluation cap.
if isempty(Archive)
    return;
end
S_neg = unique(S_neg(:)');
out_deg = out_deg(:)';
while ~fair_budget_stop('full')
    sol = Archive(randi(numel(Archive)));
    seeds = unique(sol.SeedSet(:)', 'stable');
    if numel(seeds) < 1
        break;
    end
    pool = setdiff(1:N, [seeds, S_neg], 'stable');
    if isempty(pool)
        break;
    end
    if strcmpi(mode, 'cost') || strcmpi(mode, 'greedy')
        seedCost = out_deg(seeds);
        hi = find(seedCost == max(seedCost));
        dropAt = hi(randi(numel(hi)));
        poolCost = out_deg(pool);
        [~, order] = sortrows([poolCost(:), (1:numel(pool))']);
        cheap = pool(order(1:min(8, numel(order))));
        addNode = cheap(randi(numel(cheap)));
    else
        dropAt = randi(numel(seeds));
        addNode = pool(randi(numel(pool)));
    end
    trial = seeds;
    trial(dropAt) = addNode;
    trial = unique(trial, 'stable');
    if numel(trial) ~= numel(seeds)
        continue;
    end
    try
        [spread, g2] = ObjFunc(trial);
    catch ME
        if fair_is_budget(ME)
            break;
        end
        rethrow(ME);
    end
    particle = sol;
    particle.SeedSet = trial;
    particle.Cost = [-spread; g2];
    if ~fair_minimizer_dominates(sol.Cost, particle.Cost)
        archiveSize = str2double(strtrim(getenv('MOIM_FAIR_ARCHIVE')));
        if isnan(archiveSize) || archiveSize < 1
            archiveSize = 200;
        end
        Archive = UpdateArchive(Archive, particle, archiveSize);
    end
end
end

function tf = fair_minimizer_dominates(a, b)
a = a(:);
b = b(:);
tf = all(a <= b) && any(a < b);
end
