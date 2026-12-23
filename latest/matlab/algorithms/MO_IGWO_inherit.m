function Archive = MO_IGWO_inherit(ObjFunc, N, k, popSize, archiveSize, S_neg, outDeg)
%MO_IGWO_INHERIT  Grey-wolf leaders stored as seed sets, not score vectors.
% Each offspring keeps nodes shared by at least two of the three leaders,
% fills the rest from their union, then from a uniformly drawn feasible node.
% A child identical to its parent replaces one node uniformly. A child is
% kept when the parent does not dominate it. This file does not call
% MO_IGWO_v3 and does not rank candidates by cost or by the activation frontier.
% It stops at the main share of the fair budget. The remaining evaluations
% belong to the external random-swap control.

S_neg = unique(S_neg(:)');
outDeg = outDeg(:)';
if isempty(fair_budget_state())
    error('MO_IGWO_inherit:Budget', 'MO_IGWO_inherit requires the fair evaluation budget.');
end

Archive = [];
pop = repmat(struct('Position', [], 'SeedSet', [], 'Cost', [inf; inf]), 0, 1);
for i = 1:popSize
    if fair_budget_stop('main')
        break;
    end
    seeds = ih_random_set(N, k, S_neg, outDeg);
    [pop, Archive] = ih_accept_new(pop, Archive, [], seeds, ObjFunc, archiveSize);
end

while ~fair_budget_stop('main') && ~isempty(Archive) && ~isempty(pop)
    leaders = ih_leaders(Archive);
    nPop = numel(pop);
    for i = 1:nPop
        if fair_budget_stop('main')
            break;
        end
        child = ih_child(leaders, pop(i), k, N, S_neg, outDeg);
        [pop, Archive] = ih_accept_new(pop, Archive, i, child, ObjFunc, archiveSize);
        budget = fair_budget_state();
        if mod(budget.count, 500) == 0
            fprintf('MO_IGWO_inherit progress %d, archive %d\n', budget.count, numel(Archive));
        end
    end
end

budget = fair_budget_state();
fprintf('MO_IGWO_inherit archive %d, evaluations %d\n', numel(Archive), budget.count);
end

function [pop, Archive] = ih_accept_new(pop, Archive, parentIndex, seeds, ObjFunc, archiveSize)
try
    [spread, g2] = ObjFunc(seeds);
catch ME
    if fair_is_budget(ME)
        return;
    end
    rethrow(ME);
end
child = ih_particle(seeds, [-spread; g2]);
keep = true;
if ~isempty(parentIndex)
    keep = ~ih_dominates(pop(parentIndex).Cost, child.Cost);
end
if keep
    if isempty(parentIndex)
        pop(end + 1) = child; %#ok<AGROW>
    else
        pop(parentIndex) = child;
    end
    Archive = UpdateArchive(Archive, child, archiveSize);
end
end

function leaders = ih_leaders(Archive)
beta = 4;
leaders = cell(1, 3);
pool = Archive;
for i = 1:3
    if isempty(pool)
        leaders{i} = leaders{i - 1};
    else
        leaders{i} = SelectLeader(pool, beta);
        pool = ih_drop(pool, leaders{i});
    end
end
end

function pool = ih_drop(pool, particle)
if numel(pool) <= 1
    pool = pool([]);
    return;
end
target = sort(particle.SeedSet(:)');
idx = 1;
for i = 1:numel(pool)
    if isequal(sort(pool(i).SeedSet(:)'), target) && isequal(pool(i).Cost(:), particle.Cost(:))
        idx = i;
        break;
    end
end
pool(idx) = [];
end

function child = ih_child(leaders, parent, k, N, S_neg, outDeg)
counts = zeros(1, N);
for i = 1:3
    seeds = unique(leaders{i}.SeedSet(:)', 'stable');
    seeds = seeds(seeds >= 1 & seeds <= N);
    counts(seeds) = counts(seeds) + 1;
end
if ~isempty(S_neg)
    counts(S_neg) = 0;
end
child = [];
for level = 3:-1:2
    pool = find(counts == level);
    if isempty(pool)
        continue;
    end
    pool = pool(randperm(numel(pool)));
    need = k - numel(child);
    take = min(need, numel(pool));
    child = [child, pool(1:take)]; %#ok<AGROW>
    if numel(child) >= k
        break;
    end
end
if numel(child) < k
    pool = find(counts == 1);
    pool = pool(randperm(numel(pool)));
    need = k - numel(child);
    take = min(need, numel(pool));
    if take > 0
        child = [child, pool(1:take)]; %#ok<AGROW>
    end
end
if numel(child) < k
    child = [child, ih_sample(setdiff(1:N, [child, S_neg], 'stable'), ...
        k - numel(child), outDeg)]; %#ok<AGROW>
end
child = unique(child(:)', 'stable');
if numel(child) > k
    child = child(randperm(numel(child), k));
end
parentSet = unique(parent.SeedSet(:)', 'stable');
if isequal(sort(child), sort(parentSet))
    child = ih_replace_one(child, N, S_neg, outDeg);
end
if numel(child) ~= k
    error('MO_IGWO_inherit:Seeds', 'Offspring does not have %d seeds.', k);
end
child = sort(child);
end

function seeds = ih_random_set(N, k, S_neg, outDeg)
pool = setdiff(1:N, S_neg, 'stable');
connected = pool(outDeg(pool) > 0);
if numel(connected) >= k
    pool = connected;
end
if numel(pool) < k
    error('MO_IGWO_inherit:Seeds', 'Fewer than %d feasible nodes.', k);
end
seeds = sort(pool(randperm(numel(pool), k)));
end

function picked = ih_sample(pool, n, outDeg)
picked = [];
if n <= 0 || isempty(pool)
    return;
end
connected = pool(outDeg(pool) > 0);
if numel(connected) >= n
    pool = connected;
end
n = min(n, numel(pool));
picked = pool(randperm(numel(pool), n));
end

function seeds = ih_replace_one(seeds, N, S_neg, outDeg)
if isempty(seeds)
    seeds = ih_random_set(N, 1, S_neg, outDeg);
    return;
end
dropAt = randi(numel(seeds));
kept = seeds;
kept(dropAt) = [];
pool = setdiff(1:N, [kept, S_neg], 'stable');
addNode = ih_sample(pool, 1, outDeg);
if isempty(addNode)
    return;
end
seeds = sort([kept, addNode]);
end

function p = ih_particle(seeds, cost)
p = struct('Position', [], 'SeedSet', [], 'Cost', []);
p.SeedSet = sort(seeds(:)');
p.Cost = cost(:);
p.Position = [];
end

function tf = ih_dominates(a, b)
a = a(:);
b = b(:);
tf = all(a <= b) && any(a < b);
end
