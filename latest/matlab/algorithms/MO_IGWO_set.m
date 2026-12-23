function Archive = MO_IGWO_set(A_ml, S_neg, g2_cost, k, N, popSize, archiveSize, cltmOpts, MC)
%MO_IGWO_SET  Seed-set search. One marginal replacement per offspring.
% The parent evaluation already paid for the Monte Carlo trials. Those trials
% record how many positive nodes trace back to each seed, and which inactive
% nodes sit next to the positive cascade. The child keeps the other seeds,
% drops a lowest-credit seed, and adds one frontier node. Parent and child
% are compared on the same thresholds. The old point must not dominate the
% new one. This file does not call MO_IGWO_v3.

if nargin < 9 || isempty(MC)
    MC = 200;
end
MC = round(MC);
S_neg = unique(S_neg(:)');
g2_cost = g2_cost(:)';
if exist('cltm_mc_trace_mex', 'file') ~= 3
    error('MO_IGWO_set:NoMex', 'Compile cltm_mc_trace_mex before MO_IGWO_set.');
end

cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
Archive = [];
for i = 1:popSize
    if set_budget_full()
        break;
    end
    seeds = set_initial_seeds(N, k, S_neg, g2_cost);
    info = set_evaluate(A_ml, seeds, S_neg, g2_cost, set_fresh_seeds(MC), cltmOpts);
    cache(set_key(info.seeds)) = info;
    Archive = UpdateArchive(Archive, set_particle(info), archiveSize);
end

stall = 0;
while ~set_budget_full() && ~isempty(Archive)
    parent = Archive(randi(numel(Archive)));
    key = set_key(parent.SeedSet);
    if ~isKey(cache, key)
        if set_budget_full()
            break;
        end
        info = set_evaluate(A_ml, parent.SeedSet, S_neg, g2_cost, set_fresh_seeds(MC), cltmOpts);
        cache(key) = info;
    else
        info = cache(key);
    end
    child = set_propose(info, N, k, S_neg);
    if isempty(child) || strcmp(set_key(child), key)
        stall = stall + 1;
        if stall > 40
            break;
        end
        continue;
    end
    stall = 0;
    if set_budget_full()
        break;
    end
    childInfo = set_evaluate(A_ml, child, S_neg, g2_cost, info.mcSeeds, cltmOpts);
    cache(set_key(childInfo.seeds)) = childInfo;
    if ~set_dominates(info.Cost, childInfo.Cost)
        Archive = UpdateArchive(Archive, set_particle(childInfo), archiveSize);
    end
end
fprintf('MO_IGWO_set archive %d, evaluations %d\n', numel(Archive), fair_budget_state().count);
end

function tf = set_budget_full()
budget = fair_budget_state();
tf = isempty(budget) || budget.count >= budget.limit;
end

function info = set_evaluate(A_ml, seeds, S_neg, g2_cost, mcSeeds, cltmOpts)
budget = fair_budget_state();
if isempty(budget)
    error('MO_IGWO_set:Budget', 'MO_IGWO_set requires the fair evaluation budget.');
end
if budget.count >= budget.limit
    error('MO_IGWO_set:Budget', 'Evaluation cap already reached.');
end
budget.tick();
info = cltm_trace_eval(A_ml, seeds, S_neg, g2_cost, mcSeeds, cltmOpts);
end

function seeds = set_fresh_seeds(MC)
seeds = uint32(randi([1, intmax('int32') - 1], MC, 1));
end

function key = set_key(seeds)
seeds = sort(seeds(:)');
key = sprintf('%d,', seeds);
end

function p = set_particle(info)
p = struct('Position', [], 'SeedSet', [], 'Cost', []);
p.SeedSet = info.seeds;
p.Cost = info.Cost;
p.Position = zeros(1, numel(info.credit));
p.Position(info.seeds) = 1;
end

function seeds = set_initial_seeds(N, k, S_neg, g2_cost)
pool = setdiff(1:N, S_neg, 'stable');
connected = pool(g2_cost(pool) > 0);
if numel(connected) >= k
    pool = connected;
end
pick = pool(randperm(numel(pool), min(k, numel(pool))));
seeds = ensure_unique_seedset(pick, k, N, S_neg, g2_cost);
end

function child = set_propose(info, N, k, S_neg)
seeds = info.seeds(:)';
if numel(seeds) < 1
    child = [];
    return;
end
credit = info.credit(seeds);
lowest = find(credit <= min(credit) + 1e-12);
dropAt = lowest(randi(numel(lowest)));
blocked = [seeds, S_neg];
pool = setdiff(1:N, blocked, 'stable');
if isempty(pool)
    child = [];
    return;
end
score = info.frontier(pool);
best = find(score >= max(score) - 1e-12 & score > 0);
if isempty(best)
    addNode = pool(randi(numel(pool)));
else
    addNode = pool(best(randi(numel(best))));
end
trial = seeds;
trial(dropAt) = addNode;
trial = unique(trial, 'stable');
if numel(trial) ~= k
    child = [];
    return;
end
child = trial;
end

function tf = set_dominates(x, y)
tf = all(x <= y) && any(x < y);
end
