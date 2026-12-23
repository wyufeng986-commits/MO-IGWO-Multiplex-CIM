function [Archive, stats] = MO_IGWO_v4_rev(A_ml, layerWeights, S_neg, g2_cost, k, evalBudget, archiveSize, opts)
%MO_IGWO_V4  Trace-guided discrete multi-objective grey wolf optimizer.
%   Zero per-dataset profile hardcoding; 5 global hyperparameters.
%   Reuses free cascade-trace signals (credit, frontier) from cltm_mc_trace_mex
%   with a single precomputed effective CSR graph, unified CRN seeds, and
%   strict seed-set caching under an exact evaluation budget.
%
%   Inputs:
%     A_ml         - cell array of L sparse/full N x N column-normalized layer
%                    matrices W^(l), or a single pre-weighted N x N matrix.
%     layerWeights - 1 x L positive weights summing to 1 (ignored if A_ml is matrix).
%     S_neg        - vector of competitor seed indices (1-based).
%     g2_cost      - N x 1 (or 1 x N) per-node deployment cost (summed out-degree).
%     k            - protagonist seed budget k_P.
%     evalBudget   - exact maximum number of CLTM evaluations (B).
%     archiveSize  - maximum non-dominated archive size (N_a).
%     opts         - optional struct:
%       .popSize      (default: max(12, min(40, round(0.02 * evalBudget))))
%       .MC           (default: 200)
%       .useAsync     (default: 1)
%       .mcSeeds      (default: fresh uint32(MC, 1) shared across entire run)
%       .wLeaders     (default: [0.5, 0.3, 0.2])
%       .Kcand        (default: 16)
%       .pCrossRange  (default: [0.65, 0.30])
%       .useTrace     (default: true)   % ablation flag
%       .useCrossover (default: true)   % ablation flag
%       .useHVGap     (default: true)   % ablation flag
%
%   Outputs:
%     Archive - struct array sorted by g2 ascending, each with:
%               .SeedSet (1 x k), .Cost ([-f1; f2]), .Position (1 x N binary)
%     stats   - struct with .evals, .cacheHits, .mcSeeds, .runtime_s

tStart = tic;
if nargin < 8 || isempty(opts), opts = struct(); end
cfg = parse_opts(opts, evalBudget);

% --- 1. Precompute effective matrix, CSR, and static 1-hop residual prior ---
A_eff = build_effective_matrix(A_ml, layerWeights);
N = size(A_eff, 1);
S_neg = unique(S_neg(:)');
g2_cost = double(g2_cost(:)');
availMask = true(1, N);
availMask(S_neg) = false;
avail = find(availMask);
connMask = availMask & (g2_cost > 0);
conn = find(connMask);
if numel(conn) < k
    conn = avail;
end

[rp, ci, av] = sparse_to_csr(A_eff);
useMex = (exist('cltm_mc_trace_mex', 'file') == 3);
if ~useMex
    warning('MO_IGWO_v4:NoMex', ...
        'cltm_mc_trace_mex not found; falling back to slow MATLAB CLTM kernel.');
end

% Static 1-hop residual reach & cost-efficiency (zero MC cost)
r0 = ones(1, N);
r0_raw = full(sum(A_eff(:, availMask), 2))';
r0 = r0 + r0_raw;
r0(~availMask) = 0;
e0 = r0 ./ (g2_cost + 1.0);
e0(~availMask) = 0;

dMax = max(g2_cost(avail));
if dMax > 0, dNorm = g2_cost / dMax; else, dNorm = zeros(1, N); end
rMax = max(r0(avail));
if rMax > 0, rNorm = r0 / rMax; else, rNorm = ones(1, N); end
dNorm(~availMask) = 1;
rNorm(~availMask) = 0;

if isempty(cfg.mcSeeds)
    mcSeeds = uint32(randi([1, intmax('int32') - 1], cfg.MC, 1));
else
    mcSeeds = uint32(cfg.mcSeeds(:));
end

% State
cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
evals = 0;
cacheHits = 0;
swapAttempts = 0;
swapAccepted = 0;
swapFrontierSum = 0;
swapFrontierCnt = 0;
logSteps = sort(unique(cfg.logSteps(:)'));
logIdx = 1;
logHistory = struct('evals', {}, 'SeedSets', {}, 'Costs', {});
Archive = struct('SeedSet', {}, 'Cost', {}, 'Position', {}, 'key', {});

    function maybe_log()
        while logIdx <= numel(logSteps) && evals >= logSteps(logIdx)
            if ~isempty(Archive)
                ss = vertcat(Archive.SeedSet);
                cc = horzcat(Archive.Cost)'; % n x 2: [-sigma_P, g2]
            else
                ss = zeros(0, k);
                cc = zeros(0, 2);
            end
            logHistory(end+1) = struct('evals', evals, 'SeedSets', ss, 'Costs', cc); %#ok<AGROW>
            logIdx = logIdx + 1;
        end
    end

    function [info, isNew] = eval_seedset(seeds)
        seeds = sort(unique(seeds(:)'));
        if numel(seeds) ~= k
            seeds = repair_seedset(seeds, k, avail, conn, availMask, e0);
        end
        key = sprintf('%d,', seeds);
        if isKey(cache, key)
            info = cache(key);
            cacheHits = cacheHits + 1;
            isNew = false;
            return;
        end
        isNew = true;
        evals = evals + 1;
        info = run_cltm_eval(rp, ci, av, A_eff, N, seeds, S_neg, g2_cost, ...
            cfg.useAsync, mcSeeds, useMex);
        info.key = key;
        cache(key) = info;
    end

% --- 2. Cap-free stratified initialization ---
if isfield(opts, 'initSets') && ~isempty(opts.initSets)
    initSets = opts.initSets;
else
    initSets = build_init_population(cfg.popSize, k, avail, conn, g2_cost, dNorm, rNorm, r0, e0);
end
for i = 1:size(initSets, 1)
    if evals >= evalBudget, break; end
    [info, isNew] = eval_seedset(initSets(i, :));
    if isNew
        Archive = insert_archive_2d(Archive, info, archiveSize, N);
        maybe_log();
    end
end

% --- 3. Main budget-controlled loop ---
while evals < evalBudget && ~isempty(Archive)
    rho = evals / max(1, evalBudget);
    pCross = cfg.pCrossRange(1) - (cfg.pCrossRange(1) - cfg.pCrossRange(2)) * rho;

    [idxA, idxB, idxD, dir] = select_leaders_hvgap(Archive, cfg.useHVGap, cfg.pLongRange);
    infoA = cache(Archive(idxA).key);
    infoB = cache(Archive(idxB).key);
    infoD = cache(Archive(idxD).key);

    cand = [];
    lastAddFr = NaN;
    for attempt = 1:10
        if cfg.useCrossover && numel(Archive) >= 2 && rand() < pCross
            trial = gwo_set_crossover(infoA, infoB, infoD, k, dir, ...
                g2_cost, conn, e0, cfg.wLeaders, cfg.useCredit);
            [trial, addFr] = trace_swap(trial, infoA, dir, avail, conn, g2_cost, ...
                r0, e0, cfg.Kcand, cfg.useCredit, cfg.useFrontier, false);
        else
            [trial, addFr] = trace_swap(infoA.seeds, infoA, dir, avail, conn, g2_cost, ...
                r0, e0, cfg.Kcand, cfg.useCredit, cfg.useFrontier, true);
        end
        trial = sort(unique(trial(:)'));
        if numel(trial) ~= k
            trial = repair_seedset(trial, k, avail, conn, availMask, e0);
        end
        tKey = sprintf('%d,', trial);
        if ~isKey(cache, tKey)
            cand = trial;
            lastAddFr = addFr;
            break;
        end
        cacheHits = cacheHits + 1;
    end

    if isempty(cand)
        % Fallback: fresh random single/double swap from a random archive member
        base = Archive(randi(numel(Archive))).SeedSet;
        cand = random_k_swap(base, min(2, k), avail, conn);
        cand = sort(unique(cand(:)'));
        if numel(cand) ~= k
            cand = repair_seedset(cand, k, avail, conn, availMask, e0);
        end
        if isKey(cache, sprintf('%d,', cand))
            % Draw a completely fresh connected subset to avoid infinite stalls
            cand = sort(conn(randperm(numel(conn), min(k, numel(conn)))));
            if numel(cand) ~= k
                cand = repair_seedset(cand, k, avail, conn, availMask, e0);
            end
        end
    end

    [childInfo, isNew] = eval_seedset(cand);
    if isNew
        swapAttempts = swapAttempts + 1;
        if ~isnan(lastAddFr)
            swapFrontierSum = swapFrontierSum + lastAddFr;
            swapFrontierCnt = swapFrontierCnt + 1;
        end
        Archive = insert_archive_2d(Archive, childInfo, archiveSize, N);
        if ~isempty(Archive) && any(strcmp({Archive.key}, childInfo.key))
            swapAccepted = swapAccepted + 1;
        end
        maybe_log();
    elseif evals >= evalBudget
        break;
    end
end

% Strip internal key field for compatibility with existing archive utilities
if ~isempty(Archive)
    Archive = rmfield(Archive, 'key');
else
    Archive = struct('SeedSet', {}, 'Cost', {}, 'Position', {});
end

stats = struct();
stats.evals = evals;
stats.cacheHits = cacheHits;
stats.archiveSize = numel(Archive);
stats.mcSeeds = mcSeeds;
stats.runtime_s = toc(tStart);
stats.swapAttempts = swapAttempts;
stats.swapAccepted = swapAccepted;
stats.swapAcceptRate = swapAccepted / max(1, swapAttempts);
stats.swapFrontierMean = swapFrontierSum / max(1, swapFrontierCnt);
stats.logHistory = logHistory;
end

% =========================================================================
% Helpers
% =========================================================================

function cfg = parse_opts(opts, evalBudget)
cfg.popSize = max(12, min(40, round(0.02 * evalBudget)));
cfg.MC = 200;
cfg.useAsync = 1;
cfg.mcSeeds = [];
cfg.wLeaders = [0.5, 0.3, 0.2];
cfg.Kcand = 16;
cfg.pCrossRange = [0.65, 0.30];
cfg.pLongRange = 0.25;
cfg.useTrace = true;
cfg.useCredit = [];
cfg.useFrontier = [];
cfg.logSteps = [];
cfg.useCrossover = true;
cfg.useHVGap = true;
fn = fieldnames(opts);
for i = 1:numel(fn)
    if isfield(cfg, fn{i}) && ~isempty(opts.(fn{i}))
        cfg.(fn{i}) = opts.(fn{i});
    end
end
if isempty(cfg.useCredit), cfg.useCredit = cfg.useTrace; end
if isempty(cfg.useFrontier), cfg.useFrontier = cfg.useTrace; end
cfg.wLeaders = cfg.wLeaders(:)' / sum(cfg.wLeaders);
cfg.MC = round(cfg.MC);
cfg.Kcand = max(2, round(cfg.Kcand));
cfg.popSize = max(3, round(cfg.popSize));
end

function A_eff = build_effective_matrix(A_ml, layerWeights)
if ~iscell(A_ml)
    A_eff = sparse(double(A_ml));
    return;
end
L = numel(A_ml);
if isempty(layerWeights)
    w = ones(1, L) / L;
else
    w = double(layerWeights(:)');
    w = w / sum(w);
end
A_eff = w(1) * sparse(double(A_ml{1}));
for l = 2:L
    A_eff = A_eff + w(l) * sparse(double(A_ml{l}));
end
end

function [rp, ci, av] = sparse_to_csr(A)
n = size(A, 1);
[r, c, v] = find(A);
if isempty(r)
    rp = zeros(n + 1, 1, 'int32');
    ci = zeros(0, 1, 'int32');
    av = zeros(0, 1);
    return;
end
[r, ord] = sort(r);
c = c(ord);
v = v(ord);
rp = zeros(n + 1, 1, 'int32');
rp(2:end) = int32(accumarray(r, 1, [n, 1]));
rp = int32(cumsum(double(rp)));
ci = int32(c - 1);
av = double(v);
end

function info = run_cltm_eval(rp, ci, av, A_eff, N, seeds, S_neg, g2_cost, useAsync, mcSeeds, useMex)
if useMex
    seed_state = zeros(N, 1);
    seed_state(seeds) = 1;
    seed_state(S_neg) = -1;
    [pos, ~, credit, frontier] = cltm_mc_eval(rp, ci, av, seed_state, double(useAsync), mcSeeds);
    info.seeds = seeds(:)';
    info.f1 = mean(pos);
    info.f2 = sum(g2_cost(info.seeds));
    info.Cost = [-info.f1; info.f2];
    info.credit = credit(:)';
    info.frontier = frontier(:)';
else
    % Pure MATLAB fallback (synchronous, deterministic per mcSeeds)
    nMC = numel(mcSeeds);
    posCount = 0;
    credit = zeros(1, N);
    frontier = zeros(1, N);
    At = A_eff';
    for m = 1:nMC
        rng(double(mcSeeds(m)), 'twister');
        th = rand(N, 1);
        st = zeros(N, 1);
        st(seeds) = 1;
        st(S_neg) = -1;
        parent = zeros(N, 1);
        for pass = 1:N
            inP = At * double(st == 1);
            inN = At * double(st == -1);
            inact = (st == 0);
            cp = inact & (inP >= th);
            cn = inact & (inN >= th);
            newP = cp & (~cn | inP > inN);
            newN = cn & (~cp | inN > inP);
            tie = cp & cn & (inP == inN);
            if any(tie)
                fl = rand(sum(tie), 1) > 0.5;
                tIdx = find(tie);
                newP(tIdx(fl)) = true;
                newN(tIdx(~fl)) = true;
            end
            if ~any(newP) && ~any(newN), break; end
            npIdx = find(newP);
            for z = 1:numel(npIdx)
                u = npIdx(z);
                [inSrc, ~, wv] = find(A_eff(:, u));
                mask = (st(inSrc) == 1);
                if any(mask)
                    inSrc = inSrc(mask); wv = wv(mask);
                    [~, bi] = max(wv);
                    parent(u) = inSrc(bi);
                end
            end
            st(newP) = 1;
            st(newN) = -1;
        end
        posIdx = find(st == 1);
        posCount = posCount + numel(posIdx);
        for z = 1:numel(posIdx)
            x = posIdx(z);
            while parent(x) > 0
                x = parent(x);
            end
            credit(x) = credit(x) + 1;
        end
        inP = At * double(st == 1);
        frontier((st == 0) & (inP > 0)) = frontier((st == 0) & (inP > 0)) + 1;
    end
    info.seeds = seeds(:)';
    info.f1 = posCount / nMC;
    info.f2 = sum(g2_cost(info.seeds));
    info.Cost = [-info.f1; info.f2];
    info.credit = credit / nMC;
    info.frontier = frontier / nMC;
end
end

function initSets = build_init_population(popSize, k, avail, conn, g2_cost, dNorm, rNorm, r0, e0)
initSets = zeros(popSize, k);
idx = 0;

% Anchor 1: minimum-cost seed set (automatically reaches g2=0 when isolates >= k)
if idx < popSize
    idx = idx + 1;
    [~, ord] = sort(g2_cost(avail), 'ascend');
    initSets(idx, :) = sort(avail(ord(1:k)));
end
% Anchor 2: maximum 1-hop residual reach
if idx < popSize
    idx = idx + 1;
    [~, ord] = sort(r0(conn), 'descend');
    initSets(idx, :) = sort(conn(ord(1:k)));
end
% Anchor 3: maximum static cost-efficiency
if idx < popSize
    idx = idx + 1;
    [~, ord] = sort(e0(conn), 'descend');
    initSets(idx, :) = sort(conn(ord(1:k)));
end

rem = popSize - idx;
nEff = floor(rem / 3);
nSweep = floor(rem / 3);
nRand = rem - nEff - nSweep;

% Efficiency-biased on available nodes
for i = 1:nEff
    idx = idx + 1;
    initSets(idx, :) = sort(weighted_sample_no_replace(avail, e0(avail) + 1e-6, k));
end
% Scalarized sweep across cost-reach trade-off
for i = 1:nSweep
    idx = idx + 1;
    lam = (i - 0.5) / max(1, nSweep);
    sc = lam * rNorm(avail) + (1 - lam) * (1 - dNorm(avail)) + 1e-3;
    initSets(idx, :) = sort(weighted_sample_no_replace(avail, sc, k));
end
% Uniform random on connected available nodes
for i = 1:nRand
    idx = idx + 1;
    initSets(idx, :) = sort(conn(randperm(numel(conn), k)));
end
end

function [idxA, idxB, idxD, dir] = select_leaders_hvgap(Archive, useHVGap, pLongRange)
m = numel(Archive);
if m == 1
    idxA = 1; idxB = 1; idxD = 1;
    dir = pick_random_dir();
    return;
end
if ~useHVGap
    idxA = randi(m);
    idxB = randi(m);
    if m >= 2
        while idxB == idxA, idxB = randi(m); end
    end
    idxD = randi(m);
    dir = pick_random_dir();
    return;
end

costs = [Archive.Cost];  % 2 x m, sorted by g2 ascending (f1 ascending)
f1 = -costs(1, :);
g2 = costs(2, :);
fSpan = max(f1(end) - f1(1), 1e-6);
gSpan = max(g2(end) - g2(1), 1e-6);
fn = (f1 - f1(1)) / fSpan;
gn = (g2 - g2(1)) / gSpan;

% m + 1 gaps: [left-boundary, interior 1..m-1, right-boundary]
w = zeros(1, m + 1);
w(1) = 0.25 * (0.2 + fn(1));
for j = 1:(m - 1)
    w(j + 1) = max(0, gn(j + 1) - gn(j)) * max(0, fn(j + 1) - fn(j));
end
w(m + 1) = 0.25 * (0.2 + (1 - gn(m)));
w = w + 0.05 * max(max(w), 1e-6);
gIdx = roulette_index(w);

if gIdx == 1
    idxA = 1;
    idxB = min(2, m);
    dir = 'left';
elseif gIdx == m + 1
    idxA = m;
    idxB = max(1, m - 1);
    dir = 'right';
else
    j = gIdx - 1;
    if rand() < 0.5
        idxA = j; idxB = j + 1;
    else
        idxA = j + 1; idxB = j;
    end
    dir = 'mid';
end

if m >= 3
    % With probability pLongRange, pair alpha with a distant archive member for long-range recombination
    if rand() < pLongRange
        candsB = setdiff(1:m, idxA);
        idxB = candsB(randi(numel(candsB)));
    end
    others = setdiff(1:m, [idxA, idxB]);
    idxD = others(randi(numel(others)));
else
    idxD = idxB;
end
end

function child = gwo_set_crossover(infoA, infoB, infoD, k, dir, g2_cost, conn, e0, wL, useTrace)
sA = infoA.seeds; sB = infoB.seeds; sD = infoD.seeds;
U = unique([sA, sB, sD]);

% Consensus score weighted by (w_alpha, w_beta, w_delta) and trace credit
scores = zeros(1, numel(U));
leaders = {infoA, infoB, infoD};
for li = 1:3
    inf = leaders{li};
    [tf, loc] = ismember(U, inf.seeds);
    if ~any(tf), continue; end
    if useTrace
        cr = inf.credit(inf.seeds);
        if strcmp(dir, 'left')
            cr = cr ./ (g2_cost(inf.seeds) + 1.0);
        end
        cMax = max(cr);
        if cMax > 0, cr = cr / cMax; else, cr = ones(size(cr)); end
        mult = 0.5 + 0.5 * cr(loc(tf));
    else
        mult = 1.0;
    end
    scores(tf) = scores(tf) + wL(li) * mult;
end

% Keep intersection core of alpha & beta up to floor(0.7 * k)
core = intersect(sA, sB);
maxCore = max(0, floor(0.7 * k));
if numel(core) > maxCore
    [~, locC] = ismember(core, U);
    [~, ord] = sort(scores(locC), 'descend');
    core = core(ord(1:maxCore));
end

need = k - numel(core);
if need == 0
    child = core;
    return;
end

[remNodes, remIdx] = setdiff(U, core, 'stable');
if numel(remNodes) >= need
    picked = weighted_sample_no_replace(remNodes, scores(remIdx) + 1e-6, need);
    child = [core, picked];
else
    child = [core, remNodes];
    stillNeed = k - numel(child);
    extra = setdiff(conn, child, 'stable');
    if numel(extra) >= stillNeed
        child = [child, weighted_sample_no_replace(extra, e0(extra) + 1e-6, stillNeed)];
    end
end
end

function [trial, addFr] = trace_swap(seeds, info, dir, avail, conn, g2_cost, r0, e0, Kcand, useCredit, useFrontier, isStandalone)
trial = seeds(:)';
addFr = NaN;
k = numel(trial);
if k < 1, return; end

% Select swap mode according to target gap direction
r = rand();
if strcmp(dir, 'left')
    if r < 0.70, mode = 'left'; elseif r < 0.85, mode = 'right'; else, mode = 'explore'; end
elseif strcmp(dir, 'right')
    if r < 0.15, mode = 'left'; elseif r < 0.85, mode = 'right'; else, mode = 'explore'; end
else
    if r < 0.40, mode = 'left'; elseif r < 0.80, mode = 'right'; else, mode = 'explore'; end
end
if ~isStandalone && rand() < 0.35
    mode = 'explore';
end

if strcmp(mode, 'explore')
    trial = random_k_swap(trial, 1, avail, conn);
    return;
end

% Choose seed to drop (truncated top-Kcand worst roulette)
if useCredit && isfield(info, 'credit') && ~isempty(info.credit)
    cr = info.credit(trial);
    if strcmp(mode, 'left')
        val = cr ./ (g2_cost(trial) + 1.0);
    else
        val = cr;
    end
else
    if strcmp(mode, 'left')
        val = e0(trial);
    else
        val = r0(trial);
    end
end
[~, ord] = sort(val, 'ascend');
mDrop = min(Kcand, k);
dropCand = ord(1:mDrop);
dropW = 1 ./ (val(dropCand) + 1e-3);
dropAt = dropCand(roulette_index(dropW));
dropNode = trial(dropAt);

% Choose candidate node to add
pool = setdiff(avail, trial, 'stable');
if isempty(pool), return; end

if strcmp(mode, 'left')
    cheaper = pool(g2_cost(pool) < g2_cost(dropNode));
    if ~isempty(cheaper)
        pool = cheaper;
    end
    if useFrontier && isfield(info, 'frontier') && ~isempty(info.frontier)
        sc = (info.frontier(pool) + 0.25) .* e0(pool);
    else
        sc = e0(pool);
    end
else
    if useFrontier && isfield(info, 'frontier') && ~isempty(info.frontier)
        sc = (info.frontier(pool) + 0.25) .* r0(pool);
    else
        sc = r0(pool);
    end
end

[~, ord] = sort(sc, 'descend');
mAdd = min(Kcand, numel(pool));
addCand = pool(ord(1:mAdd));
addNode = addCand(roulette_index(sc(ord(1:mAdd)) + 1e-6));
if isfield(info, 'frontier') && ~isempty(info.frontier)
    addFr = info.frontier(addNode);
end
trial(dropAt) = addNode;
end

function trial = random_k_swap(seeds, nSwaps, avail, conn)
trial = seeds(:)';
k = numel(trial);
for s = 1:nSwaps
    dropAt = randi(k);
    if rand() < 0.90
        pool = setdiff(conn, trial, 'stable');
    else
        pool = setdiff(avail, trial, 'stable');
    end
    if isempty(pool)
        pool = setdiff(avail, trial, 'stable');
    end
    if isempty(pool), break; end
    trial(dropAt) = pool(randi(numel(pool)));
end
end

function seeds = repair_seedset(seeds, k, avail, conn, availMask, e0)
seeds = unique(seeds(seeds >= 1 & seeds <= numel(availMask) & availMask(seeds)));
if numel(seeds) > k
    seeds = seeds(1:k);
elseif numel(seeds) < k
    pool = setdiff(conn, seeds, 'stable');
    if numel(pool) < k - numel(seeds)
        pool = setdiff(avail, seeds, 'stable');
    end
    need = k - numel(seeds);
    seeds = [seeds, weighted_sample_no_replace(pool, e0(pool) + 1e-6, need)];
end
seeds = sort(seeds(:)');
end

function Archive = insert_archive_2d(Archive, info, archiveSize, N)
cNew = info.Cost(:);  % [-f1; f2]
m = numel(Archive);
tol = 1e-9;

if m > 0
    costs = [Archive.Cost];
    % Reject if dominated by or identical to any existing point
    domBy = (costs(1, :) <= cNew(1) + tol) & (costs(2, :) <= cNew(2) + tol);
    if any(domBy)
        return;
    end
    % Remove existing points dominated by cNew
    domOld = (cNew(1) <= costs(1, :) + tol) & (cNew(2) <= costs(2, :) + tol);
    if any(domOld)
        Archive = Archive(~domOld);
    end
end

p = struct();
p.SeedSet = info.seeds;
p.Cost = cNew;
pos = zeros(1, N);
pos(info.seeds) = 1;
p.Position = pos;
p.key = info.key;

if isempty(Archive)
    Archive = p;
    return;
end
Archive = [Archive, p];
costs = [Archive.Cost];
[~, ord] = sort(costs(2, :), 'ascend');
Archive = Archive(ord);

% Prune by smallest 2D crowding distance while preserving both extremes
while numel(Archive) > archiveSize
    costs = [Archive.Cost];
    mm = numel(Archive);
    f1 = -costs(1, :);
    g2 = costs(2, :);
    fn = (f1 - f1(1)) / max(f1(end) - f1(1), 1e-9);
    gn = (g2 - g2(1)) / max(g2(end) - g2(1), 1e-9);
    crowd = inf(1, mm);
    for j = 2:(mm - 1)
        crowd(j) = (gn(j + 1) - gn(j - 1)) + (fn(j + 1) - fn(j - 1));
    end
    [~, rmIdx] = min(crowd);
    Archive(rmIdx) = [];
end
end

function chosen = weighted_sample_no_replace(pool, weights, m)
pool = pool(:)';
weights = double(weights(:)');
weights = max(weights, 0);
n = numel(pool);
m = min(m, n);
if m == n
    chosen = pool;
    return;
end
if sum(weights) <= 0
    chosen = pool(randperm(n, m));
    return;
end
% Efraimidis-Spirakis weighted reservoir sampling without replacement
u = max(rand(1, n), realmin);
keys = u .^ (1 ./ weights);
[~, ord] = sort(keys, 'descend');
chosen = pool(ord(1:m));
end

function idx = roulette_index(w)
w = max(double(w(:)'), 0);
s = sum(w);
if s <= 0
    idx = randi(numel(w));
    return;
end
r = rand() * s;
c = cumsum(w);
idx = find(c >= r, 1, 'first');
if isempty(idx), idx = numel(w); end
end

function d = pick_random_dir()
r = rand();
if r < 1/3, d = 'left'; elseif r < 2/3, d = 'right'; else, d = 'mid'; end
end
