function refData = build_reference_front(dsName, B_ref, nRepPerAlg, R_train, R_ref, refSeedBase)
%BUILD_REFERENCE_FRONT  Independent high-budget multi-algorithm empirical reference front.
%   Uses completely separate random seeds from the 30 main runs, pooling
%   MO_IGWO_v4, DiscreteNSGA2 (internal), and RandomSwap (internal), then
%   re-evaluating all unique candidate ND solutions on an independent R_ref stream.
if nargin < 2 || isempty(B_ref), B_ref = 6000; end
if nargin < 3 || isempty(nRepPerAlg), nRepPerAlg = 3; end
if nargin < 4 || isempty(R_train), R_train = 200; end
if nargin < 5 || isempty(R_ref), R_ref = 1000; end
if nargin < 6 || isempty(refSeedBase), refSeedBase = 20268800; end

net = load_network_revised(dsName);
outDir = fullfile(fileparts(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))))), 'MO_IGWO_Project', 'Revised', 'Results', 'reference_fronts');
if ~isfolder(outDir), mkdir(outDir); end
matOut = fullfile(outDir, sprintf('%s_ref.mat', dsName));
if isfile(matOut)
    fprintf('[REF] %s already exists, loading cached %s\n', dsName, matOut);
    tmp = load(matOut, 'refData'); refData = tmp.refData; return;
end

fprintf('[REF] Building Empirical Reference Front for %s (N=%d, k=%d, B_ref=%d, %d reps x 3 algs)...\n', ...
    dsName, net.N, net.kP, B_ref, nRepPerAlg);
t0 = tic;

% Build 3*nRepPerAlg independent tasks (algId 1=MO_IGWO_v4, 2=D_NSGAII, 3=RandomSwap)
tasks = [];
for r = 1:nRepPerAlg
    for a = 1:3
        tasks(end+1, :) = [r, a]; %#ok<AGROW>
    end
end
nT = size(tasks, 1);
archSeeds = cell(nT, 1);

dsHash = sum(double(dsName)) * 131;
for ti = 1:nT
    r = tasks(ti, 1);
    a = tasks(ti, 2);
    seed = refSeedBase + dsHash + 1000 * r + 17 * a;
    rng(seed, 'twister');
    mcS = uint32(randi([1, intmax('int32') - 1], R_train, 1));
    initSets = make_shared_init_revised(net, 40);
    if a == 1
        opts = struct('popSize', 40, 'MC', R_train, 'mcSeeds', mcS, 'useAsync', 1, 'initSets', initSets);
        [A, ~] = MO_IGWO_v4(net.A_ml, net.w_l, net.S_neg, net.out_deg, net.kP, B_ref, 200, opts);
    elseif a == 2
        A = local_dnsga2(net, initSets, B_ref, 200, mcS);
    else
        A = local_rswap(net, initSets, B_ref, 200, mcS);
    end
    S = zeros(numel(A), net.kP);
    for j = 1:numel(A), S(j, :) = sort(A(j).SeedSet(:)'); end
    archSeeds{ti} = S;
end

allS = vertcat(archSeeds{:});
allS = unique(allS, 'rows');
fprintf('[REF] %s: %d unique pooled ND seed sets -> re-evaluating on R_ref=%d...\n', dsName, size(allS, 1), R_ref);

rng(20269901, 'twister');
mcRef = uint32(randi([1, intmax('int32') - 1], R_ref, 1));
nU = size(allS, 1);
sigP = zeros(nU, 1); sigN = zeros(nU, 1);
g2_all = sum(net.out_deg(allS), 2);
N = net.N; rp = net.rp; ci = net.ci; av = net.av; S_neg = net.S_neg;
for i = 1:nU
    st = zeros(N, 1); st(S_neg) = -1; st(allS(i, :)) = 1;
    [p, n] = cltm_mc_trace_mex(rp, ci, av, st, 1.0, mcRef);
    sigP(i) = mean(p);
    sigN(i) = mean(n);
end

F_min = [-sigP, g2_all];
[~, idxKeep] = pareto_nd_2d(F_min);
ref_F_min = F_min(idxKeep, :);
ref_sigN = sigN(idxKeep);
ref_seeds = allS(idxKeep, :);
ref_F_norm = normalize_objectives(ref_F_min, net.N, net.C_min, net.C_max);
ref_hv = calculate_HV(ref_F_norm, [1.05, 1.05]);
elapsed = toc(t0);

fprintf('[REF] %s done in %.1f s | Empirical RF size = %d | Fixed-bound HV = %.6f | max sigma_P = %.3f\n', ...
    dsName, elapsed, size(ref_F_min, 1), ref_hv, -min(ref_F_min(:,1)));

refData = struct();
refData.dataset = dsName;
refData.type = 'independent_empirical_reference_front';
refData.B_ref = B_ref;
refData.nRepPerAlg = nRepPerAlg;
refData.algorithms = {'MO_IGWO_v4','D_NSGAII_ref','RandomSwap_ref'};
refData.R_train = R_train;
refData.R_ref = R_ref;
refData.refSeedBase = refSeedBase;
refData.evalSeed = 20269901;
refData.n_pooled_unique = nU;
refData.N = net.N; refData.kP = net.kP; refData.C_min = net.C_min; refData.C_max = net.C_max;
refData.S_neg = net.S_neg;
refData.F_min = ref_F_min;
refData.F_norm = ref_F_norm;
refData.sigma_P = -ref_F_min(:, 1);
refData.sigma_N = ref_sigN;
refData.g2 = ref_F_min(:, 2);
refData.seeds = ref_seeds;
refData.hv_fixed = ref_hv;
refData.elapsed_s = elapsed;

save(matOut, 'refData');

seedStr = cell(size(ref_seeds, 1), 1);
for i = 1:size(ref_seeds, 1)
    seedStr{i} = strjoin(string(sort(ref_seeds(i, :))), ';');
end
T = table(refData.sigma_P, refData.sigma_N, refData.g2, ref_F_norm(:,1), ref_F_norm(:,2), seedStr, ...
    'VariableNames', {'sigma_P','sigma_N','g2','f1_norm','f2_norm','seeds'});
writetable(T, fullfile(outDir, sprintf('%s_ref.csv', dsName)));
end

function A = local_dnsga2(net, initSets, budget, archiveSize, mcS)
cache = containers.Map('KeyType','char','ValueType','any');
avail = net.U; k = net.kP; N = net.N;
evals = 0;
    function info = ev(s)
        s = sort(unique(s(:)'));
        key = sprintf('%d,', s);
        if isKey(cache, key), info = cache(key); return; end
        evals = evals + 1;
        st = zeros(N, 1); st(net.S_neg) = -1; st(s) = 1;
        p = cltm_mc_trace_mex(net.rp, net.ci, net.av, st, 1.0, mcS);
        info = struct('SeedSet', s, 'Cost', [-mean(p); sum(net.out_deg(s))]);
        cache(key) = info;
    end
popSize = size(initSets, 1);
pop = struct('SeedSet', {}, 'Cost', {});
for i = 1:popSize
    if evals >= budget, break; end
    pop(end+1) = ev(initSets(i, :)); %#ok<AGROW>
end
while evals < budget
    C = [pop.Cost]';
    [ranks, crowd] = local_nd_crowd(C);
    off = struct('SeedSet', {}, 'Cost', {});
    while numel(off) < popSize && evals < budget
        p1 = pop(local_tourn(ranks, crowd));
        p2 = pop(local_tourn(ranks, crowd));
        core = intersect(p1.SeedSet, p2.SeedSet);
        sym = setdiff(union(p1.SeedSet, p2.SeedSet), core);
        need = k - numel(core);
        if numel(sym) >= need
            ch = [core, sym(randperm(numel(sym), need))];
        else
            rem = setdiff(avail, [core, sym]);
            ch = [core, sym, rem(randperm(numel(rem), need - numel(sym)))];
        end
        % 1-swap mutation
        rem = setdiff(avail, ch);
        if ~isempty(rem)
            ch(randi(k)) = rem(randi(numel(rem)));
        end
        off(end+1) = ev(ch); %#ok<AGROW>
    end
    comb = [pop, off];
    [r2, c2] = local_nd_crowd([comb.Cost]');
    [~, ord] = sortrows([r2(:), -c2(:)]);
    pop = comb(ord(1:min(popSize, numel(comb))));
end
kl = keys(cache);
allC = zeros(numel(kl), 2);
allI = cell(numel(kl), 1);
for i = 1:numel(kl)
    inf_ = cache(kl{i}); allC(i, :) = inf_.Cost'; allI{i} = inf_;
end
[~, idx] = pareto_nd_2d(allC);
if numel(idx) > archiveSize
    pick = round(linspace(1, numel(idx), archiveSize));
    idx = idx(pick);
end
A = [allI{idx}];
end

function A = local_rswap(net, initSets, budget, archiveSize, mcS)
cache = containers.Map('KeyType','char','ValueType','any');
avail = net.U; k = net.kP; N = net.N;
evals = 0;
    function info = ev(s)
        s = sort(unique(s(:)'));
        key = sprintf('%d,', s);
        if isKey(cache, key), info = cache(key); return; end
        evals = evals + 1;
        st = zeros(N, 1); st(net.S_neg) = -1; st(s) = 1;
        p = cltm_mc_trace_mex(net.rp, net.ci, net.av, st, 1.0, mcS);
        info = struct('SeedSet', s, 'Cost', [-mean(p); sum(net.out_deg(s))]);
        cache(key) = info;
    end
arch = struct('SeedSet', {}, 'Cost', {});
for i = 1:size(initSets, 1)
    if evals >= budget, break; end
    arch(end+1) = ev(initSets(i, :)); %#ok<AGROW>
end
[~, idx] = pareto_nd_2d([arch.Cost]'); arch = arch(idx);
while evals < budget
    base = arch(randi(numel(arch))).SeedSet;
    rem = setdiff(avail, base);
    if isempty(rem), break; end
    ch = base; ch(randi(k)) = rem(randi(numel(rem)));
    arch(end+1) = ev(ch); %#ok<AGROW>
    [~, idx] = pareto_nd_2d([arch.Cost]'); arch = arch(idx);
end
if numel(arch) > archiveSize
    arch = arch(round(linspace(1, numel(arch), archiveSize)));
end
A = arch;
end

function [ranks, crowd] = local_nd_crowd(C)
n = size(C, 1); ranks = zeros(n, 1); rem = true(n, 1); r = 1;
while any(rem)
    idx = find(rem);
    [~, keep] = pareto_nd_2d(C(idx, :));
    ranks(idx(keep)) = r; rem(idx(keep)) = false; r = r + 1;
end
crowd = zeros(n, 1);
for rv = 1:max(ranks)
    idx = find(ranks == rv);
    if numel(idx) <= 2, crowd(idx) = inf; continue; end
    for m = 1:2
        [sv, ord] = sort(C(idx, m));
        crowd(idx(ord(1))) = inf; crowd(idx(ord(end))) = inf;
        sp = sv(end) - sv(1);
        if sp > 1e-12
            for j = 2:numel(idx)-1
                crowd(idx(ord(j))) = crowd(idx(ord(j))) + (sv(j+1) - sv(j-1)) / sp;
            end
        end
    end
end
end

function id = local_tourn(ranks, crowd)
n = numel(ranks); a = randi(n); b = randi(n);
if ranks(a) < ranks(b) || (ranks(a) == ranks(b) && crowd(a) >= crowd(b))
    id = a;
else
    id = b;
end
end
