function run_ckm_full_suite()
%RUN_CKM_FULL_SUITE  Run ablation, sensitivity, robustness, and layer-weight
%  sensitivity (10 runs each, B=2000) on CKM-Peoria (N=117, L=3, k=6).
%  Resume-safe per run; nomination arcs reversed to influence flow (v -> u).

thisDir = fileparts(mfilename('fullpath'));
if isempty(thisDir), thisDir = pwd; end
cd(thisDir);
addpath(thisDir, fullfile(thisDir, 'models'), fullfile(thisDir, 'algorithms'), fullfile(thisDir, 'utils'));

dsDir = fullfile(thisDir, 'experiment_results', 'v4_rev2', 'CKM_Peoria');
if ~isfolder(dsDir), mkdir(dsDir); end

cfg.baseSeed = 20261218;
cfg.B = 2000;
cfg.popSize = 40;
cfg.archiveSize = 100;
cfg.mcSearch = 200;
cfg.mcTest = 1000;
cfg.contMaxIter = 150;
cfg.nRuns = 10;

run_ckm_ablation(thisDir, dsDir, cfg);
run_ckm_sensitivity(thisDir, dsDir, cfg);
run_ckm_robustness(thisDir, dsDir, cfg);
run_ckm_weights(thisDir, dsDir, cfg);

fprintf('\n[CKM FULL SUITE ALL DONE] Output: %s\n', dsDir);
end

function [A_ml, ec, S_neg, out_deg, N, k] = load_ckm(baseDir, koRatio)
edgeFile = fullfile(fileparts(baseDir), 'dataset', 'CKM_Peoria_Multiplex_Social', 'CKM_Peoria_multiplex.edges');
raw = load(edgeFile);
N = 117; L = 3;
A_ml = cell(L, 1); out_deg = zeros(N, 1); ec = zeros(1, L);
for l = 1:L
    sub = raw(raw(:,1) == l, :);
    u = sub(:,3); v = sub(:,2); % reverse nomination: advisor u -> advisee v
    keep = (u ~= v) & (u >= 1) & (u <= N) & (v >= 1) & (v <= N);
    Al = spones(sparse(u(keep), v(keep), 1, N, N));
    cs = full(sum(Al, 1)); nz = cs > 1;
    if any(nz), Al(:, nz) = Al(:, nz) ./ cs(nz); end
    A_ml{l} = Al;
    out_deg = out_deg + full(sum(spones(Al), 2));
    ec(l) = nnz(Al);
end
k = max(1, round(0.05 * N));
kO = max(1, min(N - k, round(koRatio * k)));
[~, ord] = sort(out_deg, 'descend');
S_neg = ord(1:kO)';
end

% =========================================================================
% 1. Ablation (6 variants x 10 runs)
% =========================================================================
function run_ckm_ablation(baseDir, dsDir, cfg)
fprintf('\n=== [1/4] CKM-Peoria ABLATION (6 variants x %d runs) ===\n', cfg.nRuns);
variants = {'v4_full','v4_noTrace','v4_noCross','v4_noHVGap','v4_noLongRange','v4_noInitPrior'};
nV = numel(variants);
runsDir = fullfile(dsDir, 'ablation_runs');
if ~isfolder(runsDir), mkdir(runsDir); end

[A_ml, ec, S_neg, out_deg, N, k] = load_ckm(baseDir, 1.0);
w_l = sqrt(ec) / sum(sqrt(ec));
A_eff = build_eff(A_ml, w_l);
[rp, ci, av] = local_sparse_to_csr(A_eff);

for r = 1:cfg.nRuns
    rc = fullfile(runsDir, sprintf('run_%02d.csv', r));
    if isfile(rc), continue; end
    seed = cfg.baseSeed + 200000 + 97*r;
    rng(seed, 'twister');
    mcS = uint32(randi([1, intmax('int32')-1], cfg.mcSearch, 1));
    mcT = uint32(randi([1, intmax('int32')-1], cfg.mcTest, 1));
    initSets = make_shared_init(A_eff, S_neg, out_deg, N, k, cfg.popSize);
    randInit = make_random_init(S_neg, out_deg, N, k, cfg.popSize);

    baseO = struct('popSize', cfg.popSize, 'MC', cfg.mcSearch, 'mcSeeds', mcS, ...
                   'useAsync', 1, 'initSets', initSets);
    archs = cell(1, nV); ue = zeros(1, nV); tc = zeros(1, nV); rt = zeros(1, nV);
    for vi = 1:nV
        rng(seed + vi, 'twister');
        o = baseO;
        switch variants{vi}
            case 'v4_full'
            case 'v4_noTrace',     o.useTrace = false;
            case 'v4_noCross',     o.useCrossover = false;
            case 'v4_noHVGap',     o.useHVGap = false;
            case 'v4_noLongRange', o.pLongRange = 0.0;
            case 'v4_noInitPrior', o.initSets = randInit;
        end
        [archs{vi}, st] = MO_IGWO_v4(A_ml, w_l, S_neg, out_deg, k, cfg.B, cfg.archiveSize, o);
        ue(vi) = st.evals; tc(vi) = st.evals + st.cacheHits; rt(vi) = st.runtime_s;
    end
    cache = containers.Map('KeyType','char','ValueType','any');
    Fs = cell(1, nV); pooled = zeros(0, 2);
    for vi = 1:nV
        Fs{vi} = reeval_front(archs{vi}, rp, ci, av, N, S_neg, out_deg, mcT, 1, cache);
        pooled = [pooled; Fs{vi}]; %#ok<AGROW>
    end
    m = compute_metrics_all(Fs, pooled);
    rows = cell(nV, 8);
    for vi = 1:nV
        rows(vi, :) = {'CKM_Peoria', r, variants{vi}, ue(vi), tc(vi), rt(vi), m.hv(vi), m.igd(vi)};
    end
    writetable(cell2table(rows, 'VariableNames', {'dataset','run','algorithm','unique_evals','total_calls','runtime_s','hv','igd'}), rc);
    fprintf('  r%02d/%02d | HV full=%.4f -Tr=%.4f -Cr=%.4f -HV=%.4f -LR=%.4f -Init=%.4f\n', ...
        r, cfg.nRuns, m.hv(1), m.hv(2), m.hv(3), m.hv(4), m.hv(5), m.hv(6));
end
merge_dir(runsDir, fullfile(dsDir, 'ablation_all_runs.csv'));
end

% =========================================================================
% 2. Sensitivity (11 configs x 10 runs)
% =========================================================================
function run_ckm_sensitivity(baseDir, dsDir, cfg)
fprintf('\n=== [2/4] CKM-Peoria SENSITIVITY (11 configs x %d runs) ===\n', cfg.nRuns);
levels = { ...
    'default',     'default',     '',            []; ...
    'Kcand',       'K=8',         'Kcand',       8; ...
    'Kcand',       'K=32',        'Kcand',       32; ...
    'popSize',     'pop=20',      'popSize',     20; ...
    'popSize',     'pop=80',      'popSize',     80; ...
    'archiveSize', 'Na=50',       'archiveSize', 50; ...
    'archiveSize', 'Na=200',      'archiveSize', 200; ...
    'pCrossRange', 'pc=[0.5,0.2]','pCrossRange', [0.50, 0.20]; ...
    'pCrossRange', 'pc=[0.8,0.4]','pCrossRange', [0.80, 0.40]; ...
    'wLeaders',    'w=unif',      'wLeaders',    [1, 1, 1]/3; ...
    'wLeaders',    'w=0.7/0.2/0.1','wLeaders',   [0.7, 0.2, 0.1] ...
};
nL = size(levels, 1);
runsDir = fullfile(dsDir, 'sensitivity_runs');
if ~isfolder(runsDir), mkdir(runsDir); end

[A_ml, ec, S_neg, out_deg, N, k] = load_ckm(baseDir, 1.0);
w_l = sqrt(ec) / sum(sqrt(ec));
A_eff = build_eff(A_ml, w_l);
[rp, ci, av] = local_sparse_to_csr(A_eff);

for r = 1:cfg.nRuns
    rc = fullfile(runsDir, sprintf('run_%02d.csv', r));
    if isfile(rc), continue; end
    seed = cfg.baseSeed + 400000 + 97*r;
    rng(seed, 'twister');
    mcS = uint32(randi([1, intmax('int32')-1], cfg.mcSearch, 1));
    mcT = uint32(randi([1, intmax('int32')-1], cfg.mcTest, 1));

    archs = cell(1, nL); ue = zeros(1, nL); rt = zeros(1, nL);
    for li = 1:nL
        rng(seed + li, 'twister');
        o = struct('popSize', cfg.popSize, 'MC', cfg.mcSearch, 'mcSeeds', mcS, 'useAsync', 1);
        Na = cfg.archiveSize;
        fld = levels{li, 3}; val = levels{li, 4};
        if strcmp(fld, 'archiveSize'), Na = val;
        elseif ~isempty(fld), o.(fld) = val; end
        [archs{li}, st] = MO_IGWO_v4(A_ml, w_l, S_neg, out_deg, k, cfg.B, Na, o);
        ue(li) = st.evals; rt(li) = st.runtime_s;
    end
    cache = containers.Map('KeyType','char','ValueType','any');
    Fs = cell(1, nL); pooled = zeros(0, 2);
    for li = 1:nL
        Fs{li} = reeval_front(archs{li}, rp, ci, av, N, S_neg, out_deg, mcT, 1, cache);
        pooled = [pooled; Fs{li}]; %#ok<AGROW>
    end
    m = compute_metrics_all(Fs, pooled);
    rows = cell(nL, 8);
    for li = 1:nL
        rows(li, :) = {'CKM_Peoria', r, levels{li, 1}, levels{li, 2}, ue(li), rt(li), m.hv(li), m.igd(li)};
    end
    writetable(cell2table(rows, 'VariableNames', {'dataset','run','param','level','unique_evals','runtime_s','hv','igd'}), rc);
    fprintf('  r%02d/%02d | HV def=%.4f range=[%.4f, %.4f]\n', r, cfg.nRuns, m.hv(1), min(m.hv), max(m.hv));
end
merge_dir(runsDir, fullfile(dsDir, 'sensitivity_all_runs.csv'));
end

% =========================================================================
% 3. Robustness (4 regimes x 10 runs, MO_IGWO_v4 vs NSGA2)
% =========================================================================
function run_ckm_robustness(baseDir, dsDir, cfg)
fprintf('\n=== [3/4] CKM-Peoria ROBUSTNESS (4 regimes x %d runs) ===\n', cfg.nRuns);
scenarios = { ...
    'ko_0.5_async', 0.5, 1; ...
    'ko_1.0_async', 1.0, 1; ...
    'ko_2.0_async', 2.0, 1; ...
    'ko_1.0_sync',  1.0, 0  ...
};
runsDir = fullfile(dsDir, 'robustness_runs');
if ~isfolder(runsDir), mkdir(runsDir); end

for si = 1:size(scenarios, 1)
    scName = scenarios{si, 1}; koRatio = scenarios{si, 2}; useAsync = scenarios{si, 3};
    [A_ml, ec, S_neg, out_deg, N, k] = load_ckm(baseDir, koRatio);
    w_l = sqrt(ec) / sum(sqrt(ec));
    A_eff = build_eff(A_ml, w_l);
    [rp, ci, av] = local_sparse_to_csr(A_eff);
    for r = 1:cfg.nRuns
        rc = fullfile(runsDir, sprintf('%s_r%02d.csv', scName, r));
        if isfile(rc), continue; end
        seed = cfg.baseSeed + 600000 + 1000*si + 97*r;
        rng(seed, 'twister');
        mcS = uint32(randi([1, intmax('int32')-1], cfg.mcSearch, 1));
        mcT = uint32(randi([1, intmax('int32')-1], cfg.mcTest, 1));
        initSets = make_shared_init(A_eff, S_neg, out_deg, N, k, cfg.popSize);

        rng(seed + 1, 'twister');
        o = struct('popSize', cfg.popSize, 'MC', cfg.mcSearch, 'mcSeeds', mcS, ...
                   'useAsync', useAsync, 'initSets', initSets);
        [a1, st] = MO_IGWO_v4(A_ml, w_l, S_neg, out_deg, k, cfg.B, cfg.archiveSize, o);

        rng(seed + 2, 'twister');
        [a2, e2, ~, t2] = run_cont('NSGA2', rp, ci, av, N, k, S_neg, out_deg, cfg.popSize, cfg.B, cfg.archiveSize, cfg.contMaxIter, mcS, useAsync);

        cache = containers.Map('KeyType','char','ValueType','any');
        F1 = reeval_front(a1, rp, ci, av, N, S_neg, out_deg, mcT, useAsync, cache);
        F2 = reeval_front(a2, rp, ci, av, N, S_neg, out_deg, mcT, useAsync, cache);
        m = compute_metrics_all({F1, F2}, [F1; F2]);
        rows = {'CKM_Peoria', scName, koRatio, useAsync, numel(S_neg), r, 'MO_IGWO_v4', st.evals, st.runtime_s, m.hv(1), m.igd(1); ...
                'CKM_Peoria', scName, koRatio, useAsync, numel(S_neg), r, 'NSGA2',      e2,       t2,           m.hv(2), m.igd(2)};
        writetable(cell2table(rows, 'VariableNames', {'dataset','scenario','ko_ratio','use_async','k_O','run','algorithm','unique_evals','runtime_s','hv','igd'}), rc);
    end
    fprintf('  %s done (k_O=%d, async=%d)\n', scName, numel(S_neg), useAsync);
end
merge_dir(runsDir, fullfile(dsDir, 'robustness_all_runs.csv'));
end

% =========================================================================
% 4. Layer-weight sensitivity (3 schemes x 10 runs, MO_IGWO_v4 vs NSGA2)
% =========================================================================
function run_ckm_weights(baseDir, dsDir, cfg)
fprintf('\n=== [4/4] CKM-Peoria LAYER WEIGHTS (3 schemes x %d runs) ===\n', cfg.nRuns);
schemes = {'sqrt', 'equal', 'inv_sqrt'};
runsDir = fullfile(dsDir, 'weights_runs');
if ~isfolder(runsDir), mkdir(runsDir); end

[A_ml, ec, S_neg, out_deg, N, k] = load_ckm(baseDir, 1.0);
L = numel(A_ml);
for si = 1:numel(schemes)
    sc = schemes{si};
    switch sc
        case 'sqrt',     w_l = sqrt(ec) / sum(sqrt(ec));
        case 'equal',    w_l = ones(1, L) / L;
        case 'inv_sqrt', w_l = (1 ./ sqrt(max(ec, 1))) / sum(1 ./ sqrt(max(ec, 1)));
    end
    A_eff = build_eff(A_ml, w_l);
    [rp, ci, av] = local_sparse_to_csr(A_eff);
    wStr = sprintf('%.3f/%.3f/%.3f', w_l(1), w_l(2), w_l(3));
    for r = 1:cfg.nRuns
        rc = fullfile(runsDir, sprintf('%s_r%02d.csv', sc, r));
        if isfile(rc), continue; end
        seed = cfg.baseSeed + 800000 + 1000*si + 97*r;
        rng(seed, 'twister');
        mcS = uint32(randi([1, intmax('int32')-1], cfg.mcSearch, 1));
        mcT = uint32(randi([1, intmax('int32')-1], cfg.mcTest, 1));
        initSets = make_shared_init(A_eff, S_neg, out_deg, N, k, cfg.popSize);

        rng(seed + 1, 'twister');
        o = struct('popSize', cfg.popSize, 'MC', cfg.mcSearch, 'mcSeeds', mcS, ...
                   'useAsync', 1, 'initSets', initSets);
        [a1, st] = MO_IGWO_v4(A_ml, w_l, S_neg, out_deg, k, cfg.B, cfg.archiveSize, o);

        rng(seed + 2, 'twister');
        [a2, e2, ~, t2] = run_cont('NSGA2', rp, ci, av, N, k, S_neg, out_deg, cfg.popSize, cfg.B, cfg.archiveSize, cfg.contMaxIter, mcS, 1);

        cache = containers.Map('KeyType','char','ValueType','any');
        F1 = reeval_front(a1, rp, ci, av, N, S_neg, out_deg, mcT, 1, cache);
        F2 = reeval_front(a2, rp, ci, av, N, S_neg, out_deg, mcT, 1, cache);
        m = compute_metrics_all({F1, F2}, [F1; F2]);
        rows = {'CKM_Peoria', sc, wStr, r, 'MO_IGWO_v4', st.evals, st.runtime_s, m.hv(1), m.igd(1); ...
                'CKM_Peoria', sc, wStr, r, 'NSGA2',      e2,       t2,           m.hv(2), m.igd(2)};
        writetable(cell2table(rows, 'VariableNames', {'dataset','scheme','weights','run','algorithm','unique_evals','runtime_s','hv','igd'}), rc);
    end
    fprintf('  [%s] w=%s done\n', sc, wStr);
end
merge_dir(runsDir, fullfile(dsDir, 'weights_all_runs.csv'));
end

% =========================================================================
% Helpers
% =========================================================================
function A_eff = build_eff(A_ml, w_l)
A_eff = w_l(1) * A_ml{1};
for l = 2:numel(A_ml), A_eff = A_eff + w_l(l) * A_ml{l}; end
end

function initSets = make_shared_init(A_eff, S_neg, out_deg, N, k, popSize)
g2_cost = double(out_deg(:)');
availMask = true(1, N); availMask(S_neg) = false;
avail = find(availMask);
r0 = zeros(1, N); r0(avail) = 1 + full(sum(A_eff(avail, avail), 2))';
e0 = zeros(1, N); e0(avail) = r0(avail) ./ (g2_cost(avail) + 1);
posAvail = avail(g2_cost(avail) > 0);
if numel(posAvail) < k, posAvail = avail; end
cells = {};
[~, o] = sort(g2_cost(avail), 'ascend'); cells{end+1} = sort(avail(o(1:k)));
[~, o] = sort(r0(posAvail), 'descend');  cells{end+1} = sort(posAvail(o(1:k)));
[~, o] = sort(e0(posAvail), 'descend');  cells{end+1} = sort(posAvail(o(1:k)));
remN = max(0, popSize - 3);
nEff = floor(remN / 3); nSw = floor(remN / 3); nUnif = remN - nEff - nSw;
for i = 1:nEff, cells{end+1} = sort(w_sample(avail, e0(avail)+1e-6, k)); end
rN = r0(avail) / max(max(r0(avail)), 1e-9);
dN = g2_cost(avail) / max(max(g2_cost(avail)), 1);
for i = 1:nSw
    lam = (i - 0.5) / max(nSw, 1);
    cells{end+1} = sort(w_sample(avail, lam*rN + (1-lam)*(1-dN) + 1e-3, k));
end
for i = 1:nUnif, cells{end+1} = sort(posAvail(randperm(numel(posAvail), k))); end
initSets = vertcat(cells{:});
end

function initSets = make_random_init(S_neg, out_deg, N, k, popSize)
avail = setdiff(1:N, S_neg, 'stable');
conn = avail(out_deg(avail) > 0);
if numel(conn) < k, conn = avail; end
initSets = zeros(popSize, k);
for i = 1:popSize, initSets(i, :) = sort(conn(randperm(numel(conn), k))); end
end

function chosen = w_sample(pool, w, m)
w = max(w(:)', 1e-12);
u = max(rand(1, numel(pool)), 1e-15);
[~, idx] = sort(log(u) ./ w, 'descend');
chosen = pool(idx(1:m));
end

function [Archive, evals, calls, elapsed] = run_cont(name, rp, ci, av, N, k, S_neg, out_deg, popSize, budget, archiveSize, maxIter, mcSeeds, useAsync)
cache = containers.Map('KeyType','char','ValueType','any');
evals = 0; calls = 0;
    function [f1, f2] = obj(seeds)
        calls = calls + 1;
        seeds = sort(unique(seeds(:)'));
        key = sprintf('%d,', seeds);
        if isKey(cache, key), c = cache(key); f1 = c(1); f2 = c(2); return; end
        if evals >= budget, error('CKM:Budget','done'); end
        evals = evals + 1;
        st = zeros(N, 1); st(seeds) = 1; st(S_neg) = -1;
        pos = cltm_mc_trace_mex(rp, ci, av, st, double(useAsync), mcSeeds);
        f1 = mean(pos); f2 = sum(out_deg(seeds));
        cache(key) = [f1, f2];
    end
t0 = tic;
try
    evalc('NSGA2(@obj, N, k, popSize, maxIter, archiveSize, out_deg, S_neg);');
catch ME
    if ~strcmp(ME.identifier, 'CKM:Budget'), rethrow(ME); end
end
elapsed = toc(t0);
kl = keys(cache);
Archive = struct('SeedSet', {}, 'Cost', {});
for i = 1:numel(kl)
    c = cache(kl{i});
    Archive(end+1) = struct('SeedSet', sscanf(kl{i}, '%d,')', 'Cost', [-c(1); c(2)]); %#ok<AGROW>
end
if ~isempty(Archive)
    C = zeros(numel(Archive), 2);
    for i = 1:numel(Archive), C(i,:) = Archive(i).Cost(:)'; end
    [~, o] = sortrows(C, [2, 1]); C = C(o,:); Archive = Archive(o);
    keep = false(numel(Archive), 1); bestY = inf;
    for i = 1:numel(Archive)
        if C(i,1) < bestY - 1e-9, keep(i) = true; bestY = C(i,1); end
    end
    Archive = Archive(keep);
    if numel(Archive) > archiveSize, Archive = Archive(round(linspace(1, numel(Archive), archiveSize))); end
end
end

function F = reeval_front(Archive, rp, ci, av, N, S_neg, out_deg, mcSeeds, useAsync, cache)
n = numel(Archive);
if n == 0, F = zeros(0, 2); return; end
raw = zeros(n, 2);
for i = 1:n
    s = sort(unique(Archive(i).SeedSet(:)'));
    key = sprintf('%d,', s);
    if isKey(cache, key), raw(i,:) = cache(key);
    else
        st = zeros(N, 1); st(s) = 1; st(S_neg) = -1;
        pos = cltm_mc_trace_mex(rp, ci, av, st, double(useAsync), mcSeeds);
        val = [-mean(pos), sum(out_deg(s))];
        cache(key) = val; raw(i,:) = val;
    end
end
[~, o] = sortrows(raw, [2, 1]); raw = raw(o,:);
keep = false(n, 1); bestY = inf;
for i = 1:n
    if raw(i,1) < bestY - 1e-9, keep(i) = true; bestY = raw(i,1); end
end
F = raw(keep, :);
end

function m = compute_metrics_all(Fs, pooled)
nA = numel(Fs);
lo = min(pooled, [], 1); hi = max(pooled, [], 1); sp = max(hi - lo, 1e-6);
nFs = cell(1, nA); allN = zeros(0, 2);
for i = 1:nA, nFs{i} = (Fs{i} - lo) ./ sp; allN = [allN; nFs{i}]; end %#ok<AGROW>
[~, o] = sortrows(allN, [2, 1]); allN = allN(o,:);
keep = false(size(allN,1), 1); bestY = inf;
for i = 1:size(allN,1)
    if allN(i,1) < bestY - 1e-9, keep(i) = true; bestY = allN(i,1); end
end
refF = allN(keep, :);
m.hv = zeros(1, nA); m.igd = zeros(1, nA);
for i = 1:nA
    F = nFs{i};
    if isempty(F), m.hv(i) = 0; m.igd(i) = inf; continue; end
    Fv = F(F(:,1) < 1.05 & F(:,2) < 1.05, :);
    [~, o2] = sortrows(Fv, [1, 2]); Fv = Fv(o2,:);
    hv = 0; prevY = 1.05;
    for j = 1:size(Fv,1)
        if Fv(j,2) < prevY, hv = hv + (1.05 - Fv(j,1))*(prevY - Fv(j,2)); prevY = Fv(j,2); end
    end
    m.hv(i) = hv;
    d = zeros(size(refF,1), 1);
    for j = 1:size(refF,1), d(j) = min(sqrt(sum((F - refF(j,:)).^2, 2))); end
    m.igd(i) = mean(d);
end
end

function [rp, ci, av] = local_sparse_to_csr(A)
[r, c, v] = find(A);
[~, o] = sort(r);
r = r(o); ci = int32(c(o) - 1); av = double(v(o));
N = size(A, 1);
rp = int32(zeros(N + 1, 1));
for i = 1:numel(r), rp(r(i) + 1) = rp(r(i) + 1) + 1; end
rp = int32(cumsum(rp));
end

function merge_dir(d, outCsv)
fs = dir(fullfile(d, '*.csv'));
if isempty(fs), return; end
T = [];
for i = 1:numel(fs), T = [T; readtable(fullfile(d, fs(i).name))]; end %#ok<AGROW>
writetable(T, outCsv);
end
