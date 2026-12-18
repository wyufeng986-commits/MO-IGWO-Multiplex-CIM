function run_ckm_case_study(nRuns)
%RUN_CKM_CASE_STUDY  30-run full case-study benchmark on CKM-Peoria (N=117, L=3).
%  Exports fronts, centrality singletons, top-10 centralities, |A_ND|, and set-coverage
%  matching run_v4_full_experiments.m exactly (nomination arcs reversed to influence flow).

if nargin < 1 || isempty(nRuns), nRuns = 30; end
thisDir = fileparts(mfilename('fullpath'));
if isempty(thisDir), thisDir = pwd; end
cd(thisDir);
addpath(thisDir, fullfile(thisDir, 'models'), fullfile(thisDir, 'algorithms'), fullfile(thisDir, 'utils'));

dsDir = fullfile(thisDir, 'experiment_results', 'v4_rev2', 'CKM_Peoria');
runsDir = fullfile(dsDir, 'runs');
frontsDir = fullfile(dsDir, 'fronts');
if ~isfolder(runsDir), mkdir(runsDir); end
if ~isfolder(frontsDir), mkdir(frontsDir); end

edgeFile = fullfile(fileparts(thisDir), 'dataset', 'CKM_Peoria_Multiplex_Social', 'CKM_Peoria_multiplex.edges');
raw = load(edgeFile);
N = 117; L = 3; k = max(1, round(0.05 * N));
B = 2000; popSize = 40; archiveSize = 100; mcSearch = 200; mcTest = 1000; contMaxIter = 150;
baseSeed = 20261218;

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
w_l = sqrt(ec) / sum(sqrt(ec));
[~, ord] = sort(out_deg, 'descend');
S_neg = ord(1:k)';
A_eff = w_l(1)*A_ml{1};
for l = 2:L, A_eff = A_eff + w_l(l)*A_ml{l}; end
[rp, ci, av] = local_sparse_to_csr(A_eff);

fprintf('=== CKM-Peoria Case Study (N=%d, L=%d, k=%d, nRuns=%d, B=%d) ===\n', N, L, k, nRuns, B);
fprintf('  S_neg = %s\n', mat2str(sort(S_neg)));

% Save centrality singletons & top-10 shortlists (matching run_v4_full_experiments)
rng(baseSeed + 999, 'twister');
mcCent = uint32(randi([1, intmax('int32')-1], mcTest, 1));
save_centrality_files(dsDir, A_eff, rp, ci, av, N, k, S_neg, out_deg, mcCent);

algs = {'MO_IGWO_v4','MOPSO','MOGWO','NSGA2','MOEAD'};
for r = 1:nRuns
    rc = fullfile(runsDir, sprintf('run_%02d.csv', r));
    if isfile(rc), continue; end
    seed = baseSeed + 70000 + 97*r;
    rng(seed, 'twister');
    mcS = uint32(randi([1, intmax('int32')-1], mcSearch, 1));
    mcT = uint32(randi([1, intmax('int32')-1], mcTest, 1));
    initSets = make_shared_init(A_eff, S_neg, out_deg, N, k, popSize);

    archs = cell(1, 5); ue = zeros(1, 5); rt = zeros(1, 5); tc_calls = zeros(1, 5);
    rng(seed+1, 'twister');
    o = struct('popSize', popSize, 'MC', mcSearch, 'mcSeeds', mcS, 'useAsync', 1, 'initSets', initSets);
    [archs{1}, st] = MO_IGWO_v4(A_ml, w_l, S_neg, out_deg, k, B, archiveSize, o);
    ue(1) = st.evals; rt(1) = st.runtime_s; tc_calls(1) = st.evals + st.cacheHits;
    for ai = 2:5
        rng(seed+ai, 'twister');
        [archs{ai}, ue(ai), tc_calls(ai), rt(ai)] = run_cont(algs{ai}, rp, ci, av, N, k, S_neg, out_deg, popSize, B, archiveSize, contMaxIter, mcS, 1);
    end

    tc = containers.Map('KeyType','char','ValueType','any');
    Fs = cell(1, 5); Ss = cell(1, 5); pooled = zeros(0, 2);
    for ai = 1:5
        [Fs{ai}, Ss{ai}] = reeval_front_with_seeds(archs{ai}, rp, ci, av, N, S_neg, out_deg, mcT, 1, tc);
        pooled = [pooled; Fs{ai}]; %#ok<AGROW>
        save_front_csv(fullfile(frontsDir, sprintf('r%02d_%s.csv', r, algs{ai})), Fs{ai}, Ss{ai});
    end
    m = compute_metrics_all(Fs, pooled);
    rows = cell(5, 11);
    for ai = 1:5
        c_av = calc_cov(Fs{ai}, Fs{1});
        c_va = calc_cov(Fs{1}, Fs{ai});
        rows(ai, :) = {'CKM_Peoria', r, algs{ai}, ue(ai), tc_calls(ai), rt(ai), m.hv(ai), m.igd(ai), size(Fs{ai}, 1), c_av, c_va};
    end
    writetable(cell2table(rows, 'VariableNames', ...
        {'dataset','run','algorithm','unique_evals','total_calls','runtime_s','hv','igd','n_nd','cov_alg_v4','cov_v4_alg'}), rc);
    if mod(r, 5) == 0 || r == 1
        fprintf('  run %02d/%02d done (MO-IGWO HV=%.4f, NSGA2 HV=%.4f)\n', r, nRuns, m.hv(1), m.hv(4));
    end
end

fs = dir(fullfile(runsDir, 'run_*.csv'));
T = [];
for i = 1:numel(fs), T = [T; readtable(fullfile(runsDir, fs(i).name))]; end %#ok<AGROW>
writetable(T, fullfile(dsDir, 'all_runs.csv'));
fprintf('[CKM CASE STUDY DONE] %s\n', dsDir);
end

function save_centrality_files(dsDir, A_eff, rp, ci, av, N, k, S_neg, out_deg, mcSeeds)
availMask = true(1, N); availMask(S_neg) = false;
G = digraph(A_eff);
names = {'Degree','Closeness','Betweenness','PageRank','KShell'};
scores = cell(1, 5);
scores{1} = double(out_deg(:));
try, scores{2} = centrality(G, 'outcloseness'); catch, scores{2} = zeros(N, 1); end
try, scores{3} = centrality(G, 'betweenness');  catch, scores{3} = zeros(N, 1); end
try, scores{4} = centrality(G, 'pagerank');     catch, scores{4} = zeros(N, 1); end
try, scores{5} = double(local_kshell(A_eff));   catch, scores{5} = double(out_deg(:)); end

rows = cell(5, 4);
t10 = cell(5, 2);
for i = 1:5
    sc = scores{i}(:);
    sc(~availMask) = -inf;
    [~, ord] = sort(sc, 'descend');
    s = sort(ord(1:k)');
    st = zeros(N, 1); st(s) = 1; st(S_neg) = -1;
    pos = cltm_mc_trace_mex(rp, ci, av, st, 1.0, mcSeeds);
    rows(i, :) = {names{i}, mean(pos), sum(out_deg(s)), strjoin(string(s), ';')};
    t10(i, :) = {names{i}, strjoin(string(ord(1:min(10, sum(availMask)))'), ';')};
end
writetable(cell2table(rows, 'VariableNames', {'method','f1','f2','seeds'}), fullfile(dsDir, 'centrality_singletons.csv'));
writetable(cell2table(t10, 'VariableNames', {'method','top10'}), fullfile(dsDir, 'centrality_top10.csv'));
end

function ks = local_kshell(A)
N = size(A, 1);
M = spones(A + A'); M(1:N+1:end) = 0;
deg = full(sum(M, 2));
ks = zeros(N, 1);
rem = true(N, 1);
cur = 0;
while any(rem)
    idx = find(rem);
    cur = max(cur, min(deg(idx)));
    changed = true;
    while changed
        changed = false;
        drop = find(rem & deg <= cur);
        if ~isempty(drop)
            changed = true;
            rem(drop) = false;
            ks(drop) = cur;
            for d = drop'
                nb = find(M(d, :) & rem');
                deg(nb) = deg(nb) - 1;
            end
        end
    end
end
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
    switch name
        case 'NSGA2', evalc('NSGA2(@obj, N, k, popSize, maxIter, archiveSize, out_deg, S_neg);');
        case 'MOPSO', evalc('MOPSO(@obj, N, k, popSize, maxIter, archiveSize, S_neg, out_deg, 0.0);');
        case 'MOGWO', evalc('MOGWO_Standard(@obj, N, k, popSize, maxIter, archiveSize, S_neg, out_deg, 0.0);');
        case 'MOEAD', evalc('MOEAD(@obj, N, k, popSize, maxIter, archiveSize, out_deg, S_neg);');
    end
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
Archive = keep_nd_struct(Archive, archiveSize);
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

function chosen = w_sample(pool, w, m)
w = max(w(:)', 1e-12);
u = max(rand(1, numel(pool)), 1e-15);
[~, idx] = sort(log(u) ./ w, 'descend');
chosen = pool(idx(1:m));
end

function [F, seedsOut] = reeval_front_with_seeds(Archive, rp, ci, av, N, S_neg, out_deg, mcSeeds, useAsync, cache)
n = numel(Archive);
raw = zeros(n, 2);
sList = cell(n, 1);
for i = 1:n
    s = sort(unique(Archive(i).SeedSet(:)'));
    sList{i} = s;
    key = sprintf('%d,', s);
    if isKey(cache, key), raw(i, :) = cache(key);
    else
        st = zeros(N, 1); st(s) = 1; st(S_neg) = -1;
        pos = cltm_mc_trace_mex(rp, ci, av, st, double(useAsync), mcSeeds);
        val = [-mean(pos), sum(out_deg(s))];
        cache(key) = val; raw(i, :) = val;
    end
end
[~, o] = sortrows(raw, [2, 1]); raw = raw(o, :); sList = sList(o);
keep = false(n, 1); bestY = inf;
for i = 1:n
    if raw(i,1) < bestY - 1e-9, keep(i) = true; bestY = raw(i,1); end
end
F = raw(keep, :);
seedsOut = sList(keep);
end

function save_front_csv(outFile, F, seedsOut)
n = size(F, 1);
rows = cell(n, 3);
for i = 1:n
    rows(i, :) = {-F(i,1), F(i,2), strjoin(string(seedsOut{i}), ';')};
end
writetable(cell2table(rows, 'VariableNames', {'f1','f2','seeds'}), outFile);
end

function m = compute_metrics_all(Fs, pooled)
nA = numel(Fs);
lo = min(pooled, [], 1); hi = max(pooled, [], 1); sp = max(hi - lo, 1e-6);
nFs = cell(1, nA); allN = zeros(0, 2);
for i = 1:nA, nFs{i} = (Fs{i} - lo) ./ sp; allN = [allN; nFs{i}]; end %#ok<AGROW>
refF = pareto_nd_2d(allN);
m.hv = zeros(1, nA); m.igd = zeros(1, nA);
for i = 1:nA
    m.hv(i) = calc_hv_2d(nFs{i}, [1.05, 1.05]);
    m.igd(i) = calc_igd_2d(nFs{i}, refF);
end
end

function c = calc_cov(A, B)
if isempty(A) || isempty(B), c = 0; return; end
cnt = 0;
for j = 1:size(B, 1)
    if any(A(:,1) <= B(j,1)+1e-9 & A(:,2) <= B(j,2)+1e-9), cnt = cnt + 1; end
end
c = cnt / size(B, 1);
end

function hv = calc_hv_2d(F, ref)
if isempty(F), hv = 0; return; end
F = F(F(:,1) < ref(1) & F(:,2) < ref(2), :);
if isempty(F), hv = 0; return; end
[~, o] = sortrows(F, [1, 2]); F = F(o, :);
hv = 0; prevY = ref(2);
for i = 1:size(F, 1)
    if F(i,2) < prevY
        hv = hv + (ref(1) - F(i,1)) * (prevY - F(i,2));
        prevY = F(i,2);
    end
end
end

function igd = calc_igd_2d(F, refF)
if isempty(F) || isempty(refF), igd = inf; return; end
d = zeros(size(refF, 1), 1);
for i = 1:size(refF, 1), d(i) = min(sqrt(sum((F - refF(i,:)).^2, 2))); end
igd = mean(d);
end

function F = pareto_nd_2d(C)
if isempty(C), F = zeros(0, 2); return; end
[~, o] = sortrows(C, [2, 1]); C = C(o, :);
keep = false(size(C, 1), 1); bestY = inf;
for i = 1:size(C, 1)
    if C(i,1) < bestY - 1e-9, keep(i) = true; bestY = C(i,1); end
end
F = C(keep, :);
end

function A = keep_nd_struct(A, maxSz)
if isempty(A), return; end
C = zeros(numel(A), 2);
for i = 1:numel(A), C(i, :) = A(i).Cost(:)'; end
[~, o] = sortrows(C, [2, 1]); C = C(o, :); A = A(o);
keep = false(numel(A), 1); bestY = inf;
for i = 1:numel(A)
    if C(i,1) < bestY - 1e-9, keep(i) = true; bestY = C(i,1); end
end
A = A(keep);
if numel(A) > maxSz, A = A(round(linspace(1, numel(A), maxSz))); end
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
