function run_v4_rev2_supplements(mode)
%RUN_V4_REV2_SUPPLEMENTS  Supplementary experiments for Revision 2:
%   1. 'weights'  - Layer-weight sensitivity on 4 empirical multiplexes
%                   (MO_IGWO_v4 vs NSGA2, 3 weight schemes: sqrt, equal, inv_sqrt, 10 runs, B=2000)
%   2. 'directed' - Two truly asymmetric directed synthetic 3-layer multiplexes
%                   (DirER200, DirBA200, N=200, L=3, k_P=k_N=10, all 5 MO algs, 10 runs, B=2000)
%   3. 'cutoff'   - Matched-budget cutoff check on small graphs where NSGA2/MOEAD
%                   terminated early (Dolphins B=500, CSAarhus B=350, all 5 MO algs, 10 runs)
%   4. 'all'      - Run all three sequentially.

if nargin < 1 || isempty(mode), mode = 'all'; end
thisDir = fileparts(mfilename('fullpath'));
if isempty(thisDir), thisDir = pwd; end
cd(thisDir);
addpath(thisDir, fullfile(thisDir, 'models'), fullfile(thisDir, 'algorithms'), fullfile(thisDir, 'utils'));

outRoot = fullfile(thisDir, 'experiment_results', 'v4_rev2');
if ~isfolder(outRoot), mkdir(outRoot); end

baseSeed = 20261218;
popSize = 40;
archiveSize = 100;
mcSearch = 200;
mcTest = 1000;
contMaxIter = 150;

mode = lower(strtrim(char(mode)));
if strcmp(mode, 'all') || strcmp(mode, 'weights')
    run_layer_weights(thisDir, outRoot, baseSeed, popSize, archiveSize, mcSearch, mcTest, contMaxIter);
end
if strcmp(mode, 'all') || strcmp(mode, 'directed')
    run_directed_synth(outRoot, baseSeed, popSize, archiveSize, mcSearch, mcTest, contMaxIter);
end
if strcmp(mode, 'all') || strcmp(mode, 'cutoff')
    run_matched_cutoff(thisDir, outRoot, baseSeed, popSize, archiveSize, mcSearch, mcTest, contMaxIter);
end
if strcmp(mode, 'ckm')
    run_ckm_peoria(thisDir, outRoot, baseSeed, popSize, archiveSize, mcSearch, mcTest, contMaxIter);
end
fprintf('\n[REV2] DONE (%s). Output: %s\n', mode, outRoot);
end

% =========================================================================
% 1. Layer-weight sensitivity (4 multiplexes x 3 schemes x 10 runs)
% =========================================================================
function run_layer_weights(baseDir, outRoot, baseSeed, popSize, archiveSize, mcSearch, mcTest, contMaxIter)
fprintf('\n=== [1] LAYER-WEIGHT SENSITIVITY (B=2000, runs=10) ===\n');
mux4 = {'CSAarhus','Oryctolagus','CElegans','Plasmodium'};
schemes = {'sqrt', 'equal', 'inv_sqrt'};
B = 2000; nRuns = 10;
outCsv = fullfile(outRoot, 'layer_weight_sensitivity.csv');
runsDir = fullfile(outRoot, 'weights_runs');
if ~isfolder(runsDir), mkdir(runsDir); end

for di = 1:numel(mux4)
    dsName = mux4{di};
    [A_ml, edgeCounts, S_neg, out_deg, N, k] = load_raw_instance(baseDir, dsName);
    L = numel(A_ml);
    for si = 1:numel(schemes)
        sc = schemes{si};
        switch sc
            case 'sqrt'
                w_l = sqrt(edgeCounts) / sum(sqrt(edgeCounts));
            case 'equal'
                w_l = ones(1, L) / L;
            case 'inv_sqrt'
                w_l = (1 ./ sqrt(max(edgeCounts, 1))) / sum(1 ./ sqrt(max(edgeCounts, 1)));
        end
        A_eff = build_eff(A_ml, w_l);
        [rp, ci, av] = local_sparse_to_csr(A_eff);
        for r = 1:nRuns
            rc = fullfile(runsDir, sprintf('%s_%s_r%02d.csv', dsName, sc, r));
            if isfile(rc), continue; end
            seed = baseSeed + 10000*di + 1000*si + 97*r;
            rng(seed, 'twister');
            mcS = uint32(randi([1, intmax('int32')-1], mcSearch, 1));
            mcT = uint32(randi([1, intmax('int32')-1], mcTest, 1));
            initSets = make_shared_init(A_eff, S_neg, out_deg, N, k, popSize);

            rng(seed+1, 'twister');
            o = struct('popSize', popSize, 'MC', mcSearch, 'mcSeeds', mcS, 'useAsync', 1, 'initSets', initSets);
            [a1, st] = MO_IGWO_v4(A_ml, w_l, S_neg, out_deg, k, B, archiveSize, o);

            rng(seed+2, 'twister');
            [a2, e2, ~, t2] = run_cont('NSGA2', rp, ci, av, N, k, S_neg, out_deg, popSize, B, archiveSize, contMaxIter, mcS, 1);

            tc = containers.Map('KeyType','char','ValueType','any');
            F1 = reeval_front(a1, rp, ci, av, N, S_neg, out_deg, mcT, 1, tc);
            F2 = reeval_front(a2, rp, ci, av, N, S_neg, out_deg, mcT, 1, tc);
            m = compute_metrics_2(F1, F2);
            wStr = sprintf('%.3f/%.3f/%.3f', w_l(1), w_l(2), w_l(3));
            rows = {dsName, sc, wStr, r, 'MO_IGWO_v4', st.evals, st.runtime_s, m.hv(1), m.igd(1), m.cov_2_1; ...
                    dsName, sc, wStr, r, 'NSGA2',      e2,       t2,           m.hv(2), m.igd(2), m.cov_1_2};
            writetable(cell2table(rows, 'VariableNames', {'dataset','scheme','weights','run','algorithm','unique_evals','runtime_s','hv','igd','cov_other'}), rc);
        end
        fprintf('  %s [%s] w=%s done\n', dsName, sc, sprintf('%.3f ', w_l));
    end
end
merge_dir_csvs(runsDir, outCsv);
end

% =========================================================================
% 2. Two truly asymmetric directed synthetic 3-layer multiplexes
% =========================================================================
function run_directed_synth(outRoot, baseSeed, popSize, archiveSize, mcSearch, mcTest, contMaxIter)
fprintf('\n=== [2] ASYMMETRIC DIRECTED SYNTHETIC MULTIPLEXES (B=2000, runs=10) ===\n');
N = 200; L = 3; k = 10; B = 2000; nRuns = 10;
algs = {'MO_IGWO_v4','MOPSO','MOGWO','NSGA2','MOEAD'};
runsDir = fullfile(outRoot, 'directed_runs');
if ~isfolder(runsDir), mkdir(runsDir); end

% Generate deterministic truly asymmetric directed graphs (no reciprocal expansion)
rng(20261218, 'twister');
A_dirER = cell(L, 1);
for l = 1:L
    M = sprand(N, N, 0.04) > 0;
    M(1:N+1:end) = 0;
    % Enforce strict asymmetry by keeping only one direction of random reciprocal pairs
    [ri, cj] = find(triu(M & M'));
    for idx = 1:numel(ri)
        if rand() < 0.5, M(ri(idx), cj(idx)) = 0; else, M(cj(idx), ri(idx)) = 0; end
    end
    A_dirER{l} = double(M);
end

A_dirBA = cell(L, 1);
for l = 1:L
    m0 = 5; m = 3;
    M = zeros(N, N);
    for u = 1:m0
        for v = u+1:m0
            if rand() < 0.5, M(u, v) = 1; else, M(v, u) = 1; end
        end
    end
    deg = sum(M, 1) + sum(M, 2)' + 1;
    for u = m0+1:N
        probs = deg(1:u-1) / sum(deg(1:u-1));
        targets = randsample(u-1, m, true, probs);
        targets = unique(targets);
        for v = targets
            if rand() < 0.7, M(u, v) = 1; else, M(v, u) = 1; end % asymmetric orientation
            deg(u) = deg(u) + 1; deg(v) = deg(v) + 1;
        end
    end
    A_dirBA{l} = sparse(M);
end

synthList = {'DirER200', A_dirER; 'DirBA200', A_dirBA};
for di = 1:size(synthList, 1)
    dsName = synthList{di, 1};
    A_raw = synthList{di, 2};
    A_ml = cell(L, 1); out_deg = zeros(N, 1); ec = zeros(1, L);
    recip = 0; totalArcs = 0;
    for l = 1:L
        Al = spones(sparse(A_raw{l}));
        recip = recip + nnz(Al & Al'); totalArcs = totalArcs + nnz(Al);
        cs = full(sum(Al, 1)); nz = cs > 1;
        if any(nz), Al(:, nz) = Al(:, nz) ./ cs(nz); end
        A_ml{l} = Al;
        out_deg = out_deg + full(sum(spones(Al), 2));
        ec(l) = nnz(Al);
    end
    w_l = sqrt(ec) / sum(sqrt(ec));
    [~, ord] = sort(out_deg, 'descend');
    S_neg = ord(1:k)';
    A_eff = build_eff(A_ml, w_l);
    [rp, ci, av] = local_sparse_to_csr(A_eff);
    fprintf('  %s: N=%d, L=%d, arcs=[%d,%d,%d] (total=%d, recip=%d)\n', dsName, N, L, ec(1), ec(2), ec(3), totalArcs, recip);

    for r = 1:nRuns
        rc = fullfile(runsDir, sprintf('%s_r%02d.csv', dsName, r));
        if isfile(rc), continue; end
        seed = baseSeed + 50000*di + 97*r;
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
        Fs = cell(1, 5); pooled = zeros(0, 2);
        for ai = 1:5
            Fs{ai} = reeval_front(archs{ai}, rp, ci, av, N, S_neg, out_deg, mcT, 1, tc);
            pooled = [pooled; Fs{ai}]; %#ok<AGROW>
        end
        m = compute_metrics_all(Fs, pooled);
        rows = cell(5, 8);
        for ai = 1:5
            rows(ai, :) = {dsName, r, algs{ai}, ue(ai), tc_calls(ai), rt(ai), m.hv(ai), m.igd(ai)};
        end
        writetable(cell2table(rows, 'VariableNames', {'dataset','run','algorithm','unique_evals','total_calls','runtime_s','hv','igd'}), rc);
    end
    fprintf('  %s done.\n', dsName);
end
merge_dir_csvs(runsDir, fullfile(outRoot, 'directed_synth.csv'));
end

% =========================================================================
% 3. Matched-budget cutoff check on small graphs (Dolphins B=500, CSAarhus B=350)
% =========================================================================
function run_matched_cutoff(baseDir, outRoot, baseSeed, popSize, archiveSize, mcSearch, mcTest, contMaxIter)
fprintf('\n=== [3] MATCHED-BUDGET CUTOFF CHECK (runs=10) ===\n');
specs = {'Dolphins', 500; 'CSAarhus', 350};
algs = {'MO_IGWO_v4','MOPSO','MOGWO','NSGA2','MOEAD'};
nRuns = 10;
runsDir = fullfile(outRoot, 'cutoff_runs');
if ~isfolder(runsDir), mkdir(runsDir); end

for di = 1:size(specs, 1)
    dsName = specs{di, 1}; Bcut = specs{di, 2};
    [A_ml, ec, S_neg, out_deg, N, k] = load_raw_instance(baseDir, dsName);
    w_l = sqrt(ec) / sum(sqrt(ec));
    A_eff = build_eff(A_ml, w_l);
    [rp, ci, av] = local_sparse_to_csr(A_eff);
    for r = 1:nRuns
        rc = fullfile(runsDir, sprintf('%s_B%d_r%02d.csv', dsName, Bcut, r));
        if isfile(rc), continue; end
        seed = baseSeed + 90000*di + 97*r;
        rng(seed, 'twister');
        mcS = uint32(randi([1, intmax('int32')-1], mcSearch, 1));
        mcT = uint32(randi([1, intmax('int32')-1], mcTest, 1));
        initSets = make_shared_init(A_eff, S_neg, out_deg, N, k, popSize);

        archs = cell(1, 5); ue = zeros(1, 5); rt = zeros(1, 5);
        rng(seed+1, 'twister');
        o = struct('popSize', popSize, 'MC', mcSearch, 'mcSeeds', mcS, 'useAsync', 1, 'initSets', initSets);
        [archs{1}, st] = MO_IGWO_v4(A_ml, w_l, S_neg, out_deg, k, Bcut, archiveSize, o);
        ue(1) = st.evals; rt(1) = st.runtime_s;
        for ai = 2:5
            rng(seed+ai, 'twister');
            [archs{ai}, ue(ai), ~, rt(ai)] = run_cont(algs{ai}, rp, ci, av, N, k, S_neg, out_deg, popSize, Bcut, archiveSize, contMaxIter, mcS, 1);
        end
        tc = containers.Map('KeyType','char','ValueType','any');
        Fs = cell(1, 5); pooled = zeros(0, 2);
        for ai = 1:5
            Fs{ai} = reeval_front(archs{ai}, rp, ci, av, N, S_neg, out_deg, mcT, 1, tc);
            pooled = [pooled; Fs{ai}]; %#ok<AGROW>
        end
        m = compute_metrics_all(Fs, pooled);
        rows = cell(5, 8);
        for ai = 1:5
            rows(ai, :) = {dsName, Bcut, r, algs{ai}, ue(ai), rt(ai), m.hv(ai), m.igd(ai)};
        end
        writetable(cell2table(rows, 'VariableNames', {'dataset','B_cut','run','algorithm','unique_evals','runtime_s','hv','igd'}), rc);
    end
    fprintf('  %s (B=%d) done.\n', dsName, Bcut);
end
merge_dir_csvs(runsDir, fullfile(outRoot, 'matched_cutoff.csv'));
end

% =========================================================================
% 4. Real asymmetric directed multiplex: CKM_Peoria (N=117, L=3)
%    Nomination arcs (u nominates v) are reversed to influence flow (v -> u).
% =========================================================================
function run_ckm_peoria(baseDir, outRoot, baseSeed, popSize, archiveSize, mcSearch, mcTest, contMaxIter)
fprintf('\n=== [4] REAL DIRECTED MULTIPLEX: CKM_Peoria (B=2000, runs=10) ===\n');
edgeFile = fullfile(fileparts(baseDir), 'dataset', 'CKM_Peoria_Multiplex_Social', 'CKM_Peoria_multiplex.edges');
raw = load(edgeFile); % columns: layer, u (nominator), v (nominated), weight
N = 117; L = 3; k = max(1, round(0.05 * N)); B = 2000; nRuns = 10;
A_ml = cell(L, 1); out_deg = zeros(N, 1); ec = zeros(1, L);
recip = 0; totalArcs = 0;
for l = 1:L
    sub = raw(raw(:,1) == l, :);
    u = sub(:,3); v = sub(:,2); % reverse nomination: advisor u -> advisee v
    keep = (u ~= v) & (u >= 1) & (u <= N) & (v >= 1) & (v <= N);
    Al = spones(sparse(u(keep), v(keep), 1, N, N));
    recip = recip + nnz(Al & Al'); totalArcs = totalArcs + nnz(Al);
    cs = full(sum(Al, 1)); nz = cs > 1;
    if any(nz), Al(:, nz) = Al(:, nz) ./ cs(nz); end
    A_ml{l} = Al;
    out_deg = out_deg + full(sum(spones(Al), 2));
    ec(l) = nnz(Al);
end
w_l = sqrt(ec) / sum(sqrt(ec));
[~, ord] = sort(out_deg, 'descend');
S_neg = ord(1:k)';
A_eff = build_eff(A_ml, w_l);
[rp, ci, av] = local_sparse_to_csr(A_eff);
fprintf('  CKM_Peoria: N=%d, L=%d, k=%d, arcs=[%d,%d,%d] (total=%d, recip=%d, rate=%.3f), w=[%.3f,%.3f,%.3f]\n', ...
    N, L, k, ec(1), ec(2), ec(3), totalArcs, recip, recip/totalArcs, w_l(1), w_l(2), w_l(3));

algs = {'MO_IGWO_v4','MOPSO','MOGWO','NSGA2','MOEAD'};
runsDir = fullfile(outRoot, 'ckm_runs');
if ~isfolder(runsDir), mkdir(runsDir); end

for r = 1:nRuns
    rc = fullfile(runsDir, sprintf('CKM_Peoria_r%02d.csv', r));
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
    Fs = cell(1, 5); pooled = zeros(0, 2);
    for ai = 1:5
        Fs{ai} = reeval_front(archs{ai}, rp, ci, av, N, S_neg, out_deg, mcT, 1, tc);
        pooled = [pooled; Fs{ai}]; %#ok<AGROW>
    end
    m = compute_metrics_all(Fs, pooled);
    rows = cell(5, 8);
    for ai = 1:5
        rows(ai, :) = {'CKM_Peoria', r, algs{ai}, ue(ai), tc_calls(ai), rt(ai), m.hv(ai), m.igd(ai)};
    end
    writetable(cell2table(rows, 'VariableNames', {'dataset','run','algorithm','unique_evals','total_calls','runtime_s','hv','igd'}), rc);
end
merge_dir_csvs(runsDir, fullfile(outRoot, 'ckm_peoria.csv'));
fprintf('  CKM_Peoria done.\n');
end

% =========================================================================
% Helpers
% =========================================================================
function [A_ml, edgeCounts, S_neg, out_deg, N, k] = load_raw_instance(baseDir, dsName)
map = containers.Map( ...
    {'Dolphins','CSAarhus','Oryctolagus','CElegans','Plasmodium'}, ...
    {fullfile('dataset','algperf','Dolphins','Dolphins_adj.mat'), ...
     fullfile('dataset','CSAarhus_Multiplex_Social','CSAarhus_social_adj.mat'), ...
     fullfile('dataset','Oryctolagus_Multiplex_Genetic','Oryctolagus_genetic_adj.mat'), ...
     fullfile('dataset','CElegans_Multiplex_Neuronal','CElegans_neuronal_adj.mat'), ...
     fullfile('dataset','Plasmodium_Multiplex_Genetic','Plasmodium_genetic_adj.mat')});
data = load(fullfile(baseDir, map(dsName)));
if isfield(data, 'A_cells'), A_cells = data.A_cells;
elseif isfield(data, 'A_cell'), A_cells = data.A_cell;
else, A_cells = data.A; end
if ~isfield(data, 'adjacencyConvention') || strcmp(string(data.adjacencyConvention), 'legacy_target_to_source')
    for l = 1:numel(A_cells), A_cells{l} = A_cells{l}'; end
end
L = numel(A_cells); N = size(A_cells{1}, 1);
A_ml = cell(L, 1); out_deg = zeros(N, 1); edgeCounts = zeros(1, L);
for l = 1:L
    Al = spones(sparse(double(A_cells{l})));
    cs = full(sum(Al, 1)); nz = cs > 1;
    if any(nz), Al(:, nz) = Al(:, nz) ./ cs(nz); end
    A_ml{l} = Al;
    out_deg = out_deg + full(sum(spones(Al), 2));
    edgeCounts(l) = nnz(Al);
end
k = max(1, round(0.05 * N));
[~, ord] = sort(out_deg, 'descend');
S_neg = ord(1:k)';
end

function A_eff = build_eff(A_ml, w_l)
A_eff = w_l(1) * A_ml{1};
for l = 2:numel(A_ml), A_eff = A_eff + w_l(l) * A_ml{l}; end
end

function [Archive, evals, calls, elapsed] = run_cont(name, rp, ci, av, N, k, S_neg, out_deg, popSize, budget, archiveSize, maxIter, mcSeeds, useAsync)
cache = containers.Map('KeyType','char','ValueType','any');
evals = 0; calls = 0;
    function [f1, f2] = obj(seeds)
        calls = calls + 1;
        seeds = sort(unique(seeds(:)'));
        key = sprintf('%d,', seeds);
        if isKey(cache, key), c = cache(key); f1 = c(1); f2 = c(2); return; end
        if evals >= budget, error('Rev2:Budget','done'); end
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
    if ~strcmp(ME.identifier, 'Rev2:Budget'), rethrow(ME); end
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
initSets = {};
[~, o] = sort(g2_cost(avail), 'ascend'); initSets{end+1} = sort(avail(o(1:k)));
[~, o] = sort(r0(posAvail), 'descend');  initSets{end+1} = sort(posAvail(o(1:k)));
[~, o] = sort(e0(posAvail), 'descend');  initSets{end+1} = sort(posAvail(o(1:k)));
remN = max(0, popSize - 3);
nEff = floor(remN / 3); nSw = floor(remN / 3); nUnif = remN - nEff - nSw;
for i = 1:nEff, initSets{end+1} = sort(w_sample(avail, e0(avail)+1e-6, k)); end
rN = r0(avail) / max(max(r0(avail)), 1e-9);
dN = g2_cost(avail) / max(max(g2_cost(avail)), 1);
for i = 1:nSw
    lam = (i - 0.5) / max(nSw, 1);
    initSets{end+1} = sort(w_sample(avail, lam*rN + (1-lam)*(1-dN) + 1e-3, k));
end
for i = 1:nUnif, initSets{end+1} = sort(posAvail(randperm(numel(posAvail), k))); end
initSets = vertcat(initSets{:});
end

function chosen = w_sample(pool, w, m)
w = max(w(:)', 1e-12);
u = max(rand(1, numel(pool)), 1e-15);
[~, idx] = sort(log(u) ./ w, 'descend');
chosen = pool(idx(1:m));
end

function F = reeval_front(Archive, rp, ci, av, N, S_neg, out_deg, mcSeeds, useAsync, cache)
n = numel(Archive);
raw = zeros(n, 2);
for i = 1:n
    s = sort(unique(Archive(i).SeedSet(:)'));
    key = sprintf('%d,', s);
    if isKey(cache, key), raw(i, :) = cache(key);
    else
        st = zeros(N, 1); st(s) = 1; st(S_neg) = -1;
        pos = cltm_mc_trace_mex(rp, ci, av, st, double(useAsync), mcSeeds);
        val = [-mean(pos), sum(out_deg(s))];
        cache(key) = val; raw(i, :) = val;
    end
end
F = pareto_nd_2d(raw);
end

function m = compute_metrics_2(F1, F2)
pooled = [F1; F2];
lo = min(pooled, [], 1); hi = max(pooled, [], 1); sp = max(hi - lo, 1e-6);
n1 = (F1 - lo) ./ sp; n2 = (F2 - lo) ./ sp;
refF = pareto_nd_2d([n1; n2]);
m.hv = [calc_hv_2d(n1, [1.05, 1.05]), calc_hv_2d(n2, [1.05, 1.05])];
m.igd = [calc_igd_2d(n1, refF), calc_igd_2d(n2, refF)];
m.cov_2_1 = calc_cov(F2, F1);
m.cov_1_2 = calc_cov(F1, F2);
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
for i = 1:size(refF, 1)
    d(i) = min(sqrt(sum((F - refF(i,:)).^2, 2)));
end
igd = mean(d);
end

function F = pareto_nd_2d(C)
if isempty(C), F = zeros(0, 2); return; end
[~, o] = sortrows(C, [2, 1]); C = C(o, :);
keep = false(size(C, 1), 1); bestY = inf;
for i = 1:size(C, 1)
    if C(i,1) < bestY - 1e-9
        keep(i) = true; bestY = C(i,1);
    end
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
if numel(A) > maxSz
    A = A(round(linspace(1, numel(A), maxSz)));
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

function merge_dir_csvs(d, outCsv)
fs = dir(fullfile(d, '*.csv'));
if isempty(fs), return; end
T = [];
for i = 1:numel(fs), T = [T; readtable(fullfile(d, fs(i).name))]; end %#ok<AGROW>
writetable(T, outCsv);
end
