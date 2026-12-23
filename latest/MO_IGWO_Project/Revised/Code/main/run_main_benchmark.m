function run_main_benchmark(datasets, algs, nRuns, B)
%RUN_MAIN_BENCHMARK  Stage 3 unified main benchmark (30 paired CRN runs).
%   - All networks loaded via load_network_revised (strict self-loop removal).
%   - Uses fixed theoretical normalization [0, N] x [C_min, C_max].
%   - Evaluates against independent reference fronts from Stage 1.
%   - Supports 5 algorithms: MO_IGWO_v4, NSGA2, MOPSO, MOGWO, MOEAD.
%   - Saves full experiment .mat record, per-run .csv, and re-evaluated front .csv
%     (including sigma_P, sigma_N, g2, seeds) for every (dataset, run, algorithm).
%   - Skips already-completed (dataset, run, algorithm) files so it is 100% resumable.

if nargin < 1 || isempty(datasets)
    datasets = {'Dolphins','CSAarhus','CKM_Peoria','Oryctolagus','WS200','ER200','BA200','NetScience','CElegans','Plasmodium'};
elseif ischar(datasets) || isstring(datasets)
    datasets = cellstr(datasets);
end
if nargin < 2 || isempty(algs)
    algs = {'MO_IGWO_v4','NSGA2','MOPSO','MOGWO','MOEAD'};
elseif ischar(algs) || isstring(algs)
    algs = cellstr(algs);
end
if nargin < 3 || isempty(nRuns), nRuns = 30; end
if nargin < 4 || isempty(B), B = 2000; end

setup_revised_paths();
revDir = fullfile(fileparts(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))))), 'MO_IGWO_Project', 'Revised');
resRoot = fullfile(revDir, 'Results', 'main_benchmark');
refRoot = fullfile(revDir, 'Results', 'reference_fronts');
logDir  = fullfile(revDir, 'Logs');
if ~isfolder(resRoot), mkdir(resRoot); end

popSize = 40; archiveSize = 100; R_train = 200; R_test = 1000; contMaxIter = 150;
baseSeed = 20261217;

% Note: serial execution by default avoids MATLAB ProcessPool JVM RAM exhaustion on Windows.
% To parallelize safely, run separate subsets of datasets in 2-3 independent MATLAB sessions.

for di = 1:numel(datasets)
    ds = datasets{di};
    net = load_network_revised(ds);
    rf = load(fullfile(refRoot, sprintf('%s_ref.mat', ds)), 'refData');
    refN = rf.refData.F_norm;
    dsDir = fullfile(resRoot, ds);
    if ~isfolder(dsDir), mkdir(dsDir); end
    frontDir = fullfile(dsDir, 'fronts');
    matDir = fullfile(dsDir, 'records');
    if ~isfolder(frontDir), mkdir(frontDir); end
    if ~isfolder(matDir), mkdir(matDir); end

    all9 = {'Dolphins','NetScience','WS200','ER200','BA200','CSAarhus','Oryctolagus','CElegans','Plasmodium'};
    if strcmp(ds, 'CKM_Peoria') || strcmp(ds, 'CKM-Peoria')
        dsSeedBase = 20261218 + 70000;
    else
        origIdx = find(strcmp(all9, ds), 1);
        if isempty(origIdx), error('Unknown dataset for seed mapping: %s', ds); end
        dsSeedBase = 20261217 + 10000 * origIdx;
    end
    fprintf('\n[MAIN] %s (N=%d, k=%d, C=[%d,%d], nRuns=%d, B=%d, seedBase=%d, algs=%s)\n', ...
        ds, net.N, net.kP, net.C_min, net.C_max, nRuns, B, dsSeedBase, strjoin(algs, ','));
    tDs = tic;

    % Build task list of missing (r, ai)
    tasks = [];
    for r = 1:nRuns
        for ai = 1:numel(algs)
            matFile = fullfile(matDir, sprintf('r%02d_%s.mat', r, algs{ai}));
            if ~isfile(matFile)
                tasks(end+1, :) = [r, ai]; %#ok<AGROW>
            end
        end
    end
    fprintf('  Pending tasks: %d / %d\n', size(tasks, 1), nRuns * numel(algs));

    nT = size(tasks, 1);
    for ti = 1:nT
        r = tasks(ti, 1);
        ai = tasks(ti, 2);
        algName = algs{ai};
        seed = dsSeedBase + 97 * r;
        rng(seed, 'twister');
        mcS = uint32(randi([1, intmax('int32') - 1], R_train, 1));
        mcT = uint32(randi([1, intmax('int32') - 1], R_test, 1));
        initSets = make_shared_init_revised(net, popSize);

        algHash = sum(double(algName)) * 7;
        rng(seed + algHash, 'twister');

        switch algName
            case 'MO_IGWO_v4'
                o = struct('popSize', popSize, 'MC', R_train, 'mcSeeds', mcS, 'useAsync', 1, 'initSets', initSets);
                [A, st] = MO_IGWO_v4(net.A_ml, net.w_l, net.S_neg, net.out_deg, net.kP, B, archiveSize, o);
                st.totalCalls = st.evals + st.cacheHits;
                st.duplicateRate = st.cacheHits / max(1, st.totalCalls);
                st.feasibleRate = 1.0;
            case {'NSGA2','MOPSO','MOGWO','MOEAD'}
                [A, st] = run_cont_revised(algName, net, popSize, B, archiveSize, contMaxIter, mcS, 1);
            otherwise
                error('Unknown algorithm: %s', algName);
        end

        % Independent re-evaluation on mcT (recording BOTH sigma_P and sigma_N)
        nA = numel(A);
        sigP = zeros(nA, 1); sigN = zeros(nA, 1); g2 = zeros(nA, 1);
        seedsMat = zeros(nA, net.kP);
        for j = 1:nA
            sj = sort(unique(A(j).SeedSet(:)'));
            if numel(sj) ~= net.kP || any(~ismember(sj, net.U))
                sj = repair_fixed_cardinality(sj, net.U, net.kP, []);
            end
            seedsMat(j, :) = sj;
            z = zeros(net.N, 1); z(net.S_neg) = -1; z(sj) = 1;
            [p, n] = cltm_mc_trace_mex(net.rp, net.ci, net.av, z, 1.0, mcT);
            sigP(j) = mean(p); sigN(j) = mean(n); g2(j) = sum(net.out_deg(sj));
        end
        F_min = [-sigP, g2];
        [F_nd, keepIdx] = pareto_nd_2d(F_min);
        sigP_nd = -F_nd(:, 1); sigN_nd = sigN(keepIdx); g2_nd = F_nd(:, 2);
        seeds_nd = seedsMat(keepIdx, :);

        Fn = normalize_objectives(F_nd, net.N, net.C_min, net.C_max);
        hv   = calculate_HV(Fn, [1.05, 1.05]);
        igd  = calculate_IGD(Fn, refN);
        igdp = calculate_IGDplus(Fn, refN);
        gd   = calculate_GD(Fn, refN);
        gdp  = calculate_GDplus(Fn, refN);
        sp   = calculate_spacing(Fn);

        rec = struct();
        rec.network = ds; rec.algorithm = algName; rec.run_id = r;
        rec.random_seed = seed; rec.alg_seed = seed + algHash;
        rec.negative_seed_method = 'top_out_degree';
        rec.negative_seed_set = net.S_neg;
        rec.kP = net.kP; rec.kN = net.kN; rec.budget = B;
        rec.R_train = R_train; rec.R_test = R_test;
        rec.unique_evaluations = st.evals; rec.cache_hits = st.cacheHits;
        rec.total_calls = st.totalCalls; rec.duplicate_rate = st.duplicateRate;
        rec.feasible_rate = st.feasibleRate; rec.runtime_s = st.runtime_s;
        rec.n_nd = size(F_nd, 1);
        rec.HV = hv; rec.IGD = igd; rec.IGDplus = igdp;
        rec.GD = gd; rec.GDplus = gdp; rec.Spacing = sp;
        rec.sigma_P = sigP_nd; rec.sigma_N = sigN_nd; rec.g2 = g2_nd;
        rec.seeds = seeds_nd;
        rec.code_version = 'revised_v1';

        save_rec_mat(fullfile(matDir, sprintf('r%02d_%s.mat', r, algName)), rec);
        save_front_rev(fullfile(frontDir, sprintf('r%02d_%s.csv', r, algName)), sigP_nd, sigN_nd, g2_nd, seeds_nd);
        if mod(ti, 15) == 0 || ti == nT
            fprintf('  [%s] %d/%d done (last: r%02d %s HV=%.5f IGD=%.5f %.1fs)\n', ds, ti, nT, r, algName, hv, igd, st.runtime_s);
        end
    end
    fprintf('[MAIN] %s done in %.1f s (%.1f min)\n', ds, toc(tDs), toc(tDs)/60);
end
end

function save_rec_mat(fp, experiment)
save(fp, 'experiment');
end

function save_front_rev(fp, sp, sn, g2, seeds)
sStr = cell(size(seeds, 1), 1);
for i = 1:size(seeds, 1), sStr{i} = strjoin(string(seeds(i,:)), ';'); end
T = table(sp, sn, g2, sStr, 'VariableNames', {'sigma_P','sigma_N','g2','seeds'});
writetable(T, fp);
end

function [Archive, st] = run_cont_revised(name, net, popSize, budget, archiveSize, maxIter, mcS, useAsync)
cache = containers.Map('KeyType','char','ValueType','any');
evals = 0; calls = 0; hits = 0;
N = net.N; k = net.kP; S_neg = net.S_neg; out_deg = net.out_deg;
    function [f1, f2] = obj(seeds)
        calls = calls + 1;
        seeds = sort(unique(seeds(:)'));
        key = sprintf('%d,', seeds);
        if isKey(cache, key)
            hits = hits + 1; c = cache(key); f1 = c(1); f2 = c(2); return;
        end
        if evals >= budget
            error('RevMain:Budget', 'done');
        end
        evals = evals + 1;
        z = zeros(N, 1); z(S_neg) = -1; z(seeds) = 1;
        p = cltm_mc_trace_mex(net.rp, net.ci, net.av, z, double(useAsync), mcS);
        f1 = mean(p); f2 = sum(out_deg(seeds));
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
    if ~strcmp(ME.identifier, 'RevMain:Budget'), rethrow(ME); end
end
st.runtime_s = toc(t0);
st.evals = evals; st.cacheHits = hits; st.totalCalls = calls;
st.duplicateRate = hits / max(1, calls); st.feasibleRate = 1.0;
kl = keys(cache);
C = zeros(numel(kl), 2); S = cell(numel(kl), 1);
for i = 1:numel(kl)
    c = cache(kl{i}); C(i,:) = [-c(1), c(2)]; S{i} = sscanf(kl{i}, '%d,')';
end
[~, idx] = pareto_nd_2d(C);
if numel(idx) > archiveSize, idx = idx(round(linspace(1, numel(idx), archiveSize))); end
Archive = struct('SeedSet', {}, 'Cost', {});
for i = 1:numel(idx)
    Archive(i) = struct('SeedSet', S{idx(i)}, 'Cost', C(idx(i), :)');
end
end
