function run_v4_full_experiments(suite, datasets, opts)
%RUN_V4_FULL_EXPERIMENTS  Publication-grade, resume-safe experiment suite for MO_IGWO_v4.
%
%   Addresses all reviewer requirements under strict equal-evaluation fairness:
%     - Exact unique-evaluation budget B (with identical seed-set caching)
%     - Unified CRN mcSeedsSearch during optimization across all methods in a run
%     - Independent out-of-sample re-evaluation on fresh mcSeedsTest
%     - Shared precomputed effective CSR graph (identical CLTM kernel)
%     - Per-run resume support: skips already-finished runs automatically
%     - Saves raw metrics, exact eval/call counts, wall-clock runtime,
%       set coverage, and every re-evaluated non-dominated front + seed sets.
%
%   Usage:
%     run_v4_full_experiments('all')
%     run_v4_full_experiments('main', {'CSAarhus','Oryctolagus'})
%     run_v4_full_experiments('ablation', {'CElegans','Plasmodium'})
%     run_v4_full_experiments('sensitivity', {'CSAarhus','CElegans'})
%     run_v4_full_experiments('robustness', {'CSAarhus','CElegans'})
%     run_v4_full_experiments('main', {'CSAarhus'}, struct('nRunsMain', 2, 'B', 400, 'mcSearch', 100, 'mcTest', 200))
%
%   Suites:
%     'main'        - 9 datasets x 30 runs: MO_IGWO_v4 vs DiscreteNSGA2 (same init),
%                     RandomSwap (same init), NSGA2, MOPSO, MOGWO, MOEAD + centrality singletons
%     'ablation'    - 4 multiplexes x 10 runs: v4_full, noTrace, noCross, noHVGap, noLongRange, noInitPrior
%     'sensitivity' - 3 multiplexes x 10 runs: one-at-a-time Kcand, popSize, archiveSize, pCrossRange, wLeaders
%     'robustness'  - 4 multiplexes x 10 runs: k_O/k_P in {0.5, 1.0, 2.0} and Sync vs Async CLTM
%     'all'         - runs all four suites sequentially

if nargin < 1 || isempty(suite), suite = 'all'; end
if nargin < 2, datasets = {}; end
if nargin < 3 || isempty(opts), opts = struct(); end

thisDir = fileparts(mfilename('fullpath'));
if isempty(thisDir), thisDir = pwd; end
cd(thisDir);
addpath(thisDir, fullfile(thisDir, 'models'), fullfile(thisDir, 'algorithms'), fullfile(thisDir, 'utils'));

if exist('cltm_mc_trace_mex', 'file') ~= 3
    fprintf('cltm_mc_trace_mex not found; attempting compile_cltm_trace_mex...\n');
    compile_cltm_trace_mex();
end

cfg = default_cfg(opts);
outRoot = fullfile(thisDir, 'experiment_results', cfg.outName);
if ~isfolder(outRoot), mkdir(outRoot); end
save_meta(fullfile(outRoot, 'suite_config.json'), cfg);

all9 = {'Dolphins','NetScience','WS200','ER200','BA200','CSAarhus','Oryctolagus','CElegans','Plasmodium'};
mux4 = {'CSAarhus','Oryctolagus','CElegans','Plasmodium'};
mux3 = {'CSAarhus','CElegans','Plasmodium'};

suite = lower(strtrim(char(suite)));
if strcmp(suite, 'all')
    suites = {'main','ablation','sensitivity','robustness'};
else
    suites = {suite};
end

for si = 1:numel(suites)
    sName = suites{si};
    switch sName
        case 'main'
            dsList = pick_ds(datasets, all9);
            run_suite_main(thisDir, outRoot, dsList, cfg);
        case 'ablation'
            dsList = pick_ds(datasets, mux4);
            run_suite_ablation(thisDir, outRoot, dsList, cfg);
        case 'sensitivity'
            dsList = pick_ds(datasets, mux3);
            run_suite_sensitivity(thisDir, outRoot, dsList, cfg);
        case 'robustness'
            dsList = pick_ds(datasets, mux4);
            run_suite_robustness(thisDir, outRoot, dsList, cfg);
        otherwise
            error('V4Full:BadSuite', 'Unknown suite: %s', sName);
    end
end

fprintf('\nALL REQUESTED SUITES COMPLETE. Output root: %s\n', outRoot);
end

% =========================================================================
% Configuration
% =========================================================================
function cfg = default_cfg(opts)
cfg.outName       = 'v4_full';
cfg.B             = 2000;   % exact unique CLTM evaluations per algorithm per run
cfg.popSize       = 40;     % shared initial population size
cfg.archiveSize   = 100;    % shared maximum archive capacity
cfg.mcSearch      = 200;    % MC replicates during optimization (CRN)
cfg.mcTest        = 1000;   % independent MC replicates for final re-evaluation
cfg.nRunsMain     = 30;
cfg.nRunsAblation = 10;
cfg.nRunsSens     = 10;
cfg.nRunsRobust   = 10;
cfg.contMaxIter   = 150;    % iteration cap for continuous baselines (prevents duplicate spinning)
cfg.baseSeed      = 20261217;
cfg.saveFronts    = true;
fn = fieldnames(opts);
for i = 1:numel(fn)
    if isfield(cfg, fn{i}) && ~isempty(opts.(fn{i}))
        cfg.(fn{i}) = opts.(fn{i});
    end
end
end

function dsList = pick_ds(userDs, defaultDs)
if isempty(userDs)
    dsList = defaultDs;
elseif ischar(userDs) || isstring(userDs)
    dsList = cellstr(userDs);
else
    dsList = userDs;
end
end

% =========================================================================
% Suite 1: Main 9-dataset comparison (30 runs)
% =========================================================================
function run_suite_main(baseDir, outRoot, dsList, cfg)
sDir = fullfile(outRoot, 'main');
ensure_dir(sDir);
algs = {'MO_IGWO_v4','DiscreteNSGA2','RandomSwap','NSGA2','MOPSO','MOGWO','MOEAD'};
nA = numel(algs);

fprintf('\n================ SUITE 1: MAIN (B=%d, MC=%d/%d, runs=%d) ================\n', ...
    cfg.B, cfg.mcSearch, cfg.mcTest, cfg.nRunsMain);

for di = 1:numel(dsList)
    dsName = dsList{di};
    dsDir = fullfile(sDir, dsName);
    ensure_dir(dsDir);
    runsDir = fullfile(dsDir, 'runs');
    frontsDir = fullfile(dsDir, 'fronts');
    ensure_dir(runsDir);
    if cfg.saveFronts, ensure_dir(frontsDir); end

    [A_ml, w_l, S_neg, out_deg, N, k] = load_instance(baseDir, dsName, 1.0);
    A_eff = build_eff(A_ml, w_l);
    [rp, ci, av] = local_sparse_to_csr(A_eff);
    fprintf('\n[MAIN] %s (N=%d, L=%d, k_P=k_O=%d)\n', dsName, N, numel(A_ml), k);

    % Centrality singletons (evaluated once on deterministic seed block)
    centFile = fullfile(dsDir, 'centrality_singletons.csv');
    if ~isfile(centFile)
        rng(cfg.baseSeed + 9999 + sum(double(dsName)), 'twister');
        mcCent = uint32(randi([1, intmax('int32') - 1], cfg.mcTest, 1));
        save_centrality_singletons(centFile, A_eff, rp, ci, av, N, k, S_neg, out_deg, mcCent);
    end

    for r = 1:cfg.nRunsMain
        runCsv = fullfile(runsDir, sprintf('run_%02d.csv', r));
        if isfile(runCsv)
            continue;
        end
        seed = cfg.baseSeed + 10000 * di + 97 * r;
        rng(seed, 'twister');
        mcSearch = uint32(randi([1, intmax('int32') - 1], cfg.mcSearch, 1));
        mcTest   = uint32(randi([1, intmax('int32') - 1], cfg.mcTest, 1));
        initSets = make_shared_init(A_eff, S_neg, out_deg, N, k, cfg.popSize);

        archs = cell(1, nA);
        uEvals = zeros(1, nA);
        tCalls = zeros(1, nA);
        rTimes = zeros(1, nA);

        % 1. MO_IGWO_v4
        rng(seed + 1, 'twister');
        o = struct('popSize', cfg.popSize, 'MC', cfg.mcSearch, 'mcSeeds', mcSearch, ...
                   'useAsync', 1, 'initSets', initSets);
        [archs{1}, st] = MO_IGWO_v4(A_ml, w_l, S_neg, out_deg, k, cfg.B, cfg.archiveSize, o);
        uEvals(1) = st.evals; tCalls(1) = st.evals + st.cacheHits; rTimes(1) = st.runtime_s;

        % 2. DiscreteNSGA2 (same init)
        rng(seed + 2, 'twister');
        [archs{2}, uEvals(2), tCalls(2), rTimes(2)] = run_discrete_nsga2( ...
            rp, ci, av, N, k, S_neg, out_deg, initSets, cfg.B, cfg.archiveSize, mcSearch, 1);

        % 3. RandomSwap (same init)
        rng(seed + 3, 'twister');
        [archs{3}, uEvals(3), tCalls(3), rTimes(3)] = run_random_swap( ...
            rp, ci, av, N, k, S_neg, out_deg, initSets, cfg.B, cfg.archiveSize, mcSearch, 1);

        % 4..7 Continuous baselines (NSGA2, MOPSO, MOGWO, MOEAD)
        for bi = 4:7
            rng(seed + bi, 'twister');
            [archs{bi}, uEvals(bi), tCalls(bi), rTimes(bi)] = run_continuous_baseline( ...
                algs{bi}, rp, ci, av, N, k, S_neg, out_deg, cfg.popSize, cfg.B, ...
                cfg.archiveSize, cfg.contMaxIter, mcSearch, 1);
        end

        % Independent re-evaluation on fresh mcTest
        testCache = containers.Map('KeyType', 'char', 'ValueType', 'any');
        fronts = cell(1, nA);
        seedCell = cell(1, nA);
        pooled = zeros(0, 2);
        for ai = 1:nA
            [fronts{ai}, seedCell{ai}] = reeval_front_cached( ...
                archs{ai}, rp, ci, av, N, S_neg, out_deg, mcTest, 1, testCache);
            pooled = [pooled; fronts{ai}]; %#ok<AGROW>
            if cfg.saveFronts
                save_front_csv(fullfile(frontsDir, sprintf('r%02d_%s.csv', r, algs{ai})), fronts{ai}, seedCell{ai});
            end
        end

        metrics = compute_metrics_against_v4(fronts, pooled);
        rows = cell(nA, 12);
        for ai = 1:nA
            rows(ai, :) = {dsName, r, algs{ai}, uEvals(ai), tCalls(ai), rTimes(ai), ...
                metrics.hv(ai), metrics.igd(ai), metrics.igd_plus(ai), metrics.n_nd(ai), ...
                metrics.cov_alg_v4(ai), metrics.cov_v4_alg(ai)};
        end
        T = cell2table(rows, 'VariableNames', {'dataset','run','algorithm','unique_evals', ...
            'total_calls','runtime_s','hv','igd','igd_plus','n_nd','cov_alg_v4','cov_v4_alg'});
        writetable(T, runCsv);
        fprintf('  r%02d/%02d | HV: v4=%.4f dNSGA=%.4f RS=%.4f NSGA=%.4f MOPSO=%.4f MOGWO=%.4f MOEAD=%.4f | t=%.1fs\n', ...
            r, cfg.nRunsMain, metrics.hv(1), metrics.hv(2), metrics.hv(3), ...
            metrics.hv(4), metrics.hv(5), metrics.hv(6), metrics.hv(7), sum(rTimes));
    end

    merge_run_csvs(runsDir, fullfile(dsDir, 'all_runs.csv'));
end
merge_dataset_csvs(sDir, dsList, fullfile(sDir, 'main_all_datasets.csv'));
end

% =========================================================================
% Suite 2: Ablation (4 multiplexes x 10 runs, shared init)
% =========================================================================
function run_suite_ablation(baseDir, outRoot, dsList, cfg)
sDir = fullfile(outRoot, 'ablation');
ensure_dir(sDir);
variants = {'v4_full','v4_noTrace','v4_noCross','v4_noHVGap','v4_noLongRange','v4_noInitPrior'};
nV = numel(variants);

fprintf('\n================ SUITE 2: ABLATION (B=%d, runs=%d) ================\n', cfg.B, cfg.nRunsAblation);
for di = 1:numel(dsList)
    dsName = dsList{di};
    dsDir = fullfile(sDir, dsName);
    runsDir = fullfile(dsDir, 'runs');
    ensure_dir(runsDir);

    [A_ml, w_l, S_neg, out_deg, N, k] = load_instance(baseDir, dsName, 1.0);
    A_eff = build_eff(A_ml, w_l);
    [rp, ci, av] = local_sparse_to_csr(A_eff);
    fprintf('\n[ABLATION] %s (N=%d, k=%d)\n', dsName, N, k);

    for r = 1:cfg.nRunsAblation
        runCsv = fullfile(runsDir, sprintf('run_%02d.csv', r));
        if isfile(runCsv), continue; end

        seed = cfg.baseSeed + 200000 + 10000 * di + 97 * r;
        rng(seed, 'twister');
        mcSearch = uint32(randi([1, intmax('int32') - 1], cfg.mcSearch, 1));
        mcTest   = uint32(randi([1, intmax('int32') - 1], cfg.mcTest, 1));
        initSets = make_shared_init(A_eff, S_neg, out_deg, N, k, cfg.popSize);
        randInit = make_random_init(S_neg, out_deg, N, k, cfg.popSize);

        baseO = struct('popSize', cfg.popSize, 'MC', cfg.mcSearch, 'mcSeeds', mcSearch, ...
                       'useAsync', 1, 'initSets', initSets);
        archs = cell(1, nV); uEvals = zeros(1, nV); tCalls = zeros(1, nV); rTimes = zeros(1, nV);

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
            uEvals(vi) = st.evals; tCalls(vi) = st.evals + st.cacheHits; rTimes(vi) = st.runtime_s;
        end

        testCache = containers.Map('KeyType', 'char', 'ValueType', 'any');
        fronts = cell(1, nV); pooled = zeros(0, 2);
        for vi = 1:nV
            fronts{vi} = reeval_front_cached(archs{vi}, rp, ci, av, N, S_neg, out_deg, mcTest, 1, testCache);
            pooled = [pooled; fronts{vi}]; %#ok<AGROW>
        end
        metrics = compute_metrics_against_v4(fronts, pooled);

        rows = cell(nV, 12);
        for vi = 1:nV
            rows(vi, :) = {dsName, r, variants{vi}, uEvals(vi), tCalls(vi), rTimes(vi), ...
                metrics.hv(vi), metrics.igd(vi), metrics.igd_plus(vi), metrics.n_nd(vi), ...
                metrics.cov_alg_v4(vi), metrics.cov_v4_alg(vi)};
        end
        writetable(cell2table(rows, 'VariableNames', {'dataset','run','algorithm','unique_evals', ...
            'total_calls','runtime_s','hv','igd','igd_plus','n_nd','cov_alg_v4','cov_v4_alg'}), runCsv);
        fprintf('  r%02d/%02d | HV: full=%.4f -Tr=%.4f -Cr=%.4f -HV=%.4f -LR=%.4f -Init=%.4f\n', ...
            r, cfg.nRunsAblation, metrics.hv(1), metrics.hv(2), metrics.hv(3), ...
            metrics.hv(4), metrics.hv(5), metrics.hv(6));
    end
    merge_run_csvs(runsDir, fullfile(dsDir, 'all_runs.csv'));
end
merge_dataset_csvs(sDir, dsList, fullfile(sDir, 'ablation_all_datasets.csv'));
end

% =========================================================================
% Suite 3: Parameter Sensitivity (3 multiplexes x 10 runs, one-at-a-time)
% =========================================================================
function run_suite_sensitivity(baseDir, outRoot, dsList, cfg)
sDir = fullfile(outRoot, 'sensitivity');
ensure_dir(sDir);

% {param_name, label, field, value}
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

fprintf('\n================ SUITE 3: SENSITIVITY (B=%d, runs=%d) ================\n', cfg.B, cfg.nRunsSens);
for di = 1:numel(dsList)
    dsName = dsList{di};
    dsDir = fullfile(sDir, dsName);
    runsDir = fullfile(dsDir, 'runs');
    ensure_dir(runsDir);

    [A_ml, w_l, S_neg, out_deg, N, k] = load_instance(baseDir, dsName, 1.0);
    A_eff = build_eff(A_ml, w_l);
    [rp, ci, av] = local_sparse_to_csr(A_eff);
    fprintf('\n[SENS] %s (N=%d, k=%d)\n', dsName, N, k);

    for r = 1:cfg.nRunsSens
        runCsv = fullfile(runsDir, sprintf('run_%02d.csv', r));
        if isfile(runCsv), continue; end

        seed = cfg.baseSeed + 400000 + 10000 * di + 97 * r;
        rng(seed, 'twister');
        mcSearch = uint32(randi([1, intmax('int32') - 1], cfg.mcSearch, 1));
        mcTest   = uint32(randi([1, intmax('int32') - 1], cfg.mcTest, 1));

        archs = cell(1, nL); uEvals = zeros(1, nL); rTimes = zeros(1, nL);
        for li = 1:nL
            rng(seed + li, 'twister');
            o = struct('popSize', cfg.popSize, 'MC', cfg.mcSearch, 'mcSeeds', mcSearch, 'useAsync', 1);
            Na = cfg.archiveSize;
            fld = levels{li, 3}; val = levels{li, 4};
            if strcmp(fld, 'archiveSize')
                Na = val;
            elseif ~isempty(fld)
                o.(fld) = val;
            end
            [archs{li}, st] = MO_IGWO_v4(A_ml, w_l, S_neg, out_deg, k, cfg.B, Na, o);
            uEvals(li) = st.evals; rTimes(li) = st.runtime_s;
        end

        testCache = containers.Map('KeyType', 'char', 'ValueType', 'any');
        fronts = cell(1, nL); pooled = zeros(0, 2);
        for li = 1:nL
            fronts{li} = reeval_front_cached(archs{li}, rp, ci, av, N, S_neg, out_deg, mcTest, 1, testCache);
            pooled = [pooled; fronts{li}]; %#ok<AGROW>
        end
        metrics = compute_metrics_against_v4(fronts, pooled);

        rows = cell(nL, 9);
        for li = 1:nL
            rows(li, :) = {dsName, r, levels{li, 1}, levels{li, 2}, uEvals(li), rTimes(li), ...
                metrics.hv(li), metrics.igd(li), metrics.n_nd(li)};
        end
        writetable(cell2table(rows, 'VariableNames', {'dataset','run','param','level', ...
            'unique_evals','runtime_s','hv','igd','n_nd'}), runCsv);
        fprintf('  r%02d/%02d | HV default=%.4f range=[%.4f, %.4f]\n', ...
            r, cfg.nRunsSens, metrics.hv(1), min(metrics.hv), max(metrics.hv));
    end
    merge_run_csvs(runsDir, fullfile(dsDir, 'all_runs.csv'));
end
merge_dataset_csvs(sDir, dsList, fullfile(sDir, 'sensitivity_all_datasets.csv'));
end

% =========================================================================
% Suite 4: Robustness (k_O/k_P ratio & Sync vs Async CLTM)
% =========================================================================
function run_suite_robustness(baseDir, outRoot, dsList, cfg)
sDir = fullfile(outRoot, 'robustness');
ensure_dir(sDir);

% {scenario, koRatio, useAsync}
scenarios = { ...
    'ko_0.5_async', 0.5, 1; ...
    'ko_1.0_async', 1.0, 1; ...
    'ko_2.0_async', 2.0, 1; ...
    'ko_1.0_sync',  1.0, 0  ...
};
algs = {'MO_IGWO_v4','DiscreteNSGA2','RandomSwap','NSGA2'};
nA = numel(algs);

fprintf('\n================ SUITE 4: ROBUSTNESS (B=%d, runs=%d) ================\n', cfg.B, cfg.nRunsRobust);
for di = 1:numel(dsList)
    dsName = dsList{di};
    dsDir = fullfile(sDir, dsName);
    runsDir = fullfile(dsDir, 'runs');
    ensure_dir(runsDir);
    fprintf('\n[ROBUST] %s\n', dsName);

    for scIdx = 1:size(scenarios, 1)
        scName = scenarios{scIdx, 1};
        koRatio = scenarios{scIdx, 2};
        useAsync = scenarios{scIdx, 3};
        [A_ml, w_l, S_neg, out_deg, N, k] = load_instance(baseDir, dsName, koRatio);
        A_eff = build_eff(A_ml, w_l);
        [rp, ci, av] = local_sparse_to_csr(A_eff);

        for r = 1:cfg.nRunsRobust
            runCsv = fullfile(runsDir, sprintf('%s_run_%02d.csv', scName, r));
            if isfile(runCsv), continue; end

            seed = cfg.baseSeed + 600000 + 10000 * di + 1000 * scIdx + 97 * r;
            rng(seed, 'twister');
            mcSearch = uint32(randi([1, intmax('int32') - 1], cfg.mcSearch, 1));
            mcTest   = uint32(randi([1, intmax('int32') - 1], cfg.mcTest, 1));
            initSets = make_shared_init(A_eff, S_neg, out_deg, N, k, cfg.popSize);

            archs = cell(1, nA); uEvals = zeros(1, nA); rTimes = zeros(1, nA);
            rng(seed + 1, 'twister');
            o = struct('popSize', cfg.popSize, 'MC', cfg.mcSearch, 'mcSeeds', mcSearch, ...
                       'useAsync', useAsync, 'initSets', initSets);
            [archs{1}, st] = MO_IGWO_v4(A_ml, w_l, S_neg, out_deg, k, cfg.B, cfg.archiveSize, o);
            uEvals(1) = st.evals; rTimes(1) = st.runtime_s;

            rng(seed + 2, 'twister');
            [archs{2}, uEvals(2), ~, rTimes(2)] = run_discrete_nsga2( ...
                rp, ci, av, N, k, S_neg, out_deg, initSets, cfg.B, cfg.archiveSize, mcSearch, useAsync);

            rng(seed + 3, 'twister');
            [archs{3}, uEvals(3), ~, rTimes(3)] = run_random_swap( ...
                rp, ci, av, N, k, S_neg, out_deg, initSets, cfg.B, cfg.archiveSize, mcSearch, useAsync);

            rng(seed + 4, 'twister');
            [archs{4}, uEvals(4), ~, rTimes(4)] = run_continuous_baseline( ...
                'NSGA2', rp, ci, av, N, k, S_neg, out_deg, cfg.popSize, cfg.B, ...
                cfg.archiveSize, cfg.contMaxIter, mcSearch, useAsync);

            testCache = containers.Map('KeyType', 'char', 'ValueType', 'any');
            fronts = cell(1, nA); pooled = zeros(0, 2);
            for ai = 1:nA
                fronts{ai} = reeval_front_cached(archs{ai}, rp, ci, av, N, S_neg, out_deg, mcTest, useAsync, testCache);
                pooled = [pooled; fronts{ai}]; %#ok<AGROW>
            end
            metrics = compute_metrics_against_v4(fronts, pooled);

            rows = cell(nA, 11);
            for ai = 1:nA
                rows(ai, :) = {dsName, scName, koRatio, useAsync, numel(S_neg), r, algs{ai}, ...
                    uEvals(ai), rTimes(ai), metrics.hv(ai), metrics.igd(ai)};
            end
            writetable(cell2table(rows, 'VariableNames', {'dataset','scenario','ko_ratio', ...
                'use_async','k_O','run','algorithm','unique_evals','runtime_s','hv','igd'}), runCsv);
        end
        fprintf('  %s done (k_O=%d, async=%d)\n', scName, numel(S_neg), useAsync);
    end
    merge_run_csvs(runsDir, fullfile(dsDir, 'all_runs.csv'));
end
merge_dataset_csvs(sDir, dsList, fullfile(sDir, 'robustness_all_datasets.csv'));
end

% =========================================================================
% Baselines (identical CSR, CRN, cache, exact unique-eval budget)
% =========================================================================
function [Archive, evals, calls, elapsed] = run_continuous_baseline(name, rp, ci, av, N, k, S_neg, out_deg, popSize, budget, archiveSize, maxIter, mcSeeds, useAsync)
cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
evals = 0; calls = 0;
    function [f1, f2] = obj(seeds)
        calls = calls + 1;
        seeds = sort(unique(seeds(:)'));
        key = sprintf('%d,', seeds);
        if isKey(cache, key)
            c = cache(key); f1 = c(1); f2 = c(2); return;
        end
        if evals >= budget
            error('V4Full:Budget', 'done');
        end
        evals = evals + 1;
        st = zeros(N, 1); st(seeds) = 1; st(S_neg) = -1;
        pos = cltm_mc_trace_mex(rp, ci, av, st, double(useAsync), mcSeeds);
        f1 = mean(pos); f2 = sum(out_deg(seeds));
        cache(key) = [f1, f2];
    end
t0 = tic;
try
    switch name
        case 'NSGA2'
            evalc('NSGA2(@obj, N, k, popSize, maxIter, archiveSize, out_deg, S_neg);');
        case 'MOPSO'
            evalc('MOPSO(@obj, N, k, popSize, maxIter, archiveSize, S_neg, out_deg, 0.0);');
        case 'MOGWO'
            evalc('MOGWO_Standard(@obj, N, k, popSize, maxIter, archiveSize, S_neg, out_deg, 0.0);');
        case 'MOEAD'
            evalc('MOEAD(@obj, N, k, popSize, maxIter, archiveSize, out_deg, S_neg);');
    end
catch ME
    if ~strcmp(ME.identifier, 'V4Full:Budget'), rethrow(ME); end
end
elapsed = toc(t0);
% Rebuild full ND front from all cached unique solutions (generous to baselines)
kl = keys(cache);
Archive = struct('SeedSet', {}, 'Cost', {});
for i = 1:numel(kl)
    c = cache(kl{i});
    Archive(end+1) = struct('SeedSet', sscanf(kl{i}, '%d,')', 'Cost', [-c(1); c(2)]); %#ok<AGROW>
end
Archive = keep_nd_struct(Archive, archiveSize);
end

function [Archive, evals, calls, elapsed] = run_discrete_nsga2(rp, ci, av, N, k, S_neg, out_deg, initSets, budget, archiveSize, mcSeeds, useAsync)
cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
avail = setdiff(1:N, S_neg, 'stable');
conn = avail(out_deg(avail) > 0);
if numel(conn) < k, conn = avail; end
evals = 0; calls = 0;
    function [info, isNew] = ev(seeds)
        calls = calls + 1;
        seeds = sort(unique(seeds(:)'));
        key = sprintf('%d,', seeds);
        if isKey(cache, key)
            info = cache(key); isNew = false; return;
        end
        evals = evals + 1; isNew = true;
        st = zeros(N, 1); st(seeds) = 1; st(S_neg) = -1;
        pos = cltm_mc_trace_mex(rp, ci, av, st, double(useAsync), mcSeeds);
        info = struct('SeedSet', seeds, 'Cost', [-mean(pos); sum(out_deg(seeds))]);
        cache(key) = info;
    end
t0 = tic;
popSize = size(initSets, 1);
pop = struct('SeedSet', {}, 'Cost', {});
for i = 1:popSize
    if evals >= budget, break; end
    pop(end+1) = ev(initSets(i, :)); %#ok<AGROW>
end
while evals < budget
    [ranks, crowd] = nd_sort_crowd([pop.Cost]);
    off = struct('SeedSet', {}, 'Cost', {});
    while numel(off) < popSize && evals < budget
        p1 = pop(tourn(ranks, crowd));
        p2 = pop(tourn(ranks, crowd));
        cand = [];
        for att = 1:10
            core = intersect(p1.SeedSet, p2.SeedSet);
            sym = setdiff(union(p1.SeedSet, p2.SeedSet), core);
            need = k - numel(core);
            if numel(sym) >= need
                child = [core, sym(randperm(numel(sym), need))];
            else
                child = [core, sym];
                ex = setdiff(conn, child);
                child = [child, ex(randperm(numel(ex), k - numel(child)))];
            end
            if rand() < 0.8
                pool = setdiff(conn, child);
                if isempty(pool) || rand() < 0.1, pool = setdiff(avail, child); end
                child(randi(k)) = pool(randi(numel(pool)));
            end
            child = sort(unique(child));
            if numel(child) == k && ~isKey(cache, sprintf('%d,', child))
                cand = child; break;
            end
            calls = calls + 1;
        end
        if isempty(cand)
            cand = sort(conn(randperm(numel(conn), k)));
        end
        [inf, isN] = ev(cand);
        if isN, off(end+1) = inf; end %#ok<AGROW>
    end
    if isempty(off), break; end
    comb = [pop, off];
    [rC, cC] = nd_sort_crowd([comb.Cost]);
    [~, ord] = sortrows([rC(:), -cC(:)], [1, 2]);
    pop = comb(ord(1:min(popSize, numel(comb))));
end
elapsed = toc(t0);
kl = keys(cache);
Archive = struct('SeedSet', {}, 'Cost', {});
for i = 1:numel(kl), Archive(end+1) = cache(kl{i}); end %#ok<AGROW>
Archive = keep_nd_struct(Archive, archiveSize);
end

function [Archive, evals, calls, elapsed] = run_random_swap(rp, ci, av, N, k, S_neg, out_deg, initSets, budget, archiveSize, mcSeeds, useAsync)
cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
avail = setdiff(1:N, S_neg, 'stable');
conn = avail(out_deg(avail) > 0);
if numel(conn) < k, conn = avail; end
evals = 0; calls = 0;
    function [info, isNew] = ev(seeds)
        calls = calls + 1;
        seeds = sort(unique(seeds(:)'));
        key = sprintf('%d,', seeds);
        if isKey(cache, key)
            info = cache(key); isNew = false; return;
        end
        evals = evals + 1; isNew = true;
        st = zeros(N, 1); st(seeds) = 1; st(S_neg) = -1;
        pos = cltm_mc_trace_mex(rp, ci, av, st, double(useAsync), mcSeeds);
        info = struct('SeedSet', seeds, 'Cost', [-mean(pos); sum(out_deg(seeds))]);
        cache(key) = info;
    end
t0 = tic;
Archive = struct('SeedSet', {}, 'Cost', {});
for i = 1:size(initSets, 1)
    if evals >= budget, break; end
    [inf, isN] = ev(initSets(i, :));
    if isN, Archive = keep_nd_struct([Archive, inf], archiveSize); end
end
while evals < budget && ~isempty(Archive)
    base = Archive(randi(numel(Archive))).SeedSet;
    pool = setdiff(conn, base, 'stable');
    if isempty(pool) || rand() < 0.1, pool = setdiff(avail, base, 'stable'); end
    trial = base;
    trial(randi(k)) = pool(randi(numel(pool)));
    [inf, isN] = ev(trial);
    if isN, Archive = keep_nd_struct([Archive, inf], archiveSize); end
end
elapsed = toc(t0);
end

% =========================================================================
% Centrality Singletons
% =========================================================================
function save_centrality_singletons(outFile, A_eff, rp, ci, av, N, k, S_neg, out_deg, mcSeeds)
availMask = true(1, N); availMask(S_neg) = false;
G = digraph(A_eff);
names = {'Degree','Closeness','Betweenness','PageRank','KShell'};
scores = cell(1, 5);
scores{1} = double(out_deg(:));
try, scores{2} = centrality(G, 'outcloseness'); catch, scores{2} = zeros(N, 1); end
try, scores{3} = centrality(G, 'betweenness');  catch, scores{3} = zeros(N, 1); end
try, scores{4} = centrality(G, 'pagerank');     catch, scores{4} = zeros(N, 1); end
try, scores{5} = double(fair_kshell(A_eff));    catch, scores{5} = double(out_deg(:)); end

rows = cell(5, 4);
for i = 1:5
    sc = scores{i}(:);
    sc(~availMask) = -inf;
    [~, ord] = sort(sc, 'descend');
    s = sort(ord(1:k)');
    st = zeros(N, 1); st(s) = 1; st(S_neg) = -1;
    pos = cltm_mc_trace_mex(rp, ci, av, st, 1.0, mcSeeds);
    rows(i, :) = {names{i}, mean(pos), sum(out_deg(s)), strjoin(string(s), ';')};
end
writetable(cell2table(rows, 'VariableNames', {'method','f1','f2','seeds'}), outFile);
end

% =========================================================================
% Shared Utilities
% =========================================================================
function [A_ml, w_l, S_neg, out_deg, N, k] = load_instance(baseDir, dsName, koRatio)
map = containers.Map( ...
    {'Dolphins','NetScience','WS200','ER200','BA200','CSAarhus','Oryctolagus','CElegans','Plasmodium'}, ...
    {fullfile('dataset','algperf','Dolphins','Dolphins_adj.mat'), ...
     fullfile('dataset','algperf','NetScience','NetScience_adj.mat'), ...
     fullfile('dataset','algperf','WS200','WS200_adj.mat'), ...
     fullfile('dataset','algperf','ER200','ER200_adj.mat'), ...
     fullfile('dataset','algperf','BA200','BA200_adj.mat'), ...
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
w_l = sqrt(edgeCounts) / sum(sqrt(edgeCounts));
k = max(1, round(0.05 * N));
kO = max(1, min(N - k, round(koRatio * k)));
[~, ord] = sort(out_deg, 'descend');
S_neg = ord(1:kO)';
end

function A_eff = build_eff(A_ml, w_l)
A_eff = w_l(1) * A_ml{1};
for l = 2:numel(A_ml), A_eff = A_eff + w_l(l) * A_ml{l}; end
end

function initSets = make_shared_init(A_eff, S_neg, out_deg, N, k, popSize)
g2_cost = double(out_deg(:)');
availMask = true(1, N); availMask(S_neg) = false;
avail = find(availMask);
conn = find(availMask & g2_cost > 0);
if numel(conn) < k, conn = avail; end
r0 = 1 + full(sum(A_eff(:, availMask), 2))'; r0(~availMask) = 0;
e0 = r0 ./ (g2_cost + 1.0); e0(~availMask) = 0;
dNorm = g2_cost / max(max(g2_cost(avail)), 1);
rNorm = r0 / max(max(r0(avail)), 1e-9);

initSets = zeros(popSize, k);
[~, o1] = sort(g2_cost(avail), 'ascend'); initSets(1, :) = sort(avail(o1(1:k)));
[~, o2] = sort(r0(conn), 'descend');      initSets(2, :) = sort(conn(o2(1:k)));
[~, o3] = sort(e0(conn), 'descend');      initSets(3, :) = sort(conn(o3(1:k)));
rem = popSize - 3; nEff = floor(rem / 3); nSweep = floor(rem / 3); nRand = rem - nEff - nSweep;
idx = 3;
for i = 1:nEff,   idx = idx + 1; initSets(idx, :) = sort(w_sample(avail, e0(avail) + 1e-6, k)); end
for i = 1:nSweep
    idx = idx + 1;
    lam = (i - 0.5) / max(1, nSweep);
    initSets(idx, :) = sort(w_sample(avail, lam * rNorm(avail) + (1 - lam) * (1 - dNorm(avail)) + 1e-3, k));
end
for i = 1:nRand,  idx = idx + 1; initSets(idx, :) = sort(conn(randperm(numel(conn), k))); end
end

function initSets = make_random_init(S_neg, out_deg, N, k, popSize)
avail = setdiff(1:N, S_neg, 'stable');
conn = avail(out_deg(avail) > 0);
if numel(conn) < k, conn = avail; end
initSets = zeros(popSize, k);
for i = 1:popSize
    initSets(i, :) = sort(conn(randperm(numel(conn), k)));
end
end

function [F, seedsOut] = reeval_front_cached(Archive, rp, ci, av, N, S_neg, out_deg, mcSeeds, useAsync, testCache)
if isempty(Archive), F = zeros(0, 2); seedsOut = {}; return; end
n = numel(Archive);
C = zeros(n, 2);
S = cell(n, 1);
for i = 1:n
    s = sort(unique(Archive(i).SeedSet(:)'));
    S{i} = s;
    key = sprintf('%d,', s);
    if isKey(testCache, key)
        C(i, :) = testCache(key);
    else
        st = zeros(N, 1); st(s) = 1; st(S_neg) = -1;
        pos = cltm_mc_trace_mex(rp, ci, av, st, double(useAsync), mcSeeds);
        val = [-mean(pos), sum(out_deg(s))];
        testCache(key) = val;
        C(i, :) = val;
    end
end
[~, ia] = unique(round(C, 9), 'rows', 'stable');
C = C(ia, :); S = S(ia);
[~, ord] = sortrows(C, [2, 1]);
C = C(ord, :); S = S(ord);
keep = false(size(C, 1), 1); best1 = inf;
for i = 1:size(C, 1)
    if C(i, 1) < best1 - 1e-12
        keep(i) = true; best1 = C(i, 1);
    end
end
F = C(keep, :);
seedsOut = S(keep);
end

function m = compute_metrics_against_v4(fronts, pooled)
nA = numel(fronts);
pMin = min(pooled, [], 1); pMax = max(pooled, [], 1);
span = max(pMax - pMin, 1e-6);
refFront = pareto_nd_2d((pooled - pMin) ./ span);
refPt = [1.05, 1.05];
m.hv = zeros(1, nA); m.igd = zeros(1, nA); m.igd_plus = zeros(1, nA); m.n_nd = zeros(1, nA);
m.cov_alg_v4 = zeros(1, nA); m.cov_v4_alg = zeros(1, nA);
fV4 = fronts{1};
for ai = 1:nA
    fn = pareto_nd_2d((fronts{ai} - pMin) ./ span);
    m.hv(ai) = calc_hv_2d(fn, refPt);
    m.igd(ai) = calc_igd_2d(fn, refFront);
    m.igd_plus(ai) = calc_igd_plus_2d(fn, refFront);
    m.n_nd(ai) = size(fronts{ai}, 1);
    m.cov_alg_v4(ai) = calc_set_cov(fronts{ai}, fV4);
    m.cov_v4_alg(ai) = calc_set_cov(fV4, fronts{ai});
end
end

function c = calc_set_cov(A, B)
if isempty(B), c = NaN; return; end
if isempty(A), c = 0; return; end
cnt = 0; tol = 1e-9;
for i = 1:size(B, 1)
    if any(A(:,1) <= B(i,1) + tol & A(:,2) <= B(i,2) + tol)
        cnt = cnt + 1;
    end
end
c = cnt / size(B, 1);
end

function hv = calc_hv_2d(F, ref)
if isempty(F), hv = 0; return; end
F = F(F(:,1) <= ref(1) & F(:,2) <= ref(2), :);
if isempty(F), hv = 0; return; end
F = sortrows(F, 2);
hv = 0; prevG2 = ref(2);
for i = size(F, 1):-1:1
    hv = hv + max(0, ref(1) - F(i, 1)) * max(0, prevG2 - F(i, 2));
    prevG2 = F(i, 2);
end
end

function igd = calc_igd_2d(F, refFront)
if isempty(F) || isempty(refFront), igd = inf; return; end
dSum = 0;
for i = 1:size(refFront, 1)
    dSum = dSum + min(sqrt(sum((F - refFront(i, :)).^2, 2)));
end
igd = dSum / size(refFront, 1);
end

function igdp = calc_igd_plus_2d(F, refFront)
if isempty(F) || isempty(refFront), igdp = inf; return; end
dSum = 0;
for i = 1:size(refFront, 1)
    diffPos = max(F - refFront(i, :), 0);
    dSum = dSum + min(sqrt(sum(diffPos.^2, 2)));
end
igdp = dSum / size(refFront, 1);
end

function F = pareto_nd_2d(C)
if isempty(C), F = zeros(0, 2); return; end
C = unique(round(C, 9), 'rows', 'stable');
C = sortrows(C, [2, 1]);
keep = false(size(C, 1), 1); best1 = inf;
for i = 1:size(C, 1)
    if C(i, 1) < best1 - 1e-12
        keep(i) = true; best1 = C(i, 1);
    end
end
F = C(keep, :);
end

function A = keep_nd_struct(A, maxSz)
if isempty(A), return; end
C = [A.Cost]';
[~, ia] = unique(round(C, 9), 'rows', 'stable');
A = A(ia); C = C(ia, :);
[~, ord] = sortrows(C, [2, 1]);
A = A(ord); C = C(ord, :);
keep = false(size(C, 1), 1); best1 = inf;
for i = 1:size(C, 1)
    if C(i, 1) < best1 - 1e-12
        keep(i) = true; best1 = C(i, 1);
    end
end
A = A(keep);
if nargin >= 2 && numel(A) > maxSz
    A = A(round(linspace(1, numel(A), maxSz)));
end
end

function idx = tourn(ranks, crowd)
n = numel(ranks); a = randi(n); b = randi(n);
if ranks(a) < ranks(b) || (ranks(a) == ranks(b) && crowd(a) >= crowd(b)), idx = a; else, idx = b; end
end

function [ranks, crowd] = nd_sort_crowd(C)
n = size(C, 2); ranks = zeros(1, n); rem = 1:n; r = 1;
while ~isempty(rem)
    sub = C(:, rem)'; [~, ord] = sortrows(sub, [2, 1]);
    best1 = inf; fl = [];
    for i = 1:numel(ord)
        if sub(ord(i), 1) < best1 - 1e-12, fl(end+1) = ord(i); best1 = sub(ord(i), 1); end %#ok<AGROW>
    end
    ranks(rem(fl)) = r; rem(fl) = []; r = r + 1;
end
crowd = zeros(1, n);
for rr = 1:(r - 1)
    fi = find(ranks == rr); m = numel(fi);
    if m <= 2, crowd(fi) = inf; continue; end
    fc = C(:, fi)'; [~, ord] = sort(fc(:, 2)); fi = fi(ord); fc = fc(ord, :);
    crowd(fi(1)) = inf; crowd(fi(end)) = inf;
    s1 = max(fc(1,1) - fc(end,1), 1e-9); s2 = max(fc(end,2) - fc(1,2), 1e-9);
    for j = 2:(m - 1)
        crowd(fi(j)) = (fc(j-1,1) - fc(j+1,1))/s1 + (fc(j+1,2) - fc(j-1,2))/s2;
    end
end
end

function chosen = w_sample(pool, weights, m)
pool = pool(:)'; weights = max(double(weights(:)'), 0);
if sum(weights) <= 0, chosen = pool(randperm(numel(pool), m)); return; end
u = max(rand(1, numel(pool)), realmin);
[~, ord] = sort(u .^ (1 ./ weights), 'descend');
chosen = pool(ord(1:m));
end

function [rp, ci, av] = local_sparse_to_csr(A)
n = size(A, 1); [r, c, v] = find(A);
[r, ord] = sort(r); c = c(ord); v = v(ord);
rp = zeros(n + 1, 1, 'int32');
rp(2:end) = int32(accumarray(r, 1, [n, 1]));
rp = int32(cumsum(double(rp)));
ci = int32(c - 1); av = double(v);
end

function save_front_csv(path, F, seedsCell)
n = size(F, 1);
rows = cell(n, 3);
for i = 1:n
    rows(i, :) = {-F(i, 1), F(i, 2), strjoin(string(seedsCell{i}), ';')};
end
writetable(cell2table(rows, 'VariableNames', {'f1','f2','seeds'}), path);
end

function merge_run_csvs(runsDir, outFile)
files = dir(fullfile(runsDir, '*.csv'));
if isempty(files), return; end
[~, ord] = sort({files.name}); files = files(ord);
T = table();
for i = 1:numel(files)
    Ti = readtable(fullfile(runsDir, files(i).name));
    T = [T; Ti]; %#ok<AGROW>
end
writetable(T, outFile);
end

function merge_dataset_csvs(sDir, ~, outFile)
dirs = dir(sDir);
T = table();
for i = 1:numel(dirs)
    if ~dirs(i).isdir || startsWith(dirs(i).name, '.'), continue; end
    f = fullfile(sDir, dirs(i).name, 'all_runs.csv');
    if isfile(f)
        T = [T; readtable(f)]; %#ok<AGROW>
    end
end
if ~isempty(T), writetable(T, outFile); end
end

function ensure_dir(d)
if ~isfolder(d), mkdir(d); end
end

function save_meta(path, cfg)
fid = fopen(path, 'w');
if fid > 0
    fprintf(fid, '%s\n', jsonencode(cfg, 'PrettyPrint', true));
    fclose(fid);
end
end
