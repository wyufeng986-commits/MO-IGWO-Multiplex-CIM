function run_stage9_threshold_sensitivity(datasets, modes, nRuns, budget)
%RUN_STAGE9_THRESHOLD_SENSITIVITY  Stage 9 threshold-distribution robustness.
%   Four loop-free directed empirical multiplexes, four discrete algorithms,
%   B=2000, 30 paired CRN runs. Search and final R_test=1000 re-evaluation
%   use the same threshold distribution. Uniform is the Stage 6 B=2000
%   baseline and is rerun here only when explicitly requested.
if nargin < 1 || isempty(datasets)
    datasets = {'CKM_Peoria','Oryctolagus','CElegans','Plasmodium'};
end
if nargin < 2 || isempty(modes)
    modes = {'Beta05','Beta22','Beta25','Beta52','Deg04','Deg08'};
end
if nargin < 3 || isempty(nRuns), nRuns = 30; end
if nargin < 4 || isempty(budget), budget = 2000; end
if ischar(datasets) || isstring(datasets), datasets = cellstr(datasets); end
if ischar(modes) || isstring(modes), modes = cellstr(modes); end

addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'utilities'));
setup_revised_paths();
if exist('cltm_mc_trace_thr_mex', 'file') ~= 3
    compile_cltm_trace_thr_mex();
end

revDir = fullfile(fileparts(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))))), 'MO_IGWO_Project', 'Revised');
resRoot = fullfile(revDir, 'Results', 'threshold_sensitivity');
logDir = fullfile(revDir, 'Logs');
if ~isfolder(resRoot), mkdir(resRoot); end
if ~isfolder(logDir), mkdir(logDir); end
diary(fullfile(logDir, 'stage9_threshold_sensitivity.log'));

fprintf('=== STAGE 9: THRESHOLD SENSITIVITY START: %s ===\n', char(datetime('now')));
fprintf('datasets=%s | modes=%s | nRuns=%d | B=%d\n', ...
    strjoin(datasets, ','), strjoin(modes, ','), nRuns, budget);
tAll = tic;

algs = {'MO_IGWO_v4'};
popSize = 40; archiveSize = 100; R_train = 200; R_test = 1000;
all9 = {'Dolphins','NetScience','WS200','ER200','BA200','CSAarhus','Oryctolagus','CElegans','Plasmodium'};

for mi = 1:numel(modes)
    modeName = modes{mi};
    for di = 1:numel(datasets)
        ds = datasets{di};
        net = load_network_revised(ds);
        spec = set_cltm_threshold_spec(modeName, net);
        if strcmp(ds, 'CKM_Peoria')
            dsSeedBase = 20261218 + 70000;
        else
            origIdx = find(strcmp(all9, ds), 1);
            if isempty(origIdx), error('Unknown dataset: %s', ds); end
            dsSeedBase = 20261217 + 10000 * origIdx;
        end

        outDir = fullfile(resRoot, modeName, ds);
        if ~isfolder(outDir), mkdir(outDir); end
        fprintf('\n[S9] %s | %s | B=%d (N=%d, k=%d, seedBase=%d, mean=%.4f, var=%.4f)\n', ...
            modeName, ds, budget, net.N, net.kP, dsSeedBase, spec.mean, spec.variance);
        tSub = tic;
        doneCnt = 0; totCnt = nRuns * numel(algs);

        for r = 1:nRuns
            seed = dsSeedBase + 97 * r;
            rng(seed, 'twister');
            mcS = uint32(randi([1, intmax('int32')-1], R_train, 1));
            mcT = uint32(randi([1, intmax('int32')-1], R_test, 1));
            initSets = make_shared_init_revised(net, popSize);

            for ai = 1:numel(algs)
                algName = algs{ai};
                matFile = fullfile(outDir, sprintf('r%02d_%s.mat', r, algName));
                if isfile(matFile)
                    doneCnt = doneCnt + 1;
                    continue;
                end

                algHash = sum(double(algName)) * 7;
                rng(seed + algHash, 'twister');
                switch algName
                    case 'MO_IGWO_v4'
                        o = struct('popSize', popSize, 'MC', R_train, 'mcSeeds', mcS, ...
                            'useAsync', 1, 'initSets', initSets, ...
                            'useCredit', true, 'useFrontier', true);
                        [A, st] = MO_IGWO_v4_rev(net.A_ml, net.w_l, net.S_neg, net.out_deg, ...
                            net.kP, budget, archiveSize, o);
                end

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
                    [p, n] = cltm_mc_eval(net.rp, net.ci, net.av, z, 1.0, mcT);
                    sigP(j) = mean(p); sigN(j) = mean(n); g2(j) = sum(net.out_deg(sj));
                end
                [F_nd, keepIdx] = pareto_nd_2d([-sigP, g2]);
                sigP_nd = -F_nd(:, 1); sigN_nd = sigN(keepIdx); g2_nd = F_nd(:, 2);
                Fn = normalize_objectives(F_nd, net.N, net.C_min, net.C_max);
                hv = calculate_HV(Fn, [1.05, 1.05]);
                spacing = calculate_spacing(Fn);
                [maxSp, imax] = max(sigP_nd);
                minCost = min(g2_nd);
                costAtMaxSp = g2_nd(imax);

                experiment = struct( ...
                    'dataset', ds, 'algorithm', algName, 'run_id', r, ...
                    'budget', budget, 'threshold_mode', modeName, ...
                    'threshold_mean', spec.mean, 'threshold_variance', spec.variance, ...
                    'seed', seed, 'alg_seed', seed + algHash, ...
                    'unique_evals', st.evals, 'cacheHits', st.cacheHits, ...
                    'runtime_s', st.runtime_s, 'n_nd', size(F_nd, 1), ...
                    'HV_fixed', hv, 'Spacing', spacing, ...
                    'max_sigma_P', maxSp, 'min_g2', minCost, 'g2_at_max_sigma_P', costAtMaxSp, ...
                    'mean_g2', mean(g2_nd), 'mean_sigma_P', mean(sigP_nd), ...
                    'sigma_P', sigP_nd, 'sigma_N', sigN_nd, ...
                    'g2', g2_nd, 'seeds', seedsMat(keepIdx, :), ...
                    'R_train', R_train, 'R_test', R_test, 'C_min', net.C_min, 'C_max', net.C_max);
                save(matFile, 'experiment');
                doneCnt = doneCnt + 1;
            end
            if mod(r, 5) == 0 || r == nRuns
                fprintf('  %s %s progress: run %d/%d (%d/%d files), elapsed %.1f s\n', ...
                    modeName, ds, r, nRuns, doneCnt, totCnt, toc(tSub));
            end
        end
        fprintf('  done %d/%d in %.1f s\n', doneCnt, totCnt, toc(tSub));
    end
end

set_cltm_threshold_spec('Uniform');
fprintf('\n=== STAGE 9 COMPLETE in %.1f s (%.1f min) ===\n', toc(tAll), toc(tAll)/60);
diary off;
end
