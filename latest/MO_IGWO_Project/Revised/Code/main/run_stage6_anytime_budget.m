function run_stage6_anytime_budget(datasets, budgets, nRuns)
%RUN_STAGE6_ANYTIME_BUDGET  Stage 6: HV anytime curves and budget sensitivity.
%   Four strictly loop-free directed empirical multiplexes, MO_IGWO_v4,
%   30 paired CRN runs.
%   Budgets B in {500, 1000, 2000, 4000}. Anytime HV is logged every 50
%   unique evaluations from the search-time archive (R_train=200). Final
%   archives are re-evaluated on an independent R_test=1000 stream.
%
%   Independent budgets are required because the MO-IGWO crossover probability depends on evals/B.
%
%   Single-process, resumable, zero parpool.
if nargin < 1 || isempty(datasets)
    datasets = {'CKM_Peoria','Oryctolagus','CElegans','Plasmodium'};
end
if nargin < 2 || isempty(budgets)
    budgets = [500, 1000, 2000, 4000];
end
if nargin < 3 || isempty(nRuns)
    nRuns = 30;
end
if ischar(datasets) || isstring(datasets)
    datasets = cellstr(datasets);
end

addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'utilities'));
setup_revised_paths();

revDir = fullfile(fileparts(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))))), 'MO_IGWO_Project', 'Revised');
resRoot = fullfile(revDir, 'Results', 'anytime_budget');
refRoot = fullfile(revDir, 'Results', 'reference_fronts');
logDir = fullfile(revDir, 'Logs');
if ~isfolder(resRoot), mkdir(resRoot); end
if ~isfolder(logDir), mkdir(logDir); end
diary(fullfile(logDir, 'stage6_anytime_budget.log'));

fprintf('=== STAGE 6: ANYTIME + BUDGET SENSITIVITY START: %s ===\n', char(datetime('now')));
fprintf('datasets=%s | budgets=%s | nRuns=%d\n', strjoin(datasets, ','), mat2str(budgets), nRuns);
tAll = tic;

algs = {'MO_IGWO_v4'};
popSize = 40; archiveSize = 100; R_train = 200; R_test = 1000;
all9 = {'Dolphins','NetScience','WS200','ER200','BA200','CSAarhus','Oryctolagus','CElegans','Plasmodium'};

for di = 1:numel(datasets)
    ds = datasets{di};
    net = load_network_revised(ds);
    rf = load(fullfile(refRoot, sprintf('%s_ref.mat', ds)), 'refData');
    refN = rf.refData.F_norm;
    if strcmp(ds, 'CKM_Peoria')
        dsSeedBase = 20261218 + 70000;
    else
        origIdx = find(strcmp(all9, ds), 1);
        if isempty(origIdx), error('Unknown dataset: %s', ds); end
        dsSeedBase = 20261217 + 10000 * origIdx;
    end

    for bi = 1:numel(budgets)
        B = budgets(bi);
        logSteps = 50:50:B;
        outDir = fullfile(resRoot, ds, sprintf('B%04d', B));
        if ~isfolder(outDir), mkdir(outDir); end
        fprintf('\n[S6] %s | B=%d (N=%d, k=%d, seedBase=%d)\n', ds, B, net.N, net.kP, dsSeedBase);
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
                            'useAsync', 1, 'initSets', initSets, 'logSteps', logSteps, ...
                            'useCredit', true, 'useFrontier', true);
                        [A, st] = MO_IGWO_v4_rev(net.A_ml, net.w_l, net.S_neg, net.out_deg, ...
                            net.kP, B, archiveSize, o);
                        [anyEvals, anyHV] = anytime_from_moigwo(st, logSteps, net);
                    otherwise
                        error('Unknown algorithm: %s', algName);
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
                    [p, n] = cltm_mc_trace_mex(net.rp, net.ci, net.av, z, 1.0, mcT);
                    sigP(j) = mean(p); sigN(j) = mean(n); g2(j) = sum(net.out_deg(sj));
                end
                [F_nd, keepIdx] = pareto_nd_2d([-sigP, g2]);
                sigP_nd = -F_nd(:, 1); sigN_nd = sigN(keepIdx); g2_nd = F_nd(:, 2);
                Fn = normalize_objectives(F_nd, net.N, net.C_min, net.C_max);
                hv = calculate_HV(Fn, [1.05, 1.05]);
                igd = calculate_IGD(Fn, refN);
                igdp = calculate_IGDplus(Fn, refN);
                spacing = calculate_spacing(Fn);
                [maxSp, imax] = max(sigP_nd);
                minCost = min(g2_nd);
                costAtMaxSp = g2_nd(imax);

                experiment = struct( ...
                    'dataset', ds, 'algorithm', algName, 'run_id', r, ...
                    'budget', B, 'seed', seed, 'alg_seed', seed + algHash, ...
                    'unique_evals', st.evals, 'cacheHits', st.cacheHits, ...
                    'runtime_s', st.runtime_s, 'n_nd', size(F_nd, 1), ...
                    'HV_fixed', hv, 'IGD', igd, 'IGDplus', igdp, 'Spacing', spacing, ...
                    'max_sigma_P', maxSp, 'min_g2', minCost, 'g2_at_max_sigma_P', costAtMaxSp, ...
                    'mean_g2', mean(g2_nd), 'sigma_P', sigP_nd, 'sigma_N', sigN_nd, ...
                    'g2', g2_nd, 'seeds', seedsMat(keepIdx, :), ...
                    'anyEvals', anyEvals, 'anyHV_train', anyHV, ...
                    'R_train', R_train, 'R_test', R_test, 'C_min', net.C_min, 'C_max', net.C_max);
                save(matFile, 'experiment');
                doneCnt = doneCnt + 1;
            end
            if mod(r, 5) == 0 || r == nRuns
                fprintf('  %s B=%d progress: run %d/%d (%d/%d files), elapsed %.1f s\n', ...
                    ds, B, r, nRuns, doneCnt, totCnt, toc(tSub));
            end
        end
        fprintf('  done %d/%d in %.1f s\n', doneCnt, totCnt, toc(tSub));
    end
end

fprintf('\n=== STAGE 6 COMPLETE in %.1f s (%.1f min) ===\n', toc(tAll), toc(tAll)/60);
diary off;
end

function [anyEvals, anyHV] = anytime_from_moigwo(st, logSteps, net)
nS = numel(logSteps);
anyEvals = logSteps(:);
anyHV = nan(nS, 1);
nH = numel(st.logHistory);
for hi = 1:min(nH, nS)
    anyEvals(hi) = st.logHistory(hi).evals;
    cc = st.logHistory(hi).Costs;
    if ~isempty(cc)
        anyHV(hi) = calculate_HV(normalize_objectives(cc, net.N, net.C_min, net.C_max), [1.05, 1.05]);
    end
end
% Carry last observed HV forward if a trailing checkpoint was not logged.
last = 0;
for i = 1:nS
    if isfinite(anyHV(i))
        last = anyHV(i);
    elseif last > 0
        anyHV(i) = last;
        anyEvals(i) = logSteps(i);
    end
end
end

function [anyEvals, anyHV] = anytime_from_hist(st, logSteps, net)
nS = numel(logSteps);
anyEvals = logSteps(:);
anyHV = nan(nS, 1);
if ~isfield(st, 'histArch') || isempty(st.histArch)
    return;
end
for hi = 1:min(nS, numel(st.histArch))
    A = st.histArch{hi};
    if isempty(A), continue; end
    C = archive_costs_nx2(A);
    anyHV(hi) = calculate_HV(normalize_objectives(C, net.N, net.C_min, net.C_max), [1.05, 1.05]);
end
last = 0;
for i = 1:nS
    if isfinite(anyHV(i))
        last = anyHV(i);
    elseif last > 0
        anyHV(i) = last;
    end
end
end

function C = archive_costs_nx2(A)
%ARCHIVE_COSTS_NX2  Stack 2x1 Cost fields into an n-by-2 matrix.
if isempty(A)
    C = zeros(0, 2);
    return;
end
C = horzcat(A.Cost)';
if size(C, 2) ~= 2
    error('archive_costs_nx2:BadShape', 'Expected n-by-2 costs, got %s', mat2str(size(C)));
end
end
