function run_stage5_trace_validation()
%RUN_STAGE5_TRACE_VALIDATION  Stage 5: Cascade-trace mechanism validation on
%   4 strictly loop-free directed empirical multiplexes:
%   CKM_Peoria, Oryctolagus, CElegans, Plasmodium.
%
%   Part A : Root-seed attribution c_S(v) vs exact paired CRN marginal gain
%            Delta(v|S) = sigma_P(S) - sigma_P(S\{v}), R=500.
%            Outputs Revised/Tables/Attribution_Marginal_Correlation.csv.
%   Part C1: Cascade-frontier exposure f_S(u) vs paired addition gain
%            Delta_add(u|S) = sigma_P(S U {u}) - sigma_P(S), R=500.
%            Outputs Revised/Tables/Frontier_Exposure_Analysis.csv.
%   Part B+C2: 2x2 trace-module ablation (Full, VarA_noCredit, VarB_noFrontier,
%            VarC_noTrace) x 30 paired CRN runs x 4 networks = 480 tasks,
%            with swap acceptance rate, mean added frontier exposure, and
%            anytime logHistory (B=2000, R_train=200, R_test=1000).
%
%   Strictly single-process, zero parpool, 100% resumable.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'utilities'));
setup_revised_paths();

revDir = fullfile(fileparts(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))))), 'MO_IGWO_Project', 'Revised');
tabDir = fullfile(revDir, 'Tables');
resRoot = fullfile(revDir, 'Results', 'trace_ablation');
refRoot = fullfile(revDir, 'Results', 'reference_fronts');
if ~isfolder(resRoot), mkdir(resRoot); end
if ~isfolder(tabDir), mkdir(tabDir); end
diary(fullfile(revDir, 'Logs', 'stage5_trace_validation.log'));

fprintf('=== STAGE 5: TRACE MECHANISM VALIDATION START: %s ===\n', char(datetime('now')));
tAll = tic;

datasets = {'CKM_Peoria','Oryctolagus','CElegans','Plasmodium'};
nSetsA   = [40, 35, 20, 10]; % total pairs: 240, 245, 280, 600 (all >= 200)
R_corr   = 500;

% =========================================================================
% PART A & C1: Attribution vs Marginal Gain & Frontier Exposure
% =========================================================================
csvA = fullfile(tabDir, 'Attribution_Marginal_Correlation.csv');
csvC = fullfile(tabDir, 'Frontier_Exposure_Analysis.csv');
if ~isfile(csvA) || ~isfile(csvC)
    fprintf('\n--- PART A & C1: Attribution & Frontier Correlation (R=%d) ---\n', R_corr);
    fidA = fopen(csvA, 'w');
    fprintf(fidA, 'Network,SeedSet_ID,Source,Node_ID,Node_Cost,Attribution,Marginal_Gain,Sigma_S,Conserv_Err\n');
    fidC = fopen(csvC, 'w');
    fprintf(fidC, 'Network,SeedSet_ID,Source,Node_ID,Node_Cost,Frontier_Exp,Group,Add_Gain,Sigma_S\n');

    for di = 1:numel(datasets)
        ds = datasets{di};
        net = load_network_revised(ds);
        nS = nSetsA(di);
        rng(20265500 + 100*di, 'twister');
        mcC = uint32(randi([1, intmax('int32')-1], R_corr, 1));

        % Half stratified/prior-based sets, half uniformly random feasible sets
        nPrior = floor(nS / 2);
        priorSets = make_shared_init_revised(net, nPrior);
        seedSets = zeros(nS, net.kP);
        sources = cell(nS, 1);
        for si = 1:nPrior
            seedSets(si, :) = sort(priorSets(si, :));
            sources{si} = 'stratified';
        end
        for si = (nPrior+1):nS
            seedSets(si, :) = sort(net.U(randperm(numel(net.U), net.kP)));
            sources{si} = 'random';
        end

        tDs = tic;
        for si = 1:nS
            S = seedSets(si, :);
            z = zeros(net.N, 1); z(net.S_neg) = -1; z(S) = 1;
            [posS, ~, credS, fronS] = cltm_mc_trace_mex(net.rp, net.ci, net.av, z, 1.0, mcC);
            sigS = mean(posS);
            cerr = abs(sum(credS(S)) - sigS);

            % Exact paired leave-one-out marginal gain
            for vi = 1:numel(S)
                v = S(vi);
                z_minus = z; z_minus(v) = 0;
                posM = cltm_mc_trace_mex(net.rp, net.ci, net.av, z_minus, 1.0, mcC);
                dg = sigS - mean(posM);
                fprintf(fidA, '%s,%d,%s,%d,%.6g,%.8f,%.8f,%.8f,%.3e\n', ...
                    ds, si, sources{si}, v, net.out_deg(v), credS(v), dg, sigS, cerr);
            end

            % Part C1: Frontier exposure vs single-node addition gain
            % Sample up to 10 top-frontier (>0) + up to 10 zero/low-frontier inactive nodes
            pool = setdiff(net.U, S, 'stable');
            fpool = fronS(pool);
            posIdx = find(fpool > 0);
            zeroIdx = find(fpool <= 0);
            [~, ordP] = sort(fpool(posIdx), 'descend');
            pickHi = pool(posIdx(ordP(1:min(10, numel(ordP)))));
            if numel(zeroIdx) >= 10
                pickLo = pool(zeroIdx(randperm(numel(zeroIdx), 10)));
            else
                pickLo = pool(zeroIdx);
            end
            for ui = 1:numel(pickHi)
                u = pickHi(ui);
                z_plus = z; z_plus(u) = 1;
                posP = cltm_mc_trace_mex(net.rp, net.ci, net.av, z_plus, 1.0, mcC);
                fprintf(fidC, '%s,%d,%s,%d,%.6g,%.8f,high_frontier,%.8f,%.8f\n', ...
                    ds, si, sources{si}, u, net.out_deg(u), fronS(u), mean(posP)-sigS, sigS);
            end
            for ui = 1:numel(pickLo)
                u = pickLo(ui);
                z_plus = z; z_plus(u) = 1;
                posP = cltm_mc_trace_mex(net.rp, net.ci, net.av, z_plus, 1.0, mcC);
                fprintf(fidC, '%s,%d,%s,%d,%.6g,%.8f,zero_frontier,%.8f,%.8f\n', ...
                    ds, si, sources{si}, u, net.out_deg(u), fronS(u), mean(posP)-sigS, sigS);
            end
        end
        fprintf('  [A+C1] %s: %d sets (%d pairs) done in %.1f s\n', ds, nS, nS*net.kP, toc(tDs));
    end
    fclose(fidA);
    fclose(fidC);
    fprintf('  Saved %s and %s\n', csvA, csvC);
else
    fprintf('\n--- PART A & C1 already exist, skipping ---\n');
end

% =========================================================================
% PART B + C2: 2x2 Trace Ablation (30 paired CRN runs x 4 variants x 4 nets)
% =========================================================================
fprintf('\n--- PART B + C2: 2x2 Trace Ablation (30 runs x 4 variants x 4 nets = 480 tasks) ---\n');
variants = { ...
    'Full',            true,  true;  ...
    'VarA_noCredit',   false, true;  ...
    'VarB_noFrontier', true,  false; ...
    'VarC_noTrace',    false, false};
nRuns = 30; B = 2000; popSize = 40; archiveSize = 100;
R_train = 200; R_test = 1000;
logSteps = [40, 100, 200, 400, 600, 800, 1000, 1200, 1500, 1750, 2000];
all9 = {'Dolphins','NetScience','WS200','ER200','BA200','CSAarhus','Oryctolagus','CElegans','Plasmodium'};

for di = 1:numel(datasets)
    ds = datasets{di};
    net = load_network_revised(ds);
    rf = load(fullfile(refRoot, sprintf('%s_ref.mat', ds)), 'refData');
    refN = rf.refData.F_norm;
    outDir = fullfile(resRoot, ds);
    if ~isfolder(outDir), mkdir(outDir); end

    if strcmp(ds, 'CKM_Peoria')
        dsSeedBase = 20261218 + 70000;
    else
        origIdx = find(strcmp(all9, ds), 1);
        dsSeedBase = 20261217 + 10000 * origIdx;
    end

    fprintf('\n[ABL] %s (N=%d, k=%d, seedBase=%d)\n', ds, net.N, net.kP, dsSeedBase);
    tDs = tic;
    doneCnt = 0; totCnt = nRuns * size(variants, 1);
    for r = 1:nRuns
        seed = dsSeedBase + 97 * r;
        rng(seed, 'twister');
        mcS = uint32(randi([1, intmax('int32')-1], R_train, 1));
        mcT = uint32(randi([1, intmax('int32')-1], R_test, 1));
        initSets = make_shared_init_revised(net, popSize);

        for vi = 1:size(variants, 1)
            vName = variants{vi, 1};
            uCred = variants{vi, 2};
            uFron = variants{vi, 3};
            matFile = fullfile(outDir, sprintf('r%02d_%s.mat', r, vName));
            if isfile(matFile), doneCnt = doneCnt + 1; continue; end

            % Exact same per-run RNG stream across all 4 variants for strict pairing
            rng(seed + 555, 'twister');
            o = struct('popSize', popSize, 'MC', R_train, 'mcSeeds', mcS, ...
                'useAsync', 1, 'initSets', initSets, ...
                'useCredit', uCred, 'useFrontier', uFron, 'logSteps', logSteps);
            [A, st] = MO_IGWO_v4_rev(net.A_ml, net.w_l, net.S_neg, net.out_deg, net.kP, B, archiveSize, o);

            nA = numel(A);
            sigP = zeros(nA, 1); sigN = zeros(nA, 1); g2 = zeros(nA, 1);
            for j = 1:nA
                sj = sort(unique(A(j).SeedSet(:)'));
                z = zeros(net.N, 1); z(net.S_neg) = -1; z(sj) = 1;
                [p, n] = cltm_mc_trace_mex(net.rp, net.ci, net.av, z, 1.0, mcT);
                sigP(j) = mean(p); sigN(j) = mean(n); g2(j) = sum(net.out_deg(sj));
            end
            [F_nd, keepIdx] = pareto_nd_2d([-sigP, g2]);
            Fn = normalize_objectives(F_nd, net.N, net.C_min, net.C_max);
            hv = calculate_HV(Fn, [1.05, 1.05]);
            igd = calculate_IGD(Fn, refN);
            igdp = calculate_IGDplus(Fn, refN);

            % Fast train-HV anytime curve from logHistory
            nH = numel(st.logHistory);
            anyEvals = zeros(nH, 1); anyHV = zeros(nH, 1);
            for hi = 1:nH
                anyEvals(hi) = st.logHistory(hi).evals;
                cc = st.logHistory(hi).Costs;
                if ~isempty(cc)
                    anyHV(hi) = calculate_HV(normalize_objectives(cc, net.N, net.C_min, net.C_max), [1.05, 1.05]);
                end
            end

            experiment = struct('dataset', ds, 'variant', vName, ...
                'useCredit', uCred, 'useFrontier', uFron, 'run_id', r, 'seed', seed, ...
                'unique_evals', st.evals, 'cacheHits', st.cacheHits, 'runtime_s', st.runtime_s, ...
                'n_nd', size(F_nd,1), 'HV_fixed', hv, 'IGD', igd, 'IGDplus', igdp, ...
                'sigma_P', -F_nd(:,1), 'sigma_N', sigN(keepIdx), 'g2', F_nd(:,2), ...
                'swapAttempts', st.swapAttempts, 'swapAccepted', st.swapAccepted, ...
                'swapAcceptRate', st.swapAcceptRate, 'swapFrontierMean', st.swapFrontierMean, ...
                'anyEvals', anyEvals, 'anyHV_train', anyHV);
            save(matFile, 'experiment');
            doneCnt = doneCnt + 1;
        end
        if mod(r, 10) == 0 || r == nRuns
            fprintf('  %s progress: run %d/%d (%d/%d files), elapsed %.1f s\n', ...
                ds, r, nRuns, doneCnt, totCnt, toc(tDs));
        end
    end
end

fprintf('\n=== STAGE 5 COMPLETE in %.1f s (%.1f min) ===\n', toc(tAll), toc(tAll)/60);
diary off;
end
