function run_stage7_aggregation_check()
%RUN_STAGE7_AGGREGATION_CHECK  Stage 7: multilayer vs effective-matrix CLTM
%   cascade equivalence on all 10 revised benchmarks.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'utilities'));
setup_revised_paths();

revDir = fullfile(fileparts(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))))), 'MO_IGWO_Project', 'Revised');
tabDir = fullfile(revDir, 'Tables');
logDir = fullfile(revDir, 'Logs');
if ~isfolder(tabDir), mkdir(tabDir); end
diary(fullfile(logDir, 'stage7_aggregation_check.log'));
fprintf('=== STAGE 7: LAYER AGGREGATION EQUIVALENCE START: %s ===\n', char(datetime('now')));
tAll = tic;

datasets = {'Dolphins','NetScience','WS200','ER200','BA200','CSAarhus', ...
            'CKM_Peoria','Oryctolagus','CElegans','Plasmodium'};
csvPath = fullfile(tabDir, 'Layer_Aggregation_Equivalence_Test.csv');
fid = fopen(csvPath, 'w');
fprintf(fid, ['Network,N,L,SeedSet_ID,Source,Trial,Async,NodeMismatch,', ...
    'SigmaP_Multilayer,SigmaP_Effective,SigmaN_Multilayer,SigmaN_Effective,', ...
    'MaxInfluenceAbsErr,StateMatch\n']);

nFail = 0;
nRows = 0;
maxStateMis = 0;
maxInf = 0;
maxSpreadMis = 0;

for di = 1:numel(datasets)
    ds = datasets{di};
    net = load_network_revised(ds);
    if net.N >= 1000
        nSets = 12; nTrial = 8;
    elseif net.N >= 250
        nSets = 16; nTrial = 12;
    else
        nSets = 20; nTrial = 16;
    end
    rng(20267700 + 17*di, 'twister');
    nPrior = floor(nSets/2);
    prior = make_shared_init_revised(net, max(nPrior, 3));
    tDs = tic;
    dsFail = 0;
    dsMaxInf = 0;
    for si = 1:nSets
        if si <= nPrior
            S = sort(prior(si, :));
            src = 'stratified';
        else
            S = sort(net.U(randperm(numel(net.U), net.kP)));
            src = 'random';
        end
        for t = 1:nTrial
            useAsync = true;
            th = rand(net.N, 1);
            rngSeed = 20267700 + 1000*di + 50*si + t;
            out = cltm_cascade_paired(net, S, th, useAsync, rngSeed);
            match = out.n_mismatch == 0 && ...
                out.sigma_P_ml == out.sigma_P_eff && ...
                out.sigma_N_ml == out.sigma_N_eff && ...
                out.max_inf_err <= 1e-12;
            if ~match
                nFail = nFail + 1;
                dsFail = dsFail + 1;
            end
            nRows = nRows + 1;
            maxStateMis = max(maxStateMis, out.n_mismatch);
            maxInf = max(maxInf, out.max_inf_err);
            dsMaxInf = max(dsMaxInf, out.max_inf_err);
            maxSpreadMis = max(maxSpreadMis, abs(out.sigma_P_ml - out.sigma_P_eff) + abs(out.sigma_N_ml - out.sigma_N_eff));
            fprintf(fid, '%s,%d,%d,%d,%s,%d,%d,%d,%.0f,%.0f,%.0f,%.0f,%.3e,%d\n', ...
                ds, net.N, net.L, si, src, t, useAsync, out.n_mismatch, ...
                out.sigma_P_ml, out.sigma_P_eff, out.sigma_N_ml, out.sigma_N_eff, ...
                out.max_inf_err, match);
        end
    end
    fprintf('  %s: sets=%d trials=%d fail=%d maxInfErr=%.3e time=%.1fs\n', ...
        ds, nSets, nTrial, dsFail, dsMaxInf, toc(tDs));
end
fclose(fid);

% Sync-mode spot check on the four directed empirical multiplexes
fid2 = fopen(fullfile(tabDir, 'stage7_sync_spotcheck.csv'), 'w');
fprintf(fid2, 'Network,SeedSet_ID,Trial,NodeMismatch,MaxInfluenceAbsErr,StateMatch\n');
syncFail = 0;
for ds = {'CKM_Peoria','Oryctolagus','CElegans','Plasmodium'}
    net = load_network_revised(ds{1});
    rng(20268800 + net.N, 'twister');
    for si = 1:6
        S = sort(net.U(randperm(numel(net.U), net.kP)));
        for t = 1:4
            th = rand(net.N, 1);
            out = cltm_cascade_paired(net, S, th, false, 20268800 + 20*si + t);
            match = out.n_mismatch == 0 && out.max_inf_err <= 1e-12;
            if ~match, syncFail = syncFail + 1; end
            fprintf(fid2, '%s,%d,%d,%d,%.3e,%d\n', ds{1}, si, t, out.n_mismatch, out.max_inf_err, match);
        end
    end
end
fclose(fid2);

% Cost uses uncollapsed layers: compare summed layer out-degree vs effective support
fid3 = fopen(fullfile(tabDir, 'stage7_cost_vs_aggregate.csv'), 'w');
fprintf(fid3, 'Network,N,L,CostEqualsLayerArcSum,CostEqualsEffectiveSupportDegree,MaxAbsDiffCostVsEffSupport,MeanLayerOutDeg,MeanEffSupportDeg\n');
for di = 1:numel(datasets)
    net = load_network_revised(datasets{di});
    layerCost = zeros(net.N, 1);
    for l = 1:net.L
        layerCost = layerCost + full(sum(spones(net.A_ml{l}), 2));
    end
    effDeg = full(sum(spones(net.A_eff), 2));
    sameCost = max(abs(layerCost - net.out_deg)) == 0;
    sameEff = max(abs(layerCost - effDeg)) == 0;
    fprintf(fid3, '%s,%d,%d,%d,%d,%.0f,%.4f,%.4f\n', datasets{di}, net.N, net.L, ...
        sameCost, sameEff, max(abs(layerCost - effDeg)), mean(layerCost), mean(effDeg));
end
fclose(fid3);

fprintf('\nRows=%d async_fail=%d sync_fail=%d max_state_mismatch=%d max_spread_mismatch=%d max_inf_err=%.3e\n', ...
    nRows, nFail, syncFail, maxStateMis, maxSpreadMis, maxInf);
fprintf('Saved %s\n', csvPath);
fprintf('=== STAGE 7 COMPLETE in %.1f s ===\n', toc(tAll));
diary off;
end
