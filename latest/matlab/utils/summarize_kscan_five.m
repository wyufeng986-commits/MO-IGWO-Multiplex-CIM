function T = summarize_kscan_five(resRoot)
%SUMMARIZE_KSCAN_FIVE  Per-run 5-method HV vs k for the k-scan figure.
%
% Each run's HV uses that run's five archives (swarm + NSGA-II + MOEA/D)
% and a per-run nadir reference, then mean±std across runs.

if nargin < 1 || isempty(resRoot)
    here = fileparts(mfilename('fullpath'));
    resRoot = fullfile(fileparts(here), 'experiment_results');
end

algs = {'MO_IGWO_v3', 'MOPSO', 'MOGWO', 'NSGA2', 'MOEAD'};
jobs = {
    'CSAarhus',  2, 'algperf_e2_CSAarhus_a03', 10
    'CSAarhus',  3, 'algperf_CSAarhus',        10
    'CSAarhus',  4, 'algperf_e2_CSAarhus_a07', 10
    'CSAarhus',  6, 'algperf_e2_CSAarhus_a10', 10
    'WS200',     6, 'algperf_e2_WS200_a03',    10
    'WS200',    10, 'algperf_WS200',           10
    'WS200',    14, 'algperf_e2_WS200_a07',    10
    'WS200',    20, 'algperf_e2_WS200_a10',    10
    'ER200',     6, 'algperf_e3_ER200_a03',     5
    'ER200',    10, 'algperf_e3_ER200_a05',     5
    'ER200',    14, 'algperf_e3_ER200_a07',     5
    'ER200',    20, 'algperf_e3_ER200_a10',     5
    };

rows = {};
fprintf('\n=== K-scan HV (five methods, per-run nadir) ===\n');
for ji = 1:size(jobs, 1)
    inst = jobs{ji, 1};
    kk = jobs{ji, 2};
    folder = jobs{ji, 3};
    nKeep = jobs{ji, 4};
    outRoot = fullfile(resRoot, folder);
    HV = nan(nKeep, numel(algs));
    for r = 1:nKeep
        runDir = fullfile(outRoot, sprintf('run_%02d', r));
        matPath = fullfile(runDir, 'experiment_results.mat');
        extraPath = fullfile(runDir, 'extra_nsga2_moead.mat');
        if ~isfile(matPath)
            continue;
        end
        S = load(matPath, 'all_archives');
        if isfile(extraPath)
            Ex = load(extraPath, 'all_archives');
            extraFields = fieldnames(Ex.all_archives);
            for ef = 1:numel(extraFields)
                S.all_archives.(extraFields{ef}) = Ex.all_archives.(extraFields{ef});
            end
        end
        pts = cell(1, numel(algs));
        allPts = [];
        for a = 1:numel(algs)
            P = [];
            field = algs{a};
            if isfield(S.all_archives, field) && ~isempty(S.all_archives.(field))
                arch = S.all_archives.(field){1};
                if ~isempty(arch)
                    P = [arch.Cost]';
                    P = P(non_dominated_filter(P), :);
                end
            end
            pts{a} = P;
            if ~isempty(P)
                allPts = [allPts; P]; %#ok<AGROW>
            end
        end
        if isempty(allPts)
            continue;
        end
        pmax = max(allPts, [], 1);
        pmin = min(allPts, [], 1);
        span = max(pmax - pmin, 1e-3);
        ref_point = pmax + max(0.1 * span, 1.0);
        for a = 1:numel(algs)
            P = pts{a};
            if isempty(P)
                HV(r, a) = 0;
            else
                HV(r, a) = compute_hv_2d_kscan(P, ref_point);
            end
        end
    end
    for a = 1:numel(algs)
        hv_m = mean(HV(:, a), 'omitnan');
        hv_s = std(HV(:, a), 0, 'omitnan');
        nOk = sum(~isnan(HV(:, a)));
        fprintf('%-10s k=%2d %-12s  HV=%.3f ± %.3f  n=%d\n', ...
            inst, kk, algs{a}, hv_m, hv_s, nOk);
        rows(end + 1, :) = {inst, kk, algs{a}, hv_m, hv_s, nOk}; %#ok<AGROW>
    end
end

T = cell2table(rows, 'VariableNames', ...
    {'Instance', 'k', 'Algorithm', 'hv_mean', 'hv_std', 'n'});
outCsv = fullfile(resRoot, 'algperf_kscan_hv.csv');
writetable(T, outCsv);
fprintf('Wrote %s\n', outCsv);
end

function hv = compute_hv_2d_kscan(P, ref_point)
if isempty(P)
    hv = 0;
    return;
end
P = sortrows(P, 1, 'ascend');
hv = 0;
prev_y = ref_point(2);
for i = 1:size(P, 1)
    xi = P(i, 1);
    yi = P(i, 2);
    if yi < prev_y
        hv = hv + max(0, ref_point(1) - xi) * max(0, prev_y - yi);
        prev_y = yi;
    end
end
end
