function T = wilcoxon_algperf(outRoot)
%WILCOXON_ALGPERF  Pool independent algperf runs; Mean/Std + rank-sum vs MO-IGWO.
%
% HV/IGD are recomputed against a single pooled reference (all runs × methods)
% so the 30 values are on a common scale. Wilcoxon is two-sided, alpha=0.05.
% NSGA-II / MOEA/D archives are read from extra_nsga2_moead.mat when present.

if nargin < 1 || isempty(outRoot)
    error('wilcoxon_algperf:NeedRoot', 'Usage: wilcoxon_algperf(outRoot)');
end

algs = {'MO_IGWO_v3', 'MOPSO', 'MOGWO', 'NSGA2', 'MOEAD'};
runDirs = dir(fullfile(outRoot, 'run_*'));
runDirs = runDirs([runDirs.isdir]);
if isempty(runDirs)
    warning('wilcoxon_algperf:NoRuns', 'No run_* folders under %s', outRoot);
    T = table();
    return;
end

nR = numel(runDirs);
pts = struct();
for a = 1:numel(algs)
    pts.(algs{a}) = cell(nR, 1);
end

allPts = [];
valid = false(nR, 1);
for r = 1:nR
    matPath = fullfile(runDirs(r).folder, runDirs(r).name, 'experiment_results.mat');
    if ~isfile(matPath)
        continue;
    end
    S = load(matPath, 'all_archives', 'alg_fields');
    extraPath = fullfile(runDirs(r).folder, runDirs(r).name, 'extra_nsga2_moead.mat');
    if isfile(extraPath)
        Ex = load(extraPath, 'all_archives');
        extraFields = fieldnames(Ex.all_archives);
        for ef = 1:numel(extraFields)
            S.all_archives.(extraFields{ef}) = Ex.all_archives.(extraFields{ef});
        end
    end
    valid(r) = true;
    for a = 1:numel(algs)
        field = algs{a};
        P = [];
        if isfield(S.all_archives, field) && ~isempty(S.all_archives.(field))
            arch = S.all_archives.(field){1};
            if ~isempty(arch)
                P = [arch.Cost]';
                P = P(non_dominated_filter(P), :);
            end
        end
        pts.(field){r} = P;
        if ~isempty(P)
            allPts = [allPts; P]; %#ok<AGROW>
        end
    end
end

if isempty(allPts)
    warning('wilcoxon_algperf:Empty', 'No archive points in %s', outRoot);
    T = table();
    return;
end

global_nd_mask = non_dominated_filter(allPts);
ref_front = unique(allPts(global_nd_mask, :), 'rows');
pmax = max(allPts, [], 1);
pmin = min(allPts, [], 1);
span = max(pmax - pmin, 1e-3);
ref_point = pmax + max(0.1 * span, 1.0);

idx = find(valid);
nOk = numel(idx);
HV = nan(nOk, numel(algs));
IGD = nan(nOk, numel(algs));
ND = nan(nOk, numel(algs));
for i = 1:nOk
    r = idx(i);
    for a = 1:numel(algs)
        P = pts.(algs{a}){r};
        if isempty(P)
            HV(i, a) = 0;
            IGD(i, a) = nan;
            ND(i, a) = 0;
        else
            HV(i, a) = compute_hv_2d_local(P, ref_point);
            IGD(i, a) = compute_igd_local(ref_front, P);
            ND(i, a) = size(P, 1);
        end
    end
end

rows = {};
fprintf('\n=== Wilcoxon / Mean±Std  (%s, %d runs, pooled ref) ===\n', outRoot, nOk);
fprintf('%-14s  HV mean±std          IGD mean±std         vs IGWO (HV / IGD)\n', 'Algorithm');
for a = 1:numel(algs)
    hv_m = mean(HV(:, a), 'omitnan');
    hv_s = std(HV(:, a), 0, 'omitnan');
    ig_m = mean(IGD(:, a), 'omitnan');
    ig_s = std(IGD(:, a), 0, 'omitnan');
    nd_m = mean(ND(:, a), 'omitnan');
    if a == 1
        tagHV = '-';
        tagIGD = '-';
        pHV = nan;
        pIGD = nan;
    else
        [pHV, tagHV] = signed_ranksum(HV(:, 1), HV(:, a), true);
        [pIGD, tagIGD] = signed_ranksum(IGD(:, 1), IGD(:, a), false);
    end
    fprintf('%-14s  %8.3f ± %-8.3f  %8.4f ± %-8.4f  %s / %s\n', ...
        algs{a}, hv_m, hv_s, ig_m, ig_s, tagHV, tagIGD);
    rows(end + 1, :) = {algs{a}, hv_m, hv_s, ig_m, ig_s, nd_m, pHV, pIGD, tagHV, tagIGD}; %#ok<AGROW>
end

T = cell2table(rows, 'VariableNames', ...
    {'Algorithm', 'HV_mean', 'HV_std', 'IGD_mean', 'IGD_std', 'ND_mean', ...
     'p_HV_vs_IGWO', 'p_IGD_vs_IGWO', 'sign_HV', 'sign_IGD'});

writetable(T, fullfile(outRoot, 'summary_repeats.csv'));
repeatsPath = fullfile(outRoot, 'run_hv_igd.csv');
varNames = {'run'};
Rmat = (1:nOk)';
for a = 1:numel(algs)
    varNames{end + 1} = ['HV_' algs{a}]; %#ok<AGROW>
    Rmat = [Rmat, HV(:, a)]; %#ok<AGROW>
end
for a = 1:numel(algs)
    varNames{end + 1} = ['IGD_' algs{a}]; %#ok<AGROW>
    Rmat = [Rmat, IGD(:, a)]; %#ok<AGROW>
end
Rtab = array2table(Rmat, 'VariableNames', varNames);
writetable(Rtab, repeatsPath);
fprintf('Wrote %s\n', fullfile(outRoot, 'summary_repeats.csv'));
end

function [p, tag] = signed_ranksum(ours, other, higherIsBetter)
% tag: + ours significantly better; - worse; ≈ not significant (alpha=0.05)
if exist('ranksum', 'file') == 2
    p = ranksum(ours(:), other(:));
else
    p = mwu_p(ours(:), other(:));
end
muO = mean(ours, 'omitnan');
muB = mean(other, 'omitnan');
if higherIsBetter
    better = muO > muB;
else
    better = muO < muB;
end
if p < 0.05
    if better
        tag = '+';
    else
        tag = '-';
    end
else
    tag = '≈';
end
end

function p = mwu_p(x, y)
% Normal approximation to two-sided Mann–Whitney U (no toolbox).
x = x(~isnan(x));
y = y(~isnan(y));
nx = numel(x);
ny = numel(y);
if nx < 2 || ny < 2
    p = 1;
    return;
end
allv = [x; y];
[~, ord] = sort(allv);
ranks = zeros(size(allv));
ranks(ord) = 1:numel(allv);
% average ties
i = 1;
nAll = numel(allv);
while i <= nAll
    j = i;
    while j < nAll && allv(ord(j + 1)) == allv(ord(i))
        j = j + 1;
    end
    if j > i
        ranks(ord(i:j)) = mean(i:j);
    end
    i = j + 1;
end
U = sum(ranks(1:nx)) - nx * (nx + 1) / 2;
mu = nx * ny / 2;
sigma = sqrt(nx * ny * (nx + ny + 1) / 12);
z = (U - mu) / max(sigma, eps);
p = 2 * (1 - 0.5 * erfc(-abs(z) / sqrt(2)));
p = min(max(p, 0), 1);
end

function hv = compute_hv_2d_local(P, ref_point)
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

function v = compute_igd_local(ref_front, P)
if isempty(ref_front) || isempty(P)
    v = nan;
    return;
end
d = zeros(size(ref_front, 1), 1);
for i = 1:size(ref_front, 1)
    diff = P - ref_front(i, :);
    d(i) = min(sqrt(sum(diff.^2, 2)));
end
v = mean(d);
end
