function T = summarize_ablation_reduced(rootDir)
%SUMMARIZE_ABLATION_REDUCED  Pooled HV/IGD for the reduced-budget ablation.
% One reference front per network, built from every variant and every run.
% Signs compare each removal with the full MO-IGWO on that network.

if nargin < 1 || isempty(rootDir)
    rootDir = fullfile(fileparts(fileparts(mfilename('fullpath'))), ...
        'experiment_results', 'ablation_reduced');
end

variants = {'full', 'no_decode', 'no_envelope'};
labels = {'Full', 'No decoding', 'No envelope'};
dsDirs = dir(rootDir);
dsDirs = dsDirs([dsDirs.isdir]);
dsNames = {};
for i = 1:numel(dsDirs)
    name = dsDirs(i).name;
    if strcmp(name, '.') || strcmp(name, '..')
        continue;
    end
    if isfolder(fullfile(rootDir, name, 'full'))
        dsNames{end + 1} = name; %#ok<AGROW>
    end
end
if isempty(dsNames)
    error('Ablation:NoDatasets', 'No dataset folders under %s', rootDir);
end

rows = {};
for d = 1:numel(dsNames)
    ds = dsNames{d};
    nRun = 0;
    runNames = dir(fullfile(rootDir, ds, 'full', 'run_*'));
    runNames = runNames([runNames.isdir]);
    nRun = numel(runNames);
    if nRun < 1
        continue;
    end
    pts = cell(nRun, numel(variants));
    tim = nan(nRun, numel(variants));
    allPts = [];
    for r = 1:nRun
        for v = 1:numel(variants)
            matPath = fullfile(rootDir, ds, variants{v}, ...
                sprintf('run_%02d', r), 'experiment_results.mat');
            P = [];
            if isfile(matPath)
                S = load(matPath, 'all_archives', 'all_runtimes');
                if isfield(S, 'all_runtimes') && isfield(S.all_runtimes, 'MO_IGWO_v3')
                    tim(r, v) = S.all_runtimes.MO_IGWO_v3;
                end
                if isfield(S, 'all_archives') && isfield(S.all_archives, 'MO_IGWO_v3') ...
                        && ~isempty(S.all_archives.MO_IGWO_v3)
                    arch = S.all_archives.MO_IGWO_v3{1};
                    if ~isempty(arch)
                        P = [arch.Cost]';
                        P = P(nondom_mask(P), :);
                    end
                end
            end
            pts{r, v} = P;
            if ~isempty(P)
                allPts = [allPts; P]; %#ok<AGROW>
            end
        end
    end
    if isempty(allPts)
        warning('Ablation:Empty', 'No points for %s', ds);
        continue;
    end
    refFront = unique(allPts(nondom_mask(allPts), :), 'rows');
    pmax = max(allPts, [], 1);
    pmin = min(allPts, [], 1);
    span = max(pmax - pmin, 1e-3);
    refPoint = pmax + max(0.1 * span, 1.0);

    HV = nan(nRun, numel(variants));
    IGD = nan(nRun, numel(variants));
    ND = nan(nRun, numel(variants));
    for r = 1:nRun
        for v = 1:numel(variants)
            P = pts{r, v};
            ND(r, v) = size(P, 1);
            if isempty(P)
                HV(r, v) = 0;
                IGD(r, v) = nan;
            else
                HV(r, v) = hv2d(P, refPoint);
                IGD(r, v) = igd2d(refFront, P);
            end
        end
    end

    for v = 1:numel(variants)
        if v == 1
            pHV = nan; pIGD = nan; tagHV = '-'; tagIGD = '-';
        else
            [pHV, tagHV] = rank_tag(HV(:, 1), HV(:, v), true);
            [pIGD, tagIGD] = rank_tag(IGD(:, 1), IGD(:, v), false);
        end
        rows(end + 1, :) = {ds, labels{v}, ...
            mean(HV(:, v), 'omitnan'), std(HV(:, v), 0, 'omitnan'), ...
            mean(IGD(:, v), 'omitnan'), std(IGD(:, v), 0, 'omitnan'), ...
            mean(tim(:, v), 'omitnan'), std(tim(:, v), 0, 'omitnan'), ...
            mean(ND(:, v), 'omitnan'), pHV, pIGD, tagHV, tagIGD, nRun}; %#ok<AGROW>
        fprintf('%-12s %-14s  HV %8.2f±%-6.2f  IGD %7.3f±%-6.3f  t %6.0f s  %s/%s  n=%d\n', ...
            ds, labels{v}, ...
            mean(HV(:, v), 'omitnan'), std(HV(:, v), 0, 'omitnan'), ...
            mean(IGD(:, v), 'omitnan'), std(IGD(:, v), 0, 'omitnan'), ...
            mean(tim(:, v), 'omitnan'), tagHV, tagIGD, nRun);
    end
end

T = cell2table(rows, 'VariableNames', ...
    {'Dataset', 'Variant', 'HV_mean', 'HV_std', 'IGD_mean', 'IGD_std', ...
     'Time_mean', 'Time_std', 'ND_mean', 'p_HV', 'p_IGD', 'sign_HV', 'sign_IGD', 'n'});
outCsv = fullfile(rootDir, 'ablation_summary.csv');
writetable(T, outCsv);
fprintf('Wrote %s\n', outCsv);
end

function [p, tag] = rank_tag(ours, other, higherIsBetter)
if exist('ranksum', 'file') == 2
    p = ranksum(ours(:), other(:));
else
    p = mwu_p(ours(:), other(:));
end
if higherIsBetter
    better = mean(ours, 'omitnan') > mean(other, 'omitnan');
else
    better = mean(ours, 'omitnan') < mean(other, 'omitnan');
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

function mask = nondom_mask(P)
n = size(P, 1);
mask = true(n, 1);
for i = 1:n
    for j = 1:n
        if i ~= j && all(P(j, :) <= P(i, :)) && any(P(j, :) < P(i, :))
            mask(i) = false;
            break;
        end
    end
end
end

function hv = hv2d(P, refPoint)
P = sortrows(P, 1, 'ascend');
hv = 0;
prev = refPoint(2);
for i = 1:size(P, 1)
    if P(i, 2) < prev
        hv = hv + max(0, refPoint(1) - P(i, 1)) * max(0, prev - P(i, 2));
        prev = P(i, 2);
    end
end
end

function v = igd2d(refFront, P)
d = zeros(size(refFront, 1), 1);
for i = 1:size(refFront, 1)
    diff = P - refFront(i, :);
    d(i) = min(sqrt(sum(diff .^ 2, 2)));
end
v = mean(d);
end
