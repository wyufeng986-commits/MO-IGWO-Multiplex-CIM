function T = summarize_algperf_e2(resRoot)
%SUMMARIZE_ALGPERF_E2  Mean±Std of recommended sigma+ and per-run HV by alpha.

if nargin < 1 || isempty(resRoot)
    here = fileparts(mfilename('fullpath'));
    resRoot = fullfile(fileparts(here), 'experiment_results');
end

datasets = {'CSAarhus', 'WS200'};
alphas = [0.03, 0.05, 0.07, 0.10];
algs = {'MO_IGWO_v3', 'MOPSO', 'MOGWO', 'NSGA2', 'MOEAD'};
nKeep = 10;

rows = {};
fprintf('\n=== E2 sensitivity (recommended sigma+ / per-run HV, 10 runs) ===\n');
fprintf('%-12s %6s %-12s  k   sigma+ mean±std          HV mean±std\n', ...
    'Instance', 'alpha', 'Algorithm');

for di = 1:numel(datasets)
    ds = datasets{di};
    for ai = 1:numel(alphas)
        a = alphas(ai);
        if abs(a - 0.05) < 1e-12
            root = fullfile(resRoot, ['algperf_' matlab.lang.makeValidName(ds)]);
        else
            root = fullfile(resRoot, sprintf('algperf_e2_%s_a%02d', ...
                matlab.lang.makeValidName(ds), round(a * 100)));
        end
        for aj = 1:numel(algs)
            field = algs{aj};
            sig = nan(nKeep, 1);
            hv = nan(nKeep, 1);
            kk = nan;
            extraAlg = ismember(field, {'NSGA2', 'MOEAD'});
            for r = 1:nKeep
                runDir = fullfile(root, sprintf('run_%02d', r));
                rec = fullfile(runDir, 'recommended_seeds.csv');
                if extraAlg
                    recExtra = fullfile(runDir, 'extra_mo_tmp', 'recommended_seeds.csv');
                    if isfile(recExtra)
                        rec = recExtra;
                    end
                end
                sm = fullfile(runDir, 'summary_metrics.csv');
                if extraAlg
                    smExtra = fullfile(runDir, 'extra_mo_tmp', 'summary_metrics.csv');
                    if isfile(smExtra)
                        sm = smExtra;
                    end
                end
                if isfile(rec)
                    sig(r) = read_pos_influence(rec, field);
                end
                if isfile(sm)
                    S = read_alg_table(sm);
                    col = first_existing(S, {'Algorithm', 'algorithm', 'Var1'});
                    hit = strcmp(string(S.(col)), field);
                    if any(hit) && ismember('HV', S.Properties.VariableNames)
                        hv(r) = S.HV(find(hit, 1, 'first'));
                    end
                end
                meta = fullfile(runDir, 'experiment_meta.json');
                if isfile(meta) && isnan(kk)
                    raw = fileread(meta);
                    tok = regexp(raw, '"N"\s*:\s*(\d+)', 'tokens', 'once');
                    if ~isempty(tok)
                        kk = max(1, round(a * str2double(tok{1})));
                    end
                end
            end
            nOk = sum(~isnan(sig));
            smn = mean(sig, 'omitnan');
            sst = std(sig, 0, 'omitnan');
            hmn = mean(hv, 'omitnan');
            hst = std(hv, 0, 'omitnan');
            fprintf('%-12s %6.2f %-12s %3g  %6.3f ± %-6.3f   %8.2f ± %-7.2f  (n=%d)\n', ...
                ds, a, field, kk, smn, sst, hmn, hst, nOk);
            rows(end + 1, :) = {ds, a, kk, field, smn, sst, hmn, hst, nOk}; %#ok<AGROW>
        end
    end
end

T = cell2table(rows, 'VariableNames', ...
    {'Instance', 'alpha', 'k', 'Algorithm', 'sigma_mean', 'sigma_std', ...
     'HV_mean', 'HV_std', 'n'});
outCsv = fullfile(resRoot, 'algperf_e2_summary.csv');
writetable(T, outCsv);
fprintf('Wrote %s\n', outCsv);
end

function v = read_pos_influence(path, field)
v = nan;
fid = fopen(path, 'r');
if fid < 0
    return;
end
cleaner = onCleanup(@() fclose(fid)); %#ok<NASGU>
fgetl(fid);
while true
    line = fgetl(fid);
    if ~ischar(line)
        break;
    end
    if ~startsWith(line, [field, ','])
        continue;
    end
    tok = regexp(line, ',', 'split');
    if numel(tok) >= 6
        v = str2double(tok{6});
    end
    return;
end
end

function T = read_alg_table(path)
opts = detectImportOptions(path, 'FileType', 'text');
opts.VariableNamingRule = 'preserve';
T = readtable(path, opts);
end

function name = first_existing(T, candidates)
name = '';
for i = 1:numel(candidates)
    if ismember(candidates{i}, T.Properties.VariableNames)
        name = candidates{i};
        return;
    end
end
if ~isempty(T.Properties.VariableNames)
    name = T.Properties.VariableNames{1};
end
end
