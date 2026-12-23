function T = summarize_algperf_e3(resRoot)
%SUMMARIZE_ALGPERF_E3  Mean±Std recommended sigma+ vs alpha / k.

if nargin < 1 || isempty(resRoot)
    here = fileparts(mfilename('fullpath'));
    resRoot = fullfile(fileparts(here), 'experiment_results');
end

datasets = {'WS200', 'ER200', 'FbPagesFood'};
alphas = [0.03, 0.05, 0.07, 0.10];
algs = {'MO_IGWO_v3', 'MOPSO', 'MOGWO', 'DC'};
nKeep = 5;

rows = {};
fprintf('\n=== E3 sigma+ vs alpha (5 runs) ===\n');
for di = 1:numel(datasets)
    ds = datasets{di};
    for ai = 1:numel(alphas)
        a = alphas(ai);
        root = fullfile(resRoot, sprintf('algperf_e3_%s_a%02d', ...
            matlab.lang.makeValidName(ds), round(a * 100)));
        for aj = 1:numel(algs)
            field = algs{aj};
            sig = nan(nKeep, 1);
            kk = nan;
            for r = 1:nKeep
                rec = fullfile(root, sprintf('run_%02d', r), 'recommended_seeds.csv');
                if ~isfile(rec)
                    continue;
                end
                sig(r) = read_pos_influence(rec, field);
                meta = fullfile(root, sprintf('run_%02d', r), 'experiment_meta.json');
                if isfile(meta) && isnan(kk)
                    raw = fileread(meta);
                    tok = regexp(raw, '"N"\s*:\s*(\d+)', 'tokens', 'once');
                    if ~isempty(tok)
                        kk = max(1, round(a * str2double(tok{1})));
                    end
                end
            end
            nOk = sum(~isnan(sig));
            rows(end + 1, :) = {ds, a, kk, field, mean(sig, 'omitnan'), ...
                std(sig, 0, 'omitnan'), nOk}; %#ok<AGROW>
            fprintf('%-12s a=%.2f k=%g %-12s  sigma+=%.3f ± %.3f  n=%d\n', ...
                ds, a, kk, field, mean(sig, 'omitnan'), std(sig, 0, 'omitnan'), nOk);
        end
    end
end

T = cell2table(rows, 'VariableNames', ...
    {'Instance', 'alpha', 'k', 'Algorithm', 'sigma_mean', 'sigma_std', 'n'});
outCsv = fullfile(resRoot, 'algperf_e3_summary.csv');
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
