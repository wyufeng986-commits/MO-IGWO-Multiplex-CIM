function [datasetPath, info] = resolve_experiment_dataset(scriptDir, datasetName)
%RESOLVE_EXPERIMENT_DATASET  解析 main_experiment_v3 使用的数据集 .mat 路径

if nargin < 2 || strlength(strtrim(string(datasetName))) == 0
    datasetName = 'Plasmodium_Multiplex_Genetic';
end

envVal = strtrim(getenv('MOIM_DATASET'));
if ~isempty(envVal)
    if isfile(envVal)
        datasetPath = envVal;
        info = infer_info_from_path(datasetPath, datasetName);
        return;
    end
    datasetName = envVal;
end

registry = experiment_dataset_registry(scriptDir);
rawName = char(strtrim(string(datasetName)));

if isfield(registry, rawName)
    info = registry.(rawName);
elseif isfield(registry, matlab.lang.makeValidName(rawName))
    info = registry.(matlab.lang.makeValidName(rawName));
else
    error('resolve_experiment_dataset:UnknownDataset', ...
        '未知数据集 "%s"。可用: %s', rawName, strjoin(registry_names(registry), ', '));
end

datasetPath = info.matPath;

if ~isfile(datasetPath)
    if isfield(info, 'speciesKey') && ~isempty(info.speciesKey)
        fprintf('数据集 .mat 不存在，尝试自动构建: %s\n', info.speciesKey);
        addpath(scriptDir);
        if strcmpi(info.speciesKey, 'CSAarhus')
            build_csaarhus_social_adj();
        elseif ismember(lower(char(info.speciesKey)), {'ckmpeoria', 'copenhagen'})
            build_social_multiplex_adj(info.speciesKey);
        else
            build_genetic_multiplex_adj(info.speciesKey);
        end
    end
    if ~isfile(datasetPath)
        error('resolve_experiment_dataset:FileNotFound', ...
            '数据集文件不存在: %s\n请先运行 build_experiment_datasets', datasetPath);
    end
end
end

function registry = experiment_dataset_registry(scriptDir)
projRoot = fileparts(scriptDir);
dsRoot = fullfile(scriptDir, 'dataset');

registry = struct();

registry.Plasmodium_Multiplex_Genetic = make_entry( ...
    dsRoot, 'Plasmodium_Multiplex_Genetic', 'Plasmodium_genetic_adj.mat', ...
    'Plasmodium', 'Plasmodium Genetic');

registry.Oryctolagus_Multiplex_Genetic = make_entry( ...
    dsRoot, 'Oryctolagus_Multiplex_Genetic', 'Oryctolagus_genetic_adj.mat', ...
    'Oryctolagus', 'Oryctolagus Genetic');

registry.CElegans_Multiplex_Neuronal = make_entry( ...
    dsRoot, 'CElegans_Multiplex_Neuronal', 'CElegans_neuronal_adj.mat', ...
    'CElegans', 'C. elegans Neuronal');

registry.Drosophila_Multiplex_Genetic = make_entry( ...
    dsRoot, 'Drosophila_Multiplex_Genetic', 'Drosophila_genetic_adj.mat', ...
    'Drosophila', 'Drosophila Genetic');

% B2 (replaces Drosophila): Magnani CS-Aarhus social, 3-layer subset
registry.CSAarhus_Multiplex_Social = make_entry( ...
    dsRoot, 'CSAarhus_Multiplex_Social', 'CSAarhus_social_adj.mat', ...
    'CSAarhus', 'CS-Aarhus Social');

% Algorithm-performance suite (Kong-style; not official four-net campaigns)
algRoot = fullfile(scriptDir, 'dataset', 'algperf');
registry.NetScience = make_algperf_entry(algRoot, 'NetScience', 'NetScience collaboration');
registry.Dolphins = make_algperf_entry(algRoot, 'Dolphins', 'Dolphins social');
registry.FbPagesFood = make_algperf_entry(algRoot, 'FbPagesFood', 'Facebook pages food');
registry.EmailUniv = make_algperf_entry(algRoot, 'EmailUniv', 'University email');
registry.WS200 = make_algperf_entry(algRoot, 'WS200', 'Watts-Strogatz multiplex N=200');
registry.ER200 = make_algperf_entry(algRoot, 'ER200', 'Erdos-Renyi multiplex N=200');
registry.BA200 = make_algperf_entry(algRoot, 'BA200', 'Barabasi-Albert multiplex N=200');

% 短别名
registry.Plasmodium = registry.Plasmodium_Multiplex_Genetic;
registry.Oryctolagus = registry.Oryctolagus_Multiplex_Genetic;
registry.CElegans = registry.CElegans_Multiplex_Neuronal;
registry.plasmodium = registry.Plasmodium_Multiplex_Genetic;
registry.oryctolagus = registry.Oryctolagus_Multiplex_Genetic;
registry.celegans = registry.CElegans_Multiplex_Neuronal;
registry.Drosophila = registry.Drosophila_Multiplex_Genetic;
registry.drosophila = registry.Drosophila_Multiplex_Genetic;
registry.CKMPeoria_Multiplex_Social = make_entry( ...
    dsRoot, 'CKMPeoria_Multiplex_Social', 'CKMPeoria_social_adj.mat', ...
    'CKMPeoria', 'CKM Peoria Social');
registry.Copenhagen_Multiplex_Social = make_entry( ...
    dsRoot, 'Copenhagen_Multiplex_Social', 'Copenhagen_social_adj.mat', ...
    'Copenhagen', 'Copenhagen Social');

registry.CSAarhus = registry.CSAarhus_Multiplex_Social;
registry.csaarhus = registry.CSAarhus_Multiplex_Social;
registry.Aarhus = registry.CSAarhus_Multiplex_Social;
registry.CKMPeoria = registry.CKMPeoria_Multiplex_Social;
registry.Peoria = registry.CKMPeoria_Multiplex_Social;
registry.Copenhagen = registry.Copenhagen_Multiplex_Social;
registry.copenhagen = registry.Copenhagen_Multiplex_Social;
registry.netscience = registry.NetScience;
registry.dolphins = registry.Dolphins;
registry.ws200 = registry.WS200;
registry.er200 = registry.ER200;
registry.ba200 = registry.BA200;
end

function entry = make_entry(dsRoot, folderName, matFile, speciesKey, displayName)
entry = struct();
entry.key = folderName;
entry.folderName = folderName;
entry.matFileName = matFile;
entry.matPath = fullfile(dsRoot, folderName, matFile);
entry.speciesKey = speciesKey;
entry.displayName = displayName;
end

function entry = make_algperf_entry(algRoot, name, displayName)
entry = struct();
entry.key = name;
entry.folderName = name;
entry.matFileName = [name '_adj.mat'];
entry.matPath = fullfile(algRoot, name, entry.matFileName);
entry.speciesKey = '';
entry.displayName = displayName;
end

function names = registry_names(registry)
names = fieldnames(registry);
keep = ~ismember(names, {'Plasmodium', 'Oryctolagus', 'CElegans', 'Drosophila', ...
    'plasmodium', 'oryctolagus', 'celegans', 'drosophila', ...
    'CSAarhus', 'csaarhus', 'Aarhus', ...
    'CKMPeoria', 'Peoria', 'Copenhagen', 'copenhagen', ...
    'netscience', 'dolphins', 'ws200', 'er200', 'ba200'});
names = names(keep);
end

function info = infer_info_from_path(datasetPath, fallbackName)
[~, fname] = fileparts(datasetPath);
info = struct('matPath', datasetPath, 'matFileName', [fname '.mat'], ...
    'displayName', fallbackName, 'speciesKey', '', 'key', fallbackName);
end
