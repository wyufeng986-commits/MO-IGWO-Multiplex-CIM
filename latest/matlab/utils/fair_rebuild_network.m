function [A_ml, cltmOpts, rawOut] = fair_rebuild_network(datasetPath, savedLayerW, savedOut)
%FAIR_REBUILD_NETWORK  Rebuild the multiplex used by main_experiment_v3.
% Column normalisation, the square-root layer weights, and the asynchronous
% competitive linear threshold options match the fair-budget runs. The saved
% layer weights and out-degrees must agree, otherwise the re-evaluation is
% not the same network.
data = load(datasetPath);
if ~isfield(data, 'A_cells')
    error('FairRebuild:Data', 'Dataset has no A_cells: %s', datasetPath);
end
A_cells = data.A_cells;
adjacencyConvention = "";
if isfield(data, 'adjacencyConvention')
    adjacencyConvention = string(data.adjacencyConvention);
end
if adjacencyConvention == ""
    adjacencyConvention = "legacy_target_to_source";
end
if adjacencyConvention == "legacy_target_to_source"
    for l = 1:numel(A_cells)
        A_cells{l} = A_cells{l}';
    end
end

L = numel(A_cells);
N = size(A_cells{1}, 1);
A_ml = cell(L, 1);
rawOut = zeros(N, 1);
for l = 1:L
    Al = spones(A_cells{l});
    colSums = full(sum(Al, 1));
    for j = 1:N
        if colSums(j) > 1
            Al(:, j) = Al(:, j) / colSums(j);
        end
    end
    A_ml{l} = Al;
    rawOut = rawOut + full(sum(spones(Al), 2));
end

edgeCounts = cellfun(@nnz, A_ml);
layerW = sqrt(double(edgeCounts));
layerW = layerW(:)' / sum(layerW);
savedLayerW = double(savedLayerW(:))';
if numel(layerW) ~= numel(savedLayerW) || max(abs(layerW - savedLayerW)) > 1e-8
    error('FairRebuild:LayerW', 'Rebuilt layer weights do not match the saved run.');
end
savedOut = double(savedOut(:));
if numel(rawOut) ~= numel(savedOut) || max(abs(rawOut - savedOut)) > 0
    error('FairRebuild:Degree', 'Rebuilt out-degrees do not match the saved run.');
end
cltmOpts = struct('useAsync', true, 'layerWeights', layerW);
end
